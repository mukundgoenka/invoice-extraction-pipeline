"""Step 6: overnight batch processing with the Message Batches API.

The Batches API runs Messages requests asynchronously at ~50% of standard price,
which is the right tool for "100 invoices landed overnight." Each request carries
a ``custom_id`` so results can be matched back to the source invoice regardless of
ordering, and so we can resubmit *only* the ones that failed.

This module is backend-agnostic past the point of collection: both the real API
runner and the offline simulator produce a list of :class:`BatchOutcome`, and the
``partition`` / ``process_succeeded`` helpers take it from there.

Failure handling distinguishes two kinds of failure (per the Batches docs):
  * retryable  (api_error, overloaded, expired, canceled) -> resubmit the custom_id
  * permanent  (invalid_request)                          -> a real bug; send to a human
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .prompts import SYSTEM_PROMPT, FEW_SHOT_EXAMPLES
from .routing import route, RoutingDecision
from .schema import TOOLS, TOOL_CHOICE
from .validate import validate_extraction, ValidationReport

RETRYABLE_ERRORS = {"api_error", "overloaded", "timeout"}
# expired / canceled are also safe to resubmit; invalid_request is NOT.


@dataclass
class BatchOutcome:
    custom_id: str
    status: str                       # succeeded | errored | canceled | expired
    extraction: dict | None = None
    error_type: str | None = None     # for errored: invalid_request | api_error | ...


@dataclass
class ProcessedInvoice:
    custom_id: str
    extraction: dict
    report: ValidationReport
    routing: RoutingDecision


@dataclass
class PartitionedBatch:
    succeeded: dict[str, dict] = field(default_factory=dict)   # custom_id -> extraction
    retryable: list[str] = field(default_factory=list)         # resubmit these
    permanent: list[str] = field(default_factory=list)         # fix / human

    @property
    def failed(self) -> list[str]:
        return self.retryable + self.permanent


# ---------------------------------------------------------------------------
# Building requests
# ---------------------------------------------------------------------------

def _batch_messages(document: str, use_few_shot: bool, cache: bool) -> list[dict]:
    messages: list[dict] = []
    if use_few_shot:
        messages = [dict(m) for m in FEW_SHOT_EXAMPLES]
        if cache and messages:
            # Cache the big shared prefix (tools+system+few-shot) across all 100
            # requests by marking the last few-shot block. ~90% cheaper reads.
            last = dict(messages[-1])
            content = [dict(b) for b in last["content"]]
            content[-1] = {**content[-1], "cache_control": {"type": "ephemeral"}}
            last["content"] = content
            messages[-1] = last
    messages.append({
        "role": "user",
        "content": f"Extract the invoice data from this document:\n\n{document}",
    })
    return messages


def build_batch_requests(documents: dict[str, str], *, model: str = "claude-opus-4-8",
                         use_few_shot: bool = True, cache: bool = True, max_tokens: int = 2048):
    """Build a list of batch ``Request`` objects, one per invoice, keyed by custom_id."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    system = [{"type": "text", "text": SYSTEM_PROMPT}]
    if cache:
        system[0]["cache_control"] = {"type": "ephemeral"}

    requests = []
    for custom_id, document in documents.items():
        requests.append(Request(
            custom_id=custom_id,
            params=MessageCreateParamsNonStreaming(
                model=model,
                max_tokens=max_tokens,
                system=system,
                tools=TOOLS,
                tool_choice=TOOL_CHOICE,
                messages=_batch_messages(document, use_few_shot, cache),
            ),
        ))
    return requests


# ---------------------------------------------------------------------------
# Real API runner
# ---------------------------------------------------------------------------

class AnthropicBatchRunner:
    """Submits a batch, polls to completion, and normalizes results."""

    def __init__(self, client=None, model: str = "claude-opus-4-8", poll_interval: float = 30.0):
        self._client = client
        self.model = model
        self.poll_interval = poll_interval

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def submit(self, requests) -> str:
        batch = self.client.messages.batches.create(requests=requests)
        return batch.id

    def wait(self, batch_id: str, *, timeout: float | None = None) -> None:
        started = time.monotonic()
        while True:
            batch = self.client.messages.batches.retrieve(batch_id)
            if batch.processing_status == "ended":
                return
            if timeout is not None and time.monotonic() - started > timeout:
                raise TimeoutError(f"Batch {batch_id} did not finish within {timeout}s")
            time.sleep(self.poll_interval)

    def collect(self, batch_id: str) -> list[BatchOutcome]:
        outcomes: list[BatchOutcome] = []
        for result in self.client.messages.batches.results(batch_id):
            outcomes.append(_normalize_result(result))
        return outcomes

    def run(self, documents: dict[str, str], *, use_few_shot: bool = True,
            cache: bool = True, timeout: float | None = None) -> list[BatchOutcome]:
        requests = build_batch_requests(documents, model=self.model,
                                        use_few_shot=use_few_shot, cache=cache)
        batch_id = self.submit(requests)
        self.wait(batch_id, timeout=timeout)
        return self.collect(batch_id)


def _normalize_result(result) -> BatchOutcome:
    """Turn one SDK batch result into a flat BatchOutcome (handles all result types)."""
    custom_id = result.custom_id
    rtype = result.result.type
    if rtype == "succeeded":
        message = result.result.message
        tool_block = next((b for b in message.content if b.type == "tool_use"), None)
        if tool_block is None:
            return BatchOutcome(custom_id, "errored", error_type="no_tool_use")
        return BatchOutcome(custom_id, "succeeded", extraction=tool_block.input)
    if rtype == "errored":
        return BatchOutcome(custom_id, "errored", error_type=result.result.error.type)
    return BatchOutcome(custom_id, rtype)  # canceled | expired


# ---------------------------------------------------------------------------
# Partition + process (shared by real and simulated paths)
# ---------------------------------------------------------------------------

def partition(outcomes: list[BatchOutcome]) -> PartitionedBatch:
    """Split outcomes into succeeded / retryable-failed / permanent-failed by custom_id."""
    out = PartitionedBatch()
    for o in outcomes:
        if o.status == "succeeded" and o.extraction is not None:
            out.succeeded[o.custom_id] = o.extraction
        elif o.status in ("expired", "canceled"):
            out.retryable.append(o.custom_id)
        elif o.status == "errored" and (o.error_type in RETRYABLE_ERRORS or o.error_type == "no_tool_use"):
            out.retryable.append(o.custom_id)
        else:  # invalid_request and anything else deterministic
            out.permanent.append(o.custom_id)
    return out


def process_succeeded(succeeded: dict[str, dict]) -> list[ProcessedInvoice]:
    """Validate + route each successful extraction (offline, no API)."""
    processed: list[ProcessedInvoice] = []
    for custom_id, extraction in succeeded.items():
        report = validate_extraction(extraction)
        routing = route(extraction, report)
        processed.append(ProcessedInvoice(custom_id, extraction, report, routing))
    return processed


def resubmit_failed(runner: AnthropicBatchRunner, failed_ids: list[str],
                    documents: dict[str, str], **kwargs) -> list[BatchOutcome]:
    """Build and run a brand-new batch containing only the failed custom_ids."""
    subset = {cid: documents[cid] for cid in failed_ids if cid in documents}
    if not subset:
        return []
    return runner.run(subset, **kwargs)


# ---------------------------------------------------------------------------
# Offline simulator (no API key) — mimics the API's result shapes
# ---------------------------------------------------------------------------

def simulate_batch(records: list[dict], *, fail_first_pass: set[str] | None = None) -> list[BatchOutcome]:
    """Produce BatchOutcomes from pre-generated records.

    Each record is ``{"custom_id", "extraction", "error_type"?}``. ``error_type``
    (if present) makes that custom_id come back as an API failure. ``fail_first_pass``
    lets a transient (retryable) error appear only on the first run so a resubmit
    can succeed — used to demo "resubmit only failed custom_id items".
    """
    fail_first_pass = fail_first_pass or set()
    outcomes: list[BatchOutcome] = []
    for rec in records:
        cid = rec["custom_id"]
        if cid in fail_first_pass:
            outcomes.append(BatchOutcome(cid, "errored", error_type="api_error"))
        elif rec.get("error_type"):
            outcomes.append(BatchOutcome(cid, "errored", error_type=rec["error_type"]))
        else:
            outcomes.append(BatchOutcome(cid, "succeeded", extraction=rec["extraction"]))
    return outcomes
