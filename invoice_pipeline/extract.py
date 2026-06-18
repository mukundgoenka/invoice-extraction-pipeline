"""Single-document extraction with a targeted validation-retry loop (Step 4).

Flow for one invoice:

    few-shot examples  ->  user(document)  ->  [model calls extract_invoice]
        -> validate -> if only *fixable* problems and retries remain:
              append the model's tool call + a tool_result spelling out exactly
              what was wrong, then ask again (forced tool_choice re-calls the tool)
        -> else stop and route (auto-approve or human review)

We retry only when validation found something the model can plausibly fix on a
re-ask (its own arithmetic, a missing 'other' detail, a date format). We do not
burn retries on genuine data conflicts (printed total != sum of lines) or truly
missing values — those go to a human.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .backends import BackendResponse
from .prompts import SYSTEM_PROMPT, FEW_SHOT_EXAMPLES
from .routing import route, RoutingDecision
from .validate import validate_extraction, ValidationReport

DEFAULT_MAX_ATTEMPTS = 3


@dataclass
class ExtractionOutcome:
    extraction: dict
    report: ValidationReport
    routing: RoutingDecision
    attempts: int
    history: list[str] = field(default_factory=list)  # one line per attempt, for tracing

    @property
    def auto_approved(self) -> bool:
        return not self.routing.needs_human


def extract_invoice(
    document: str,
    backend,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    use_few_shot: bool = True,
    system_prompt: str = SYSTEM_PROMPT,
) -> ExtractionOutcome:
    """Extract one invoice, retrying targeted fixable errors, then route it."""
    messages: list[dict] = list(FEW_SHOT_EXAMPLES) if use_few_shot else []
    messages.append({
        "role": "user",
        "content": f"Extract the invoice data from this document:\n\n{document}",
    })

    report = ValidationReport()
    extraction: dict = {}
    history: list[str] = []
    attempt = 0

    while attempt < max_attempts:
        attempt += 1
        resp: BackendResponse = backend.extract_once(messages, system_prompt)
        extraction = resp.tool_input
        report = validate_extraction(extraction)

        if report.ok:
            history.append(f"attempt {attempt}: valid")
            break

        history.append(
            f"attempt {attempt}: {len(report.errors)} issue(s) "
            f"({'retrying' if (report.has_fixable and attempt < max_attempts) else 'stopping'})"
        )

        # Only a *fixable* problem with retries left justifies another round.
        if not report.has_fixable or attempt >= max_attempts:
            break

        # Step 4: feed back the document context + the model's own failed answer +
        # the specific error, via a tool_result on its tool_use. Forced tool_choice
        # makes the next turn re-call extract_invoice with corrections.
        messages.append({"role": "assistant", "content": resp.assistant_content})
        messages.append({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": resp.tool_use_id,
                "content": report.correction_text(),
                "is_error": True,
            }],
        })

    routing = route(extraction, report)
    return ExtractionOutcome(
        extraction=extraction,
        report=report,
        routing=routing,
        attempts=attempt,
        history=history,
    )
