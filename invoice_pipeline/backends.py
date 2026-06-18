"""Model backends behind one tiny interface.

``extract_once(messages, system)`` makes exactly one extraction attempt and
returns a :class:`BackendResponse`. The retry loop in ``extract.py`` owns the
conversation; the backend just answers a single turn. This keeps the real Claude
call and the offline scripted fake interchangeable.

  * :class:`AnthropicBackend` — the real thing. Calls Claude with forced
    tool_choice so the answer is always an ``extract_invoice`` tool call.
  * :class:`FakeBackend` — deterministic, no API key needed. Replays canned
    extractions for the bundled sample invoices, including one that is wrong on
    the first attempt and correct on the second (to exercise the retry loop).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from .schema import TOOLS, TOOL_CHOICE

DEFAULT_MODEL = os.environ.get("INVOICE_MODEL", "claude-opus-4-8")


@dataclass
class BackendResponse:
    tool_input: dict          # the parsed extract_invoice arguments
    tool_use_id: str          # id of the tool_use block (for the tool_result on retry)
    assistant_content: Any    # appendable as an assistant turn's content


class AnthropicBackend:
    """Calls the real Claude API. Requires ANTHROPIC_API_KEY in the environment."""

    name = "Claude API"

    def __init__(self, model: str | None = None, client: Any = None, max_tokens: int = 2048):
        self.model = model or DEFAULT_MODEL
        self.max_tokens = max_tokens
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic  # imported lazily so the fake path needs no key
            self._client = anthropic.Anthropic()
        return self._client

    def extract_once(self, messages: list[dict], system: str) -> BackendResponse:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=TOOLS,
            tool_choice=TOOL_CHOICE,   # Step 1: force the tool, guarantee structure
            messages=messages,
        )
        # tool_choice guarantees a tool_use block; parse its already-decoded input.
        tool_block = next(b for b in resp.content if b.type == "tool_use")
        return BackendResponse(
            tool_input=tool_block.input,
            tool_use_id=tool_block.id,
            # resp.content (SDK objects) appends cleanly as the assistant turn.
            assistant_content=resp.content,
        )


# ---------------------------------------------------------------------------
# Offline scripted backend
# ---------------------------------------------------------------------------

def _conf(vendor="high", invoice_number="high", invoice_date="high", total="high", line_items="high"):
    return {
        "vendor_name": vendor,
        "invoice_number": invoice_number,
        "invoice_date": invoice_date,
        "total": total,
        "line_items": line_items,
    }


def _item(desc, qty, unit, amount):
    return {"description": desc, "quantity": qty, "unit_price": unit, "amount": amount}


def _mk(**overrides):
    base = {
        "vendor_name": None,
        "vendor_address": None,
        "invoice_number": None,
        "invoice_date": None,
        "due_date": None,
        "currency": "USD",
        "line_items": [],
        "stated_total": None,
        "calculated_total": None,
        "payment_status": "unpaid",
        "payment_status_detail": None,
        "field_confidence": _conf(),
        "notes": None,
    }
    base.update(overrides)
    return base


# Canned responses keyed by an invoice id that appears in the document text.
# A list value means "attempt 1, attempt 2, ..." (last entry repeats).
_SCENARIOS: dict[str, list[dict]] = {
    # Clean invoice: everything reconciles -> auto-approve.
    "INV-1001": [_mk(
        vendor_name="Acme Widgets Inc.",
        vendor_address="123 Industrial Way, Springfield",
        invoice_number="INV-1001",
        invoice_date="2024-05-01",
        line_items=[
            _item("Widget Type A", 4, 25.0, 100.0),
            _item("Widget Type B", 2, 50.0, 100.0),
            _item("Mounting Bracket", 10, 5.0, 50.0),
        ],
        stated_total=250.0,
        calculated_total=250.0,
        payment_status="paid",
    )],

    # Missing fields: the invoice has no date -> null (never invented), and the
    # model is honestly unsure -> low confidence routes it to a human.
    "INV-1002": [_mk(
        vendor_name="Riverside Catering",
        invoice_number="INV-1002",
        invoice_date=None,                      # genuinely absent -> null
        line_items=[_item("Catering services for company lunch", None, None, 480.0)],
        stated_total=480.0,
        calculated_total=480.0,
        payment_status="unpaid",
        field_confidence=_conf(invoice_date="low", total="medium"),
        notes="No invoice date printed on the document.",
    )],

    # Total mismatch: line items sum to 155 but the printed total says 185. The
    # model reports both honestly; validation flags the inconsistency for a human.
    "INV-1003": [_mk(
        vendor_name="Sunrise Hardware",
        invoice_number="INV-1003",
        invoice_date="2024-05-10",
        line_items=[
            _item("Hammer", 3, 15.0, 45.0),
            _item("Screwdriver", 5, 8.0, 40.0),
            _item("Paint Can", 2, 35.0, 70.0),
        ],
        stated_total=185.0,
        calculated_total=155.0,                 # honest sum of the lines
        payment_status="unpaid",
    )],

    # Fixable error: attempt 1 has a bad self-sum (calculated_total 150 for lines
    # that total 250). The retry loop sends the exact discrepancy back; attempt 2
    # corrects it and the extraction then auto-approves.
    "INV-1004": [
        _mk(
            vendor_name="Bluebird Print Shop",
            invoice_number="INV-1004",
            invoice_date="2024-05-15",
            line_items=[
                _item("Flyers (color)", 100, 1.5, 150.0),
                _item("Banner", 2, 50.0, 100.0),
            ],
            stated_total=250.0,
            calculated_total=150.0,             # WRONG: should be 250
            payment_status="unpaid",
        ),
        _mk(
            vendor_name="Bluebird Print Shop",
            invoice_number="INV-1004",
            invoice_date="2024-05-15",
            line_items=[
                _item("Flyers (color)", 100, 1.5, 150.0),
                _item("Banner", 2, 50.0, 100.0),
            ],
            stated_total=250.0,
            calculated_total=250.0,             # corrected
            payment_status="unpaid",
        ),
    ],
}


class FakeBackend:
    """Deterministic, key-free backend for tests and offline demos."""

    name = "Fake (scripted, offline)"

    def __init__(self, scenarios: dict[str, list[dict]] | None = None):
        self.scenarios = scenarios or _SCENARIOS
        self._attempts: dict[str, int] = {}
        self._counter = 0

    def _user_text(self, messages: list[dict]) -> str:
        parts: list[str] = []
        for m in messages:
            if m.get("role") != "user":
                continue
            content = m.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
        return "\n".join(parts)

    def extract_once(self, messages: list[dict], system: str) -> BackendResponse:
        text = self._user_text(messages)
        key = next((k for k in self.scenarios if k in text), None)

        if key is None:
            # Unknown document: answer honestly-uncertain so it routes to a human
            # rather than crashing. (Batch uses a dedicated simulator instead.)
            tool_input = _mk(field_confidence=_conf(vendor="low", total="low"),
                             notes="Fake backend has no script for this document.")
        else:
            attempts = self.scenarios[key]
            idx = min(self._attempts.get(key, 0), len(attempts) - 1)
            self._attempts[key] = self._attempts.get(key, 0) + 1
            tool_input = attempts[idx]

        self._counter += 1
        tool_use_id = f"fake_tool_use_{self._counter}"
        assistant_content = [{
            "type": "tool_use",
            "id": tool_use_id,
            "name": "extract_invoice",
            "input": tool_input,
        }]
        return BackendResponse(tool_input=tool_input, tool_use_id=tool_use_id,
                               assistant_content=assistant_content)
