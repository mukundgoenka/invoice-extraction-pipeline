"""Step 7: route each extraction to a human reviewer or straight through.

The whole point of the pipeline is to spend scarce human attention only where it
helps. An extraction goes to a human if ANY of these hold:

  * validation found a non-fixable problem (a real total mismatch, or a missing
    critical field) that survived the retry loop,
  * the model reported low confidence in a tracked field,
  * the enum 'other' path is missing its detail, or there are no line items.

Otherwise it's auto-approved. The decision carries human-readable reasons so the
review queue explains itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .validate import ValidationReport

# Field-confidence keys that, when "low", force human review.
_CONFIDENCE_KEYS = ("vendor_name", "invoice_number", "invoice_date", "total", "line_items")


@dataclass
class RoutingDecision:
    needs_human: bool
    reasons: list[str] = field(default_factory=list)

    @property
    def destination(self) -> str:
        return "HUMAN_REVIEW" if self.needs_human else "AUTO_APPROVED"


def route(extraction: dict, report: ValidationReport) -> RoutingDecision:
    reasons: list[str] = []

    # 1. Any validation error that's still present means it wasn't auto-fixed.
    for err in report.errors:
        if err.code == "total_mismatch":
            reasons.append("Totals don't reconcile: " + err.message)
        elif err.code == "missing_critical":
            reasons.append("Missing critical data: " + err.message)
        elif err.code == "missing_status_detail":
            reasons.append("Payment status 'other' without detail.")
        elif err.code == "bad_date_format":
            reasons.append(err.message)
        else:
            reasons.append(err.message)

    # 2. Low model confidence on any tracked field.
    confidence = extraction.get("field_confidence") or {}
    low = [k for k in _CONFIDENCE_KEYS if confidence.get(k) == "low"]
    if low:
        reasons.append("Low model confidence in: " + ", ".join(low) + ".")

    # 3. No line items at all is suspicious for an invoice.
    if not extraction.get("line_items"):
        reasons.append("No line items were extracted.")

    return RoutingDecision(needs_human=bool(reasons), reasons=reasons)
