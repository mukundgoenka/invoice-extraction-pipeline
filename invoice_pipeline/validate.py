"""Step 3: self-correction, and the validation rules the retry loop reads.

The key idea: tool_use guarantees the output is *shaped* right, but not that it's
*meaningful*. A response can be perfectly schema-valid and still have line items
that don't add up to the total. So we check meaning here, in plain Python.

Every issue we find is tagged ``fixable`` or not — this is what makes the retry
loop (Step 4) targeted instead of blind:

  * fixable=True   -> the model can plausibly correct it on a re-ask
                      (e.g. its own calculated_total doesn't match the line items
                      it listed — an arithmetic slip; or 'other' with no detail).
  * fixable=False  -> re-asking won't help. Either the *invoice itself* is
                      internally inconsistent (printed total != sum of lines), or
                      a value is genuinely missing. These go straight to a human.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Money tolerance: invoices round to cents, and floats are imprecise, so treat
# anything within a cent as equal.
TOLERANCE = 0.01

# Fields whose absence (null) means the extraction can't be trusted automatically.
CRITICAL_FIELDS = ("vendor_name", "stated_total", "line_items")


@dataclass
class ValidationError:
    code: str
    message: str
    fixable: bool

    def __str__(self) -> str:
        tag = "fixable" if self.fixable else "needs-human"
        return f"[{self.code}/{tag}] {self.message}"


@dataclass
class ValidationReport:
    errors: list[ValidationError] = field(default_factory=list)
    # The independently recomputed sum of line-item amounts (ground truth).
    recomputed_total: float | None = None

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def has_fixable(self) -> bool:
        return any(e.fixable for e in self.errors)

    @property
    def fixable_errors(self) -> list[ValidationError]:
        return [e for e in self.errors if e.fixable]

    def correction_text(self) -> str:
        """The targeted feedback sent back to the model on a retry (Step 4)."""
        lines = ["The previous extraction did not pass validation. Fix these issues "
                 "and call extract_invoice again:"]
        for e in self.fixable_errors:
            lines.append(f"  - {e.message}")
        lines.append("Keep everything else the same. Remember: never invent values — "
                     "use null for anything genuinely missing.")
        return "\n".join(lines)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _sum_line_items(line_items: Any) -> float | None:
    if not isinstance(line_items, list) or not line_items:
        return None
    total = 0.0
    saw_amount = False
    for item in line_items:
        amount = item.get("amount") if isinstance(item, dict) else None
        if _is_number(amount):
            total += float(amount)
            saw_amount = True
    return round(total, 2) if saw_amount else None


def validate_extraction(extraction: dict) -> ValidationReport:
    """Run all meaning-level checks over one extraction dict."""
    report = ValidationReport()
    errors = report.errors

    # --- structural guards (tool_use should prevent these, but never assume) --
    for key in ("line_items", "payment_status", "field_confidence"):
        if key not in extraction:
            errors.append(ValidationError(
                "missing_key", f"Required field '{key}' is missing entirely.", fixable=True))

    line_items = extraction.get("line_items")
    stated = extraction.get("stated_total")
    calculated = extraction.get("calculated_total")

    recomputed = _sum_line_items(line_items)
    report.recomputed_total = recomputed

    # --- Step 3: self-correction / math checks -------------------------------
    # (a) The model's own sum vs. the line items it listed. If these disagree,
    #     the model made an arithmetic mistake -> fixable by re-asking.
    if _is_number(calculated) and recomputed is not None:
        if abs(float(calculated) - recomputed) > TOLERANCE:
            errors.append(ValidationError(
                "calc_sum_mismatch",
                f"calculated_total ({float(calculated):.2f}) does not equal the sum of the "
                f"line item amounts ({recomputed:.2f}). Recompute calculated_total as the "
                f"exact sum of the line item amounts.",
                fixable=True,
            ))

    # (b) The PRINTED total vs. the actual sum of lines. If these disagree, the
    #     invoice itself is inconsistent -> a human must decide. Not fixable.
    if _is_number(stated) and recomputed is not None:
        if abs(float(stated) - recomputed) > TOLERANCE:
            errors.append(ValidationError(
                "total_mismatch",
                f"Line items sum to {recomputed:.2f} but the invoice's stated total is "
                f"{float(stated):.2f} (off by {abs(float(stated) - recomputed):.2f}). The "
                f"invoice appears internally inconsistent.",
                fixable=False,
            ))

    # --- enum 'other' must carry detail (Step 1 schema rule) -----------------
    if extraction.get("payment_status") == "other" and not extraction.get("payment_status_detail"):
        errors.append(ValidationError(
            "missing_status_detail",
            "payment_status is 'other' but payment_status_detail is empty. Provide the "
            "literal status wording from the invoice.",
            fixable=True,
        ))

    # --- date format sanity (cheap ISO check; not fixable by retry usually) ---
    for date_field in ("invoice_date", "due_date"):
        val = extraction.get(date_field)
        if val is not None and not _looks_iso(val):
            errors.append(ValidationError(
                "bad_date_format",
                f"{date_field} '{val}' is not ISO 8601 (YYYY-MM-DD). Reformat it.",
                fixable=True,
            ))

    # --- missing critical values -> genuinely absent, can't retry into existence
    for key in CRITICAL_FIELDS:
        if extraction.get(key) in (None, [], ""):
            errors.append(ValidationError(
                "missing_critical",
                f"Critical field '{key}' is null/empty in the document.",
                fixable=False,
            ))

    return report


def _looks_iso(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 10 or value[4] != "-" or value[7] != "-":
        return False
    y, m, d = value[:4], value[5:7], value[8:10]
    return y.isdigit() and m.isdigit() and d.isdigit() and 1 <= int(m) <= 12 and 1 <= int(d) <= 31
