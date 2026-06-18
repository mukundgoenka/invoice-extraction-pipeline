"""System prompt and few-shot examples.

The few-shot examples (Step 5) are full tool_use turns — user document, then an
assistant turn that calls ``extract_invoice`` with the ideal arguments, then a
tool_result. They deliberately cover three structurally different layouts so the
model generalizes across formats instead of memorizing one:

  * EX1  inline list   ("2x Espresso @ $18 = $36; ...")
  * EX2  ruled table    (columns: Description / Qty / Unit / Amount)
  * EX3  narrative email (no invoice number, fuzzy payment terms)

They also model the honest behaviors we want: null for a missing invoice number
and a missing currency, and the enum 'other' + detail pattern for "pay when you can".
"""

from __future__ import annotations

SYSTEM_PROMPT = """You are a meticulous invoice data-extraction engine for a finance team. \
Extract data ONLY from the document you are given, and always answer by calling the \
extract_invoice tool.

Rules:
1. If a field is not present in the document, return null. NEVER guess or invent a \
value — a blank field is always better than a fabricated one. A guessed invoice number \
is worse than no invoice number.
2. Record every line item with at least its description and amount. If quantity or \
unit price is not shown, use null for those.
3. stated_total = the total amount exactly as PRINTED on the invoice (the \
"Total" / "Amount due" figure). Null if no total is printed.
4. calculated_total = the arithmetic sum of the line item amounts, which YOU compute. \
Add the amounts carefully. It may differ from stated_total when the invoice itself is \
wrong; if so, report what you actually compute — do not silently "fix" it to match.
5. payment_status: choose paid / unpaid / partially_paid. If none fits, use 'other' \
and put the literal status wording in payment_status_detail.
6. field_confidence: rate high / medium / low honestly for each field. Use low when the \
document is ambiguous, hard to read, or the value had to be inferred. Confident that a \
field is genuinely absent (so it's null) is still high confidence.
7. Dates go in ISO 8601 (YYYY-MM-DD). Convert any printed format; never invent a date."""


def _user(document: str) -> dict:
    return {
        "role": "user",
        "content": f"Extract the invoice data from this document:\n\n{document}",
    }


def _assistant_tool_call(tool_use_id: str, args: dict) -> dict:
    return {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": tool_use_id,
                "name": "extract_invoice",
                "input": args,
            }
        ],
    }


def _tool_result(tool_use_id: str) -> dict:
    return {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": "Recorded.",
            }
        ],
    }


# --- EX1: inline-list layout -------------------------------------------------
_EX1_DOC = """From: Brightleaf Coffee Co.
Invoice #BL-557 - March 3, 2024
Items: 2x Espresso Blend @ $18.00 = $36.00; 1x Ceramic Mug @ $12.00 = $12.00
Total due: $48.00 (PAID)"""

_EX1_ARGS = {
    "vendor_name": "Brightleaf Coffee Co.",
    "vendor_address": None,
    "invoice_number": "BL-557",
    "invoice_date": "2024-03-03",
    "due_date": None,
    "currency": "USD",
    "line_items": [
        {"description": "Espresso Blend", "quantity": 2, "unit_price": 18.00, "amount": 36.00},
        {"description": "Ceramic Mug", "quantity": 1, "unit_price": 12.00, "amount": 12.00},
    ],
    "stated_total": 48.00,
    "calculated_total": 48.00,
    "payment_status": "paid",
    "payment_status_detail": None,
    "field_confidence": {
        "vendor_name": "high",
        "invoice_number": "high",
        "invoice_date": "high",
        "total": "high",
        "line_items": "high",
    },
    "notes": None,
}

# --- EX2: ruled-table layout (no currency symbol -> currency is null) --------
_EX2_DOC = """NORTHWIND OFFICE SUPPLIES
Bill To: Acme LLC                 Invoice: NW-2024-114
Date: 2024-04-12    Due: 2024-05-12
------------------------------------------------
Description            Qty   Unit     Amount
A4 Paper (ream)        10    4.50     45.00
Stapler                 3    7.25     21.75
Ink Cartridge           2   19.99     39.98
------------------------------------------------
                       Subtotal      106.73
                       Tax (0%)        0.00
                       TOTAL         106.73
Status: Unpaid"""

_EX2_ARGS = {
    "vendor_name": "Northwind Office Supplies",
    "vendor_address": None,
    "invoice_number": "NW-2024-114",
    "invoice_date": "2024-04-12",
    "due_date": "2024-05-12",
    "currency": None,  # amounts have no symbol/code -> honest null, not assumed USD
    "line_items": [
        {"description": "A4 Paper (ream)", "quantity": 10, "unit_price": 4.50, "amount": 45.00},
        {"description": "Stapler", "quantity": 3, "unit_price": 7.25, "amount": 21.75},
        {"description": "Ink Cartridge", "quantity": 2, "unit_price": 19.99, "amount": 39.98},
    ],
    "stated_total": 106.73,
    "calculated_total": 106.73,
    "payment_status": "unpaid",
    "payment_status_detail": None,
    "field_confidence": {
        "vendor_name": "high",
        "invoice_number": "high",
        "invoice_date": "high",
        "total": "high",
        "line_items": "high",
    },
    "notes": "Currency not indicated on the document.",
}

# --- EX3: narrative email (no invoice number; 'other' payment status) --------
_EX3_DOC = """Hi Sam, thanks for the work last week. This is to invoice you for the \
consulting session on 2024-02-20 - 3 hours at $120/hour, so $360 in total. No invoice \
number on this one, just pay when you can. - Dana"""

_EX3_ARGS = {
    "vendor_name": "Dana",
    "vendor_address": None,
    "invoice_number": None,  # explicitly absent -> null, and we're confident about it
    "invoice_date": "2024-02-20",
    "due_date": None,
    "currency": "USD",
    "line_items": [
        {"description": "Consulting session", "quantity": 3, "unit_price": 120.00, "amount": 360.00},
    ],
    "stated_total": 360.00,
    "calculated_total": 360.00,
    "payment_status": "other",
    "payment_status_detail": "Pay when you can",
    "field_confidence": {
        "vendor_name": "medium",  # a first name only — genuinely ambiguous
        "invoice_number": "high",  # confident it's absent
        "invoice_date": "high",
        "total": "high",
        "line_items": "high",
    },
    "notes": "Informal invoice with no invoice number.",
}


# The full few-shot message block, prepended before the real document turn.
FEW_SHOT_EXAMPLES = [
    _user(_EX1_DOC),
    _assistant_tool_call("example_bl557", _EX1_ARGS),
    _tool_result("example_bl557"),
    _user(_EX2_DOC),
    _assistant_tool_call("example_nw114", _EX2_ARGS),
    _tool_result("example_nw114"),
    _user(_EX3_DOC),
    _assistant_tool_call("example_dana", _EX3_ARGS),
    _tool_result("example_dana"),
]
