"""Step 1 + 2: the extraction tool and its strict JSON schema.

Why a tool (and not free-text JSON)?  When we force Claude to answer by calling
a tool whose ``input_schema`` we define, the response is *always* shaped like the
schema. That removes a whole class of "the model wrapped the JSON in prose" /
"trailing comma" parsing failures before they happen.

Two schema decisions do most of the work here:

* **Nullable fields** (``"type": ["string", "null"]``). Every field that might be
  absent from a real invoice is allowed to be ``null``. Combined with the system
  prompt ("return null, never guess"), this is what lets the model say "I don't
  know" instead of inventing an invoice number. A required *key* that is allowed
  to hold ``null`` means: the key is always present, but the value is honest.

* **enum + "other" + detail.** ``payment_status`` is an enum, but real invoices
  say things the enum can't capture ("Net 30", "pay when you can"). So the enum
  has an ``"other"`` escape hatch paired with a free-text ``payment_status_detail``
  field that captures the literal wording — no information is lost, and the
  common cases stay machine-friendly.
"""

from __future__ import annotations

# A short, reusable confidence enum applied per field (Step 7 routing reads it).
_CONFIDENCE = {
    "type": "string",
    "enum": ["high", "medium", "low"],
    "description": "How confident you are in this field. Use 'low' when the "
    "document is ambiguous, hard to read, or the value had to be inferred.",
}

_LINE_ITEM = {
    "type": "object",
    "description": "A single billed line on the invoice.",
    "properties": {
        "description": {
            "type": "string",
            "description": "What was billed, as written on the invoice.",
        },
        "quantity": {
            "type": ["number", "null"],
            "description": "Units billed, or null if the invoice doesn't show a quantity.",
        },
        "unit_price": {
            "type": ["number", "null"],
            "description": "Price per unit, or null if not shown.",
        },
        "amount": {
            "type": ["number", "null"],
            "description": "Line total for this item (quantity * unit_price as printed). "
            "Null only if the line shows no amount at all.",
        },
    },
    # Description and amount are the load-bearing fields; qty/unit_price are
    # frequently missing and stay nullable above.
    "required": ["description", "amount"],
}

EXTRACTION_TOOL = {
    "name": "extract_invoice",
    "description": (
        "Record the structured data extracted from a single invoice document. "
        "Call this for every invoice. Use null for any field not present in the "
        "document — never guess."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "vendor_name": {
                "type": ["string", "null"],
                "description": "The business or person issuing the invoice (who is owed money).",
            },
            "vendor_address": {
                "type": ["string", "null"],
                "description": "Vendor mailing address if printed, else null.",
            },
            "invoice_number": {
                "type": ["string", "null"],
                "description": "The invoice's identifier/number, or null if the invoice has none.",
            },
            "invoice_date": {
                "type": ["string", "null"],
                "description": "Issue date in ISO 8601 (YYYY-MM-DD). Null if absent. "
                "Convert any printed date format to ISO; do not invent a date.",
            },
            "due_date": {
                "type": ["string", "null"],
                "description": "Payment due date in ISO 8601 (YYYY-MM-DD), or null.",
            },
            "currency": {
                "type": ["string", "null"],
                "description": "ISO currency code (e.g. USD, EUR) if determinable from a "
                "symbol or text, else null. Don't assume USD just because of a $ if ambiguous.",
            },
            "line_items": {
                "type": "array",
                "description": "Every billed line. Empty array only if the invoice truly lists none.",
                "items": _LINE_ITEM,
            },
            "stated_total": {
                "type": ["number", "null"],
                "description": "The total amount exactly as PRINTED on the invoice "
                "(the 'Total'/'Amount due' figure), or null if none is printed.",
            },
            "calculated_total": {
                "type": ["number", "null"],
                "description": "The arithmetic sum of the line item amounts that YOU compute. "
                "Add them up carefully. This may differ from stated_total if the invoice "
                "itself contains an error — that's fine, report what you actually compute.",
            },
            "payment_status": {
                "type": "string",
                "enum": ["paid", "unpaid", "partially_paid", "other"],
                "description": "Payment state. If none of paid/unpaid/partially_paid fits, "
                "use 'other' and put the literal wording in payment_status_detail.",
            },
            "payment_status_detail": {
                "type": ["string", "null"],
                "description": "REQUIRED when payment_status is 'other': the exact status "
                "text from the invoice (e.g. 'Net 30'). Null otherwise.",
            },
            "field_confidence": {
                "type": "object",
                "description": "Per-field confidence so a human reviewer can be routed only "
                "the uncertain extractions.",
                "properties": {
                    "vendor_name": _CONFIDENCE,
                    "invoice_number": _CONFIDENCE,
                    "invoice_date": _CONFIDENCE,
                    "total": _CONFIDENCE,
                    "line_items": _CONFIDENCE,
                },
                "required": [
                    "vendor_name",
                    "invoice_number",
                    "invoice_date",
                    "total",
                    "line_items",
                ],
            },
            "notes": {
                "type": ["string", "null"],
                "description": "Anything notable for a reviewer (e.g. 'date was handwritten'), or null.",
            },
        },
        # Every key is required to be PRESENT; nullable types above let the
        # *value* be null. That's the "always answer, but answer honestly" rule.
        "required": [
            "vendor_name",
            "invoice_number",
            "invoice_date",
            "currency",
            "line_items",
            "stated_total",
            "calculated_total",
            "payment_status",
            "payment_status_detail",
            "field_confidence",
        ],
    },
}

# The list passed as ``tools=`` and the forced ``tool_choice=`` that guarantees
# Claude answers by calling extract_invoice (Step 1: "Force tool_choice").
TOOLS = [EXTRACTION_TOOL]
TOOL_CHOICE = {"type": "tool", "name": "extract_invoice"}
