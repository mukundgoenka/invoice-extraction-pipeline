"""Invoice extraction pipeline.

Turns messy invoices (any layout) into clean, trustworthy structured data using
Claude tool_use with a strict JSON schema, plus self-correction, a targeted
validation-retry loop, batch processing, and confidence-based human-review
routing.

Public entry points:
    extract_invoice(document, backend)        -> ExtractionOutcome   (single doc)
    route(extraction, report)                 -> RoutingDecision     (human vs auto)
    AnthropicBackend / FakeBackend            -> pluggable model backends
    batch helpers in invoice_pipeline.batch   -> 100-doc overnight runs
"""

from .schema import EXTRACTION_TOOL, TOOLS, TOOL_CHOICE
from .extract import extract_invoice, ExtractionOutcome
from .validate import validate_extraction, ValidationReport, ValidationError
from .routing import route, RoutingDecision
from .backends import AnthropicBackend, FakeBackend, BackendResponse

__all__ = [
    "EXTRACTION_TOOL",
    "TOOLS",
    "TOOL_CHOICE",
    "extract_invoice",
    "ExtractionOutcome",
    "validate_extraction",
    "ValidationReport",
    "ValidationError",
    "route",
    "RoutingDecision",
    "AnthropicBackend",
    "FakeBackend",
    "BackendResponse",
]
