"""Offline self-test: asserts every 'definition of done' item without an API key.

Uses the deterministic FakeBackend so the pipeline's logic (null handling, math
self-correction, targeted retry, batch failure handling, confidence routing) is
verified end-to-end. Run: python selftest.py
"""

from __future__ import annotations

from pathlib import Path

from invoice_pipeline import extract_invoice, FakeBackend
from invoice_pipeline import batch as batchmod
from generate_invoices import generate_invoices

SAMPLES = Path(__file__).parent / "sample_invoices"
checks = 0


def check(label: str, condition: bool):
    global checks
    checks += 1
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {label}")
    assert condition, f"FAILED: {label}"


def run(path: str, backend):
    return extract_invoice((SAMPLES / path).read_text(encoding="utf-8"), backend)


def main():
    print("Definition-of-done checks (offline, FakeBackend):\n")

    # 1. Clean varied invoice -> clean structured data, auto-approved.
    backend = FakeBackend()
    clean = run("inv_1001_clean.txt", backend)
    check("clean invoice extracts and validates", clean.report.ok)
    check("clean invoice auto-approved", clean.auto_approved)
    check("clean invoice: 3 line items parsed", len(clean.extraction["line_items"]) == 3)
    check("clean invoice: stated == calculated == 250", clean.extraction["stated_total"] == 250.0)

    # 2. Missing fields -> null (never invented), routed to human on low confidence.
    backend = FakeBackend()
    missing = run("inv_1002_missing_fields.txt", backend)
    check("missing date returned as null (not invented)", missing.extraction["invoice_date"] is None)
    check("missing-field invoice routed to human", missing.routing.needs_human)
    check("vendor still present (only the absent field is null)",
          missing.extraction["vendor_name"] == "Riverside Catering")

    # 3. Total mismatch -> flagged, routed to human.
    backend = FakeBackend()
    mismatch = run("inv_1003_total_mismatch.txt", backend)
    check("total mismatch is flagged",
          any(e.code == "total_mismatch" for e in mismatch.report.errors))
    check("total mismatch routed to human", mismatch.routing.needs_human)
    check("mismatch detail: lines sum 155 vs stated 185",
          mismatch.report.recomputed_total == 155.0 and mismatch.extraction["stated_total"] == 185.0)

    # 4. Fixable self-sum error -> retried, then auto-approved.
    backend = FakeBackend()
    fixable = run("inv_1004_fixable.txt", backend)
    check("fixable error triggered a second attempt", fixable.attempts == 2)
    check("after retry the extraction is valid", fixable.report.ok)
    check("fixed invoice auto-approved", fixable.auto_approved)
    check("corrected calculated_total == 250", fixable.extraction["calculated_total"] == 250.0)

    # 5. 100-doc batch: failures handled by custom_id, resubmit only failed.
    records = generate_invoices(100)
    check("generated exactly 100 invoices", len(records) == 100)
    transient = {"batch-007", "batch-091"}
    outcomes = batchmod.simulate_batch(records, fail_first_pass=transient)
    part = batchmod.partition(outcomes)
    check("two permanent API failures detected by custom_id",
          set(part.permanent) == {"batch-000", "batch-050"})
    check("two transient failures queued for resubmit", set(part.retryable) == transient)

    # resubmit ONLY the failed custom_ids
    retry_records = [r for r in records if r["custom_id"] in part.retryable]
    retry_part = batchmod.partition(batchmod.simulate_batch(retry_records))
    part.succeeded.update(retry_part.succeeded)
    check("resubmit recovered the transient failures", transient <= set(part.succeeded))
    check("98 succeeded after resubmit (100 - 2 permanent)", len(part.succeeded) == 98)

    # 6. Confidence routing splits the batch.
    processed = batchmod.process_succeeded(part.succeeded)
    auto = [p for p in processed if not p.routing.needs_human]
    human = [p for p in processed if p.routing.needs_human]
    check("batch produced an auto-approved set", len(auto) > 0)
    check("batch produced a human-review set", len(human) > 0)
    check("auto + human == processed", len(auto) + len(human) == len(processed))
    # every human-routed item must carry at least one reason
    check("every human-review item has a reason", all(p.routing.reasons for p in human))

    print(f"\nAll {checks} checks passed.")


if __name__ == "__main__":
    main()
