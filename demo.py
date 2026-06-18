"""End-to-end demo of the invoice extraction pipeline.

Runs with the REAL Claude API when ANTHROPIC_API_KEY is set, otherwise falls back
to the offline scripted backend so every behavior is still demonstrable. The
three "example prompts to try" from the spec are each run explicitly with output.

    python demo.py

Set INVOICE_REAL_BATCH=1 (with a key) to run the 100-doc batch against the real
Batches API; by default the batch step is simulated locally so it's free/instant.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

try:  # optional convenience
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from invoice_pipeline import extract_invoice, AnthropicBackend, FakeBackend
from invoice_pipeline import batch as batchmod
from generate_invoices import generate_invoices

SAMPLES = Path(__file__).parent / "sample_invoices"
RULE = "=" * 70


def load_backend():
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return AnthropicBackend()
    return FakeBackend()


def _fmt_money(x):
    return "null" if x is None else f"{x:,.2f}"


def show_single(doc_path: Path, backend, title: str):
    document = doc_path.read_text(encoding="utf-8")
    outcome = extract_invoice(document, backend)
    ext = outcome.extraction

    print(f"\n{RULE}\n{title}\n  source: {doc_path.name}\n{RULE}")
    print(f"  vendor          : {ext.get('vendor_name')}")
    print(f"  invoice_number  : {ext.get('invoice_number')}")
    print(f"  invoice_date    : {ext.get('invoice_date')}")
    print(f"  currency        : {ext.get('currency')}")
    print("  line_items      :")
    for it in ext.get("line_items") or []:
        print(f"      - {it.get('description'):<32} qty={it.get('quantity')!s:<5} "
              f"amount={_fmt_money(it.get('amount'))}")
    print(f"  stated_total    : {_fmt_money(ext.get('stated_total'))}")
    print(f"  calculated_total: {_fmt_money(ext.get('calculated_total'))}  "
          f"(recomputed from lines: {_fmt_money(outcome.report.recomputed_total)})")
    print(f"  payment_status  : {ext.get('payment_status')}"
          + (f"  detail={ext.get('payment_status_detail')!r}" if ext.get('payment_status') == 'other' else ""))
    print(f"  attempts        : {outcome.attempts}   ({' -> '.join(outcome.history)})")
    if outcome.report.errors:
        print("  validation      :")
        for e in outcome.report.errors:
            print(f"      - {e}")
    else:
        print("  validation      : OK")
    print(f"  ROUTING         : {outcome.routing.destination}")
    for r in outcome.routing.reasons:
        print(f"      reason: {r}")
    return outcome


def run_three_prompts(backend):
    print(f"\n\n{RULE}\nEXAMPLE PROMPTS FROM THE SPEC\n{RULE}")

    # Prompt 1 — null for anything missing.
    print('\n>>> Prompt 1: "Extract vendor, date, line items, and total from this '
          'invoice; return null for anything missing."')
    o1 = show_single(SAMPLES / "inv_1002_missing_fields.txt", backend,
                     "PROMPT 1  (missing fields -> null, never invented)")
    print("\n  Requested fields as JSON (note the null):")
    print("  " + json.dumps({
        "vendor": o1.extraction.get("vendor_name"),
        "date": o1.extraction.get("invoice_date"),
        "line_items": o1.extraction.get("line_items"),
        "total": o1.extraction.get("stated_total"),
    }, indent=2).replace("\n", "\n  "))

    # Prompt 2 — line items don't sum to the total -> flagged.
    print('\n\n>>> Prompt 2: feed an invoice whose line items don\'t sum to the total '
          'and confirm it gets flagged.')
    o2 = show_single(SAMPLES / "inv_1003_total_mismatch.txt", backend,
                     "PROMPT 2  (total mismatch -> flagged for human)")
    flagged = any(e.code == "total_mismatch" for e in o2.report.errors)
    print(f"\n  -> total mismatch flagged: {flagged}; routed to {o2.routing.destination}")

    # Also show the clean + retry cases so all behaviors are visible.
    show_single(SAMPLES / "inv_1001_clean.txt", backend,
                "BONUS  (clean invoice -> auto-approved)")
    show_single(SAMPLES / "inv_1004_fixable.txt", backend,
                "BONUS  (fixable self-sum error -> retried, then auto-approved)")


def run_batch_demo(backend):
    print(f"\n\n{RULE}\n>>> Prompt 3: run a 100-document batch and resubmit only failed "
          f"custom_id items.\n{RULE}")
    records = generate_invoices(100)
    documents = {r["custom_id"]: r["text"] for r in records}

    real = bool(os.environ.get("INVOICE_REAL_BATCH") and
                (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")))

    if real:
        print("  Mode: REAL Message Batches API (this submits a paid 100-doc job)...")
        runner = batchmod.AnthropicBatchRunner()
        outcomes = runner.run(documents)
    else:
        print("  Mode: offline simulation of the Batches API (set INVOICE_REAL_BATCH=1 for real).")
        # Make two otherwise-clean invoices fail transiently on the first pass so
        # the resubmit-only-failures step has something to recover.
        transient = {"batch-007", "batch-091"}
        outcomes = batchmod.simulate_batch(records, fail_first_pass=transient)

    part = batchmod.partition(outcomes)
    print(f"\n  First pass over 100 invoices:")
    print(f"    succeeded : {len(part.succeeded)}")
    print(f"    retryable : {len(part.retryable)}  {part.retryable}")
    print(f"    permanent : {len(part.permanent)}  {part.permanent}  (e.g. invalid_request - need a fix)")

    # Resubmit ONLY the retryable failed custom_ids.
    if part.retryable:
        print(f"\n  Resubmitting only the {len(part.retryable)} failed custom_id(s)...")
        if real:
            retry_outcomes = batchmod.resubmit_failed(runner, part.retryable, documents)
        else:
            retry_records = [r for r in records if r["custom_id"] in part.retryable]
            retry_outcomes = batchmod.simulate_batch(retry_records)  # no transient fail this time
        retry_part = batchmod.partition(retry_outcomes)
        part.succeeded.update(retry_part.succeeded)
        print(f"    recovered : {len(retry_part.succeeded)}  {list(retry_part.succeeded)}")

    # Validate + route everything that succeeded.
    processed = batchmod.process_succeeded(part.succeeded)
    auto = [p for p in processed if not p.routing.needs_human]
    human = [p for p in processed if p.routing.needs_human]

    print(f"\n  Final tally:")
    print(f"    extracted successfully : {len(processed)}/100")
    print(f"    auto-approved          : {len(auto)}")
    print(f"    routed to human review : {len(human)}")
    print(f"    permanently failed     : {len(part.permanent)} (still need attention)")
    print(f"\n  Sample of the human-review queue (why each needs eyes):")
    for p in human[:6]:
        print(f"    {p.custom_id}: {p.routing.reasons[0]}")


def main():
    backend = load_backend()
    print(RULE)
    print(f"INVOICE EXTRACTION PIPELINE DEMO   backend = {backend.name}")
    if isinstance(backend, FakeBackend):
        print("(Running agent)")
    print(RULE)

    run_three_prompts(backend)
    run_batch_demo(backend)
    print(f"\n{RULE}\nDone.\n{RULE}")


if __name__ == "__main__":
    main()
