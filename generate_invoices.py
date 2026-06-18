"""Generate a batch of 100 invoices for the Step 6 demo.

Each record carries both the rendered ``text`` (what a real Claude batch would
extract from) and a ground-truth ``extraction`` (what the offline simulator
replays). A handful are seeded with problems so the batch run shows real routing
variety and failure handling:

  * most            -> clean, reconcile, high confidence        -> auto-approved
  * every 13th      -> missing date + low confidence            -> human review
  * every 17th      -> stated total != sum of line items        -> human review
  * two ids         -> come back as API 'invalid_request'       -> permanent fail
  * (demo-supplied) -> transient 'api_error' on first pass only -> resubmit succeeds

Run directly to also write the documents + a manifest to sample_invoices/batch/.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

VENDORS = [
    "Acme Widgets Inc.", "Northwind Office Supplies", "Riverside Catering",
    "Sunrise Hardware", "Bluebird Print Shop", "Greenfield Logistics",
    "Pioneer Software LLC", "Harbor Freight Co.", "Maple Leaf Stationery",
    "Quantum Cleaning Services", "Atlas Components", "Cedar & Stone Design",
]

CATALOG = [
    ("Consulting hours", 120.0), ("Widget Type A", 25.0), ("Widget Type B", 50.0),
    ("A4 Paper (ream)", 4.50), ("Ink Cartridge", 19.99), ("Mounting Bracket", 5.0),
    ("Banner", 50.0), ("Flyers (color)", 1.50), ("Cleaning visit", 85.0),
    ("Freight surcharge", 32.0), ("License seat", 15.0), ("Design revision", 90.0),
]

PERMANENT_FAIL_IDS = {"batch-000", "batch-050"}  # simulate API invalid_request


def _conf(**over):
    base = {"vendor_name": "high", "invoice_number": "high", "invoice_date": "high",
            "total": "high", "line_items": "high"}
    base.update(over)
    return base


def _round(x: float) -> float:
    return round(x + 1e-9, 2)


def generate_invoices(n: int = 100, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    records: list[dict] = []

    for i in range(n):
        cid = f"batch-{i:03d}"
        vendor = rng.choice(VENDORS)
        num_items = rng.randint(1, 4)
        items = []
        for _ in range(num_items):
            desc, unit = rng.choice(CATALOG)
            qty = rng.randint(1, 12)
            items.append({"description": desc, "quantity": qty,
                          "unit_price": unit, "amount": _round(qty * unit)})
        line_sum = _round(sum(it["amount"] for it in items))
        date = f"2024-{rng.randint(1, 9):02d}-{rng.randint(1, 28):02d}"
        invoice_number = f"{vendor.split()[0][:3].upper()}-{1000 + i}"
        status = rng.choice(["paid", "unpaid", "partially_paid"])

        # defaults -> a clean, reconciling invoice
        stated = line_sum
        calculated = line_sum
        confidence = _conf()
        notes = None
        tag = "clean"

        if i % 17 == 0 and i != 0:
            # internal inconsistency: printed total is off from the line sum
            stated = _round(line_sum + rng.choice([10.0, -15.0, 22.5]))
            tag = "total_mismatch"
        elif i % 13 == 0 and i != 0:
            # missing date + honest low confidence
            date = None
            confidence = _conf(invoice_date="low", total="medium")
            notes = "No invoice date printed."
            tag = "low_confidence"

        extraction = {
            "vendor_name": vendor,
            "vendor_address": None,
            "invoice_number": invoice_number,
            "invoice_date": date,
            "due_date": None,
            "currency": "USD",
            "line_items": items,
            "stated_total": stated,
            "calculated_total": calculated,
            "payment_status": status,
            "payment_status_detail": None,
            "field_confidence": confidence,
            "notes": notes,
        }

        record = {"custom_id": cid, "text": _render(vendor, invoice_number, date, items, stated, status),
                  "extraction": extraction, "tag": tag}
        if cid in PERMANENT_FAIL_IDS:
            record["error_type"] = "invalid_request"
            record["tag"] = "api_invalid_request"
        records.append(record)

    return records


def _render(vendor, number, date, items, stated, status) -> str:
    lines = [vendor, f"Invoice: {number}", f"Date: {date or 'N/A'}", ""]
    lines.append(" Qty  Description            Unit      Amount")
    for it in items:
        lines.append(f" {it['quantity']:>3}  {it['description']:<20} {it['unit_price']:>7.2f}  "
                     f"{it['amount']:>9.2f}")
    lines += ["", f"                         TOTAL:  $ {stated:>8.2f}", f"Status: {status}"]
    return "\n".join(lines)


if __name__ == "__main__":
    records = generate_invoices()
    out_dir = Path(__file__).parent / "sample_invoices" / "batch"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for rec in records:
        (out_dir / f"{rec['custom_id']}.txt").write_text(rec["text"], encoding="utf-8")
        manifest.append({"custom_id": rec["custom_id"], "tag": rec["tag"]})
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    from collections import Counter
    counts = Counter(r["tag"] for r in records)
    print(f"Wrote {len(records)} invoices to {out_dir}")
    for tag, c in sorted(counts.items()):
        print(f"  {tag:24} {c}")
