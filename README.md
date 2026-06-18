Project made for assessment for BusinessLabs.org
My id is 2026-2415
# Invoice Extraction Pipeline

Turn messy invoices — any layout — into clean, **trustworthy** structured data
using Claude `tool_use` with a strict JSON schema, self-correction, a targeted
validation-retry loop, few-shot examples, batch processing, and confidence-based
human-review routing.

The problem this solves: naive extraction invents values for missing fields,
makes arithmetic errors, and gives you no way to know which results to trust.
This pipeline returns `null` instead of guessing, catches invoices whose line
items don't sum to the total, retries the errors a model can actually fix, and
sends only the *uncertain* extractions to a human.

```
finance gets clean JSON  ·  missing field -> null  ·  bad math -> flagged
fixable error -> retried  ·  100 docs overnight -> ~50% cheaper  ·  low confidence -> human
```

---

## Quick start

```bash
pip install -r requirements.txt

# Runs fully offline with a deterministic scripted backend (no key needed):
python selftest.py     # asserts every "definition of done" item (23 checks)
python demo.py         # the three spec prompts + a simulated 100-doc batch

# Run the IDENTICAL pipeline against real Claude:
export ANTHROPIC_API_KEY=sk-ant-...      # (Windows: setx ANTHROPIC_API_KEY ...)
python demo.py                            # now hits the real Messages API
INVOICE_REAL_BATCH=1 python demo.py       # also runs the real Batches API (paid)
```

`demo.py` auto-detects the key: with one set it uses `AnthropicBackend` (real
`claude-opus-4-8`); without, it falls back to `FakeBackend` so every behavior is
still demonstrable. The model-facing code (schema, prompts, retry loop, batch
requests) is identical on both paths — only the backend differs.

---

## The three example prompts (from the spec)

`python demo.py` runs each one with output:

1. **"Extract vendor, date, line items, and total from this invoice; return null
   for anything missing."** → run on a catering invoice with no date. Output has
   `"date": null` — the value is *absent*, not invented.
2. **Feed an invoice whose line items don't sum to the total** → a hardware
   invoice where lines total 155 but the printed total says 185. It's flagged
   (`total_mismatch`) and routed to `HUMAN_REVIEW`.
3. **Run a 100-document batch and resubmit only failed `custom_id` items** →
   submits 100, separates succeeded / retryable / permanent failures by
   `custom_id`, resubmits *only* the retryable ones, then routes the successful
   extractions auto vs. human.

---

## How it maps to the 7 steps

| Step | What | Where |
|---|---|---|
| 1 | Extraction tool + strict JSON schema; required + forced `tool_choice` | [`schema.py`](invoice_pipeline/schema.py) |
| 2 | Nullable fields so missing info stays missing (never guessed) | [`schema.py`](invoice_pipeline/schema.py) + [`prompts.py`](invoice_pipeline/prompts.py) |
| 3 | Self-correction: `stated_total` vs `calculated_total` vs recomputed sum | [`validate.py`](invoice_pipeline/validate.py) |
| 4 | Validation-retry loop: resend doc + failed answer + the *specific* error | [`extract.py`](invoice_pipeline/extract.py) |
| 5 | Few-shot examples across inline / table / narrative layouts | [`prompts.py`](invoice_pipeline/prompts.py) |
| 6 | Message Batches API; failures handled by `custom_id`; resubmit only failed | [`batch.py`](invoice_pipeline/batch.py) |
| 7 | Field-level confidence; low-confidence / conflicting → human review | [`routing.py`](invoice_pipeline/routing.py) |

---

## Design notes worth knowing

**Why `tool_use` and not free-text JSON.** Forcing `tool_choice` to
`extract_invoice` means the response is *always* shaped like the schema — no
"the model wrapped JSON in prose" parsing failures. We read `block.input` (an
already-decoded dict), never string-match the serialized form.

**Nullable = honest.** Every field that can be absent is typed `["string",
"null"]`, and the system prompt says *return null, never guess*. A required
*key* that may hold `null` means "always present, but truthful." A guessed
invoice number is worse than a blank one.

**Two different "totals" catch two different bugs.** The model returns both the
printed `stated_total` and its own `calculated_total`, and Python independently
re-sums the line items:

- `calculated_total` ≠ recomputed sum → the model's *own arithmetic* slipped →
  **fixable**, so the retry loop sends the exact discrepancy back and asks again.
- `stated_total` ≠ recomputed sum → the *invoice itself* is inconsistent →
  **not fixable**, so it's flagged for a human. Re-asking can't fix a bad invoice.

This is why retries are *targeted*: we only spend a retry when the model can
plausibly correct itself, never on genuine data conflicts or truly missing data.

**Confidence routing keeps humans where they matter.** The model rates each
tracked field high/medium/low. An extraction goes to a human only if validation
found an unresolved problem, a tracked field is low-confidence, a critical field
is missing, or there are no line items. Everything else auto-approves.

**Batch economics.** The Batches API runs at ~50% of standard price — the right
tool for "100 invoices arrived overnight." The large shared prefix (tools +
system + few-shot) is marked with `cache_control`, so it's cached across all 100
requests (~90% cheaper on the cached portion). Each request carries a `custom_id`
so results match back to the source invoice regardless of order, and so failures
can be resubmitted individually.

---

## Layout

```
invoice_pipeline/
  schema.py      Step 1+2  the extract_invoice tool + JSON schema (nullable, enum+other)
  prompts.py     Step 5    system prompt + few-shot examples (inline / table / narrative)
  validate.py    Step 3    self-correction + meaning-level checks (fixable vs not)
  extract.py     Step 4    single-doc extraction with the targeted retry loop
  routing.py     Step 7    human-review vs auto-approve decision + reasons
  batch.py       Step 6    Batches API build/submit/poll/collect/partition/resubmit
  backends.py              AnthropicBackend (real) + FakeBackend (offline) behind one interface
demo.py                    runs the three spec prompts + the batch demo
selftest.py                offline assertions for every definition-of-done item
generate_invoices.py       builds the 100-invoice batch (text + ground truth + seeded failures)
sample_invoices/           four hand-written invoices (clean / missing / mismatch / fixable)
```

## Using it as a library

```python
from invoice_pipeline import extract_invoice, AnthropicBackend, route

outcome = extract_invoice(open("invoice.txt").read(), AnthropicBackend())
print(outcome.extraction)          # the structured dict
print(outcome.report.errors)       # any meaning-level problems found
print(outcome.routing.destination) # AUTO_APPROVED or HUMAN_REVIEW
print(outcome.routing.reasons)     # why, if human
```

The same `extract_invoice(document, backend)` call works with `FakeBackend()`
for tests. Batch helpers live in `invoice_pipeline.batch`.

> Note: extraction relies on `tool_use` (the spec's chosen mechanism). The newer
> structured-outputs feature (`output_config.format` / `messages.parse`) is an
> alternative way to guarantee schema-valid JSON; `tool_use` is used here because
> it's the backbone the brief asks for and it doubles as the batch mechanism.
