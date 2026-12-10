# Vera bot — magicpin AI Challenge

FastAPI service implementing the 5 judge endpoints (`/v1/context`, `/v1/tick`, `/v1/reply`, `/v1/healthz`, `/v1/metadata`, plus optional `/v1/teardown`).

**Run locally:** `pip install -r requirements.txt && uvicorn main:app --port 8080`
**Smoke test:** `python test_local.py` (loads `dataset/`, ticks all seed triggers, exercises reply rules)
**Deploy:** Render blueprint in `render.yaml`.

## Approach
- **Deterministic, no LLM calls.** A template-first composer routes each trigger `kind` to one of ~9 family templates (digest/compliance, performance, account, event, reputation, planning/ask, seasonal, customer-facing), with a generic fallback for unknown kinds.
- Every message opens with the merchant/customer name and the why-now, cites only numbers present in the pushed contexts (performance vs `peer_stats`, digest source/trial size, offer prices, dates, slots), uses service@price offers (merchant's active offers first, then category `offer_catalog`), scrubs the category's `vocab_taboo`, and ends with exactly one CTA.
- Hindi-English code-mix when the merchant's `languages` include `hi` (or the customer's `language_pref` mentions hi). Customer-scope triggers are sent as `merchant_on_behalf`.
- Missing fields → the sentence is skipped, never invented. Customer triggers without a loaded customer context are skipped.
- `/v1/tick`: drops expired / suppressed / unloaded triggers, sorts by urgency, max 10 actions, one per (merchant, customer) per tick.
- **Reply classifier** (ordered rules): auto-reply (repeated text or canned phrases → one owner nudge, then end) → opt-out (polite end) → intent (immediate concrete next step, no more questions) → abuse (calm redirect) → off-topic like GST/loan/tax (decline + back to offer) → later/busy (wait 1800s) → otherwise brief contextual answer. Ends after 3 unproductive turns. Replies switch to Hinglish when the merchant writes in Hindi.
- Every handler is wrapped so the bot never returns a 500.

## Optional LLM polish (`llm.py`)
Off unless `NVIDIA_API_KEY` is set (Render env var, never committed). Uses the NVIDIA OpenAI-compatible API (`LLM_MODEL`, default `nvidia/nemotron-3.5-super-vl-120b-a12b`; switches to `nvidia/nemotron-3.5-lightning-30b-a3b` if Super is unlisted or answers slower than 5s). Reasoning disabled via `chat_template_kwargs`, `<think>` stripped, temperature 0, 8s hard timeout, no retries.
- The LLM only rewrites the message body; the template's CTA sentence is appended untouched, so there is always exactly one CTA, last.
- Validator falls back to the template if the rewrite adds or drops a number, uses a taboo word, adds a question/YES/STOP, switches language, drops a name/offer, or grows >1.5x. Results are cached by input hash.
- `/v1/tick` polishes in parallel within an 18s budget; unfinished items ship as templates. `/v1/reply` uses the LLM only for genuine merchant questions, answering from pushed context only.

## Tradeoffs
- Templates are predictable, fast (<10 ms) and cannot hallucinate, but are less fluent and less adaptive than an LLM composer; free-text questions get a generic contextual answer.
- Keyword classification can misfire on mixed messages. "yes but later" / "haan kal karo" is treated as intent and scheduled for the stated time. Hostile/off-topic turns don't count toward the 3-turn no-engagement limit.
- State is in memory (fine for a single-process test window; lost on restart).

## What context would help most
- Merchant's past reply/engagement rates per trigger kind (to choose send vs. hold).
- Exact owner name/gender for salutations, and per-locality social-proof numbers (what peers nearby did).
- Real slot availability and offer inventory for customer-facing messages.
