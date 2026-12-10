"""Optional LLM polish layer (NVIDIA API, OpenAI-compatible).

Everything here is best-effort: any error, timeout, 429 or validator failure returns
the deterministic template unchanged. If NVIDIA_API_KEY is unset the layer is off.
"""
import hashlib
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait

DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
FALLBACK_NANO = "nvidia/nemotron-3.5-lightning-30b-a3b"
BASE_URL = os.environ.get("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
TIMEOUT_S = 8.0
SLOW_PROBE_S = 5.0

_client = None
_model = os.environ.get("LLM_MODEL") or DEFAULT_MODEL
_model_checked = False
_lock = threading.Lock()
_cache: dict[str, str] = {}
_pool = ThreadPoolExecutor(max_workers=10, thread_name_prefix="llm")

stats = {"calls": 0, "accepted": 0, "rejected": 0, "errors": 0, "cache_hits": 0, "latencies": [], "reject_reasons": {}}
pairs: list[tuple[str, str]] = []  # (template, polished) accepted rewrites, for inspection

HI_MARKERS = r"\b(hai|hain|kar|karein|kya|aap|aapka|aapke|aapki|mein|ke|ka|ki|nahi|doon|bhej|kal|din|abhi|yeh|ho|raha|rahi|se|ko|liye|yaad|rakhein|karein|kijiye|hoga|wala|wali|pe|jaldi|sirf|bhi|tha|thi|aur|ya|ek|baje|ghante)\b"
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def enabled() -> bool:
    return bool(os.environ.get("NVIDIA_API_KEY"))


def model_name() -> str:
    return _model


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(base_url=BASE_URL, api_key=os.environ.get("NVIDIA_API_KEY"), timeout=TIMEOUT_S, max_retries=0)
    return _client


def _strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"^.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)  # unclosed opening tag
    return text.strip().strip('"').strip()


def _chat(system: str, user: str, model: str = None, timeout: float = TIMEOUT_S) -> str:
    c = _get_client()
    resp = c.with_options(timeout=timeout, max_retries=0).chat.completions.create(
        model=model or _model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0,
        top_p=1,
        max_tokens=300,
        # Nemotron 3 on build.nvidia.com: reasoning is toggled via the chat template.
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return _strip_think(resp.choices[0].message.content or "")


def check_model() -> None:
    """Once: confirm the model is listed; if Super answers slower than 5s, switch to a Nano model."""
    global _model, _model_checked
    with _lock:
        if _model_checked or not enabled():
            return
        _model_checked = True
    try:
        ids = [m.id for m in _get_client().with_options(timeout=TIMEOUT_S, max_retries=0).models.list().data]
        nano = FALLBACK_NANO if FALLBACK_NANO in ids else next(
            (i for i in ids if "nemotron" in i and ("lightning" in i or "nano" in i) and "reasoning" not in i), FALLBACK_NANO)
        if _model not in ids:
            _model = nano
            return
        if "super" in _model:
            t0 = time.time()
            try:
                _chat("Reply with OK.", "OK?", timeout=SLOW_PROBE_S + 1)
                slow = time.time() - t0 > SLOW_PROBE_S
            except Exception:
                slow = True
            if slow:
                _model = nano
    except Exception:
        pass  # keep configured model; per-call fallback still protects us


def start_background_check() -> None:
    if enabled():
        threading.Thread(target=check_model, daemon=True).start()


# ---------------------------------------------------------------- validation
def _nums(text: str) -> set:
    return {n.replace(",", "") for n in NUM_RE.findall(text or "")}


def _is_hi(text: str) -> bool:
    return len(re.findall(HI_MARKERS, (text or "").lower())) >= 2


def _taboos(category: dict) -> list:
    voice = (category or {}).get("voice") or {}
    out = []
    for t in list(voice.get("vocab_taboo") or []) + list(voice.get("taboos") or []):
        w = re.split(r"\s*\(", str(t))[0].strip().lower()
        if len(w) >= 3:
            out.append(w)
    return out


def validate(original: str, candidate: str, category: dict, must_keep: list, allowed_numbers_text: str = None) -> str:
    """Return '' if ok, else the reject reason."""
    if not candidate or len(candidate) < 10:
        return "empty"
    if len(candidate) > 1.5 * max(len(original), 40):
        return "too_long"
    allowed = _nums(allowed_numbers_text if allowed_numbers_text is not None else original)
    if _nums(candidate) - allowed:
        return "new_number"
    if allowed_numbers_text is None and _nums(original) - _nums(candidate):
        return "dropped_number"
    low = candidate.lower()
    if any(t in low for t in _taboos(category)):
        return "taboo"
    if re.search(r"\b(YES|STOP)\b", candidate) or candidate.count("?") > original.count("?"):
        return "extra_cta"
    h_o, h_c = len(re.findall(HI_MARKERS, original.lower())), len(re.findall(HI_MARKERS, low))
    if (h_o >= 1 and h_c < max(1, h_o // 2)) or (h_o == 0 and h_c >= 1) or (re.search(r"[ऀ-ॿ]", candidate) and not re.search(r"[ऀ-ॿ]", original)):
        return "language_switch"
    for k in must_keep:
        if k and k.lower() not in low:
            return "dropped_fact"
    if re.search(r"https?://", candidate) and not re.search(r"https?://", original):
        return "new_url"
    return ""


def _record(reason: str):
    stats["rejected"] += 1
    stats["reject_reasons"][reason] = stats["reject_reasons"].get(reason, 0) + 1


POLISH_SYSTEM = (
    "You rewrite WhatsApp messages from Vera, magicpin's assistant for Indian local merchants. "
    "Rewrite it so it reads like a real person texting a colleague: smooth flow, merge or reorder sentences, drop "
    "robotic labels like 'Next step:' or 'Signals:', and vary the wording - do not return the input unchanged. "
    "Rules: keep EVERY name, number, date, "
    "price, offer title and source exactly as written; do not add any new fact, number, offer or claim; keep the same "
    "language and register (if the input is Hindi-English mix, keep Hindi-English mix in Roman script); do not add "
    "greetings, preambles, emojis, questions or calls to action. Output only the rewritten text."
)


def polish(core: str, category: dict, must_keep: list) -> str:
    """Rewrite the message body (without the CTA). Returns core unchanged on any failure."""
    if not enabled() or not core:
        return core
    key = hashlib.sha256(f"{_model}|{core}|{sorted(_taboos(category))}".encode("utf-8")).hexdigest()
    if key in _cache:
        stats["cache_hits"] += 1
        return _cache[key]
    stats["calls"] += 1
    t0 = time.time()
    try:
        out = _chat(POLISH_SYSTEM, core)
    except Exception:
        stats["errors"] += 1
        return core
    stats["latencies"].append(time.time() - t0)
    reason = validate(core, out, category, must_keep)
    if reason:
        _record(reason)
        result = core
    else:
        stats["accepted"] += 1
        pairs.append((core, out))
        result = out
    _cache[key] = result
    return result


def polish_many(items: list, deadline_s: float) -> list:
    """items: list of (core, category, must_keep). Runs in parallel; anything unfinished by the deadline keeps its template."""
    if not enabled() or not items:
        return [i[0] for i in items]
    futs = [_pool.submit(polish, *i) for i in items]
    wait(futs, timeout=max(0.0, deadline_s))
    return [f.result() if f.done() and not f.exception() else items[n][0] for n, f in enumerate(futs)]


ANSWER_SYSTEM = (
    "You are Vera, magicpin's assistant for an Indian local merchant. Answer the merchant's question in at most "
    "2 short sentences using ONLY the facts given. If the facts do not directly answer it, output exactly NONE. "
    "Never mention 'facts', 'context' or 'data' in your answer. In Hindi-English, Vera speaks in the feminine "
    "first person (karungi, sakti hoon, rahi hoon). "
    "Never invent numbers, prices, names or offers. Do not ask questions and do not add a call to action. "
    "Reply in {lang}. Output only the answer."
)


def answer(question: str, facts: str, hindi: bool, category: dict) -> str:
    """Short factual answer to a genuine merchant question, or '' on failure."""
    if not enabled() or not question:
        return ""
    lang = "Hindi-English mix in Roman script" if hindi else "English"
    key = hashlib.sha256(f"A|{_model}|{question}|{facts}|{lang}".encode("utf-8")).hexdigest()
    if key in _cache:
        stats["cache_hits"] += 1
        return _cache[key]
    stats["calls"] += 1
    t0 = time.time()
    try:
        out = _chat(ANSWER_SYSTEM.format(lang=lang), f"FACTS:\n{facts}\n\nQUESTION: {question}")
    except Exception:
        stats["errors"] += 1
        return ""
    stats["latencies"].append(time.time() - t0)
    if out.strip().strip(".").upper() == "NONE" or re.search(r"\b(facts?|context)\b", out, re.I) \
            or re.search(r"\b(sakta|karunga|raha hoon|dunga|bataunga)\b", out, re.I):
        _record("no_answer_or_voice")
        _cache[key] = ""
        return ""
    ref = ("Theek hai, main check karke batati hoon aapko." if hindi else "Sure, I will check and get back to you.")
    if len(out) > 320:
        reason = "too_long"
    else:
        reason = validate(ref, out, category, [], allowed_numbers_text=facts + " " + question)
        if reason == "too_long":
            reason = ""
    if reason:
        _record(reason)
        out = ""
    else:
        stats["accepted"] += 1
        pairs.append((f"Q: {question}", out))
    _cache[key] = out
    return out
