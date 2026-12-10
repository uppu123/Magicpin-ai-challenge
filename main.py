"""Vera bot - deterministic template composer for the magicpin AI Challenge.

No LLM calls: every message is built from templates filled with real context fields.
"""
import asyncio
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI, Request
import json
import os

from fastapi.responses import HTMLResponse, JSONResponse

import llm

app = FastAPI(title="Vera bot", version="1.0.0")
START = time.time()
TICK_BUDGET_S = 18.0
REPLY_BUDGET_S = 20.0
llm.start_background_check()
SCOPES = ("category", "merchant", "customer", "trigger")

contexts: dict[tuple[str, str], dict] = {}  # (scope, id) -> {"version", "payload"}
used_suppression: set[str] = set()
conversations: dict[str, dict] = {}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def ok(data: dict, status: int = 200) -> JSONResponse:
    return JSONResponse(status_code=status, content=data)


def get_ctx(scope: str, cid: Optional[str]) -> Optional[dict]:
    if not cid:
        return None
    c = contexts.get((scope, cid))
    return c["payload"] if c else None


# ---------------------------------------------------------------- helpers
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def parse_dt(s: Any) -> Optional[datetime]:
    if not s or not isinstance(s, str):
        return None
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d
    except Exception:
        return None


def fmt_date(s: Any) -> Optional[str]:
    d = parse_dt(s)
    return f"{d.day} {MONTHS[d.month - 1]}" if d else None


def pct(x: Any, signed: bool = True) -> Optional[str]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    v = v * 100 if abs(v) <= 1.5 else v
    return f"{v:+.0f}%" if signed else f"{abs(v):.0f}%"


def num(x: Any) -> Optional[str]:
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return f"{x:,.0f}" if float(x).is_integer() or abs(x) >= 10 else f"{x}"
    return None


def human(s: Any) -> str:
    return str(s).replace("_", " ").strip() if s else ""


def is_hindi(merchant: dict, customer: Optional[dict] = None) -> bool:
    if customer:
        pref = str((customer.get("identity") or {}).get("language_pref", "")).lower()
        return "hi" in pref
    langs = (merchant.get("identity") or {}).get("languages") or []
    return any(str(l).lower().startswith("hi") for l in langs)


def T(hi: bool, en: str, hin: str) -> str:
    return hin if hi else en


def merchant_salutation(merchant: dict, category: dict) -> str:
    ident = merchant.get("identity") or {}
    first = ident.get("owner_first_name")
    name = ident.get("name") or "there"
    if first:
        if category.get("slug") == "dentists":
            return f"Dr. {first}"
        return first
    return name


def biz_name(merchant: dict) -> str:
    return (merchant.get("identity") or {}).get("name") or "your business"


def pick_offer(merchant: dict, category: dict) -> Optional[str]:
    for o in merchant.get("offers") or []:
        if o.get("status") == "active" and "@" in str(o.get("title", "")):
            return o["title"]
    for o in merchant.get("offers") or []:
        if o.get("status") == "active" and o.get("title"):
            return o["title"]
    for o in category.get("offer_catalog") or []:
        if o.get("type") == "service_at_price" and o.get("title"):
            return o["title"]
    for o in category.get("offer_catalog") or []:
        if o.get("title"):
            return o["title"]
    return None


def find_digest(category: dict, item_id: Optional[str], kinds: tuple = ()) -> Optional[dict]:
    digest = category.get("digest") or []
    if item_id:
        for d in digest:
            if d.get("id") == item_id:
                return d
    for d in digest:
        if kinds and d.get("kind") in kinds:
            return d
    return None


def scrub_taboo(text: str, category: dict) -> str:
    voice = category.get("voice") or {}
    taboos = list(voice.get("vocab_taboo") or []) + list(voice.get("taboos") or [])
    for t in taboos:
        word = re.split(r"\s*\(", str(t))[0].strip()
        if len(word) < 3:
            continue
        text = re.sub(re.escape(word), "", text, flags=re.IGNORECASE)
    text = re.sub(r" {2,}", " ", text).replace(" ,", ",").replace(" .", ".")
    return text.strip()


def join(parts: list) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())


def perf_line(merchant: dict, category: dict, hi: bool) -> Optional[str]:
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    views, calls, ctr = perf.get("views"), perf.get("calls"), perf.get("ctr")
    if views is None or calls is None:
        return None
    s = T(hi, f"Last {perf.get('window_days', 30)} days: {num(views)} views, {num(calls)} calls",
          f"Pichhle {perf.get('window_days', 30)} din: {num(views)} views, {num(calls)} calls")
    if ctr is not None and peer.get("avg_ctr"):
        s += T(hi, f", CTR {ctr*100:.1f}% vs peer avg {peer['avg_ctr']*100:.1f}%",
               f", CTR {ctr*100:.1f}% (peer avg {peer['avg_ctr']*100:.1f}%)")
    return s + "."


# ---------------------------------------------------------------- composers
# Each returns (body_parts, cta_sentence, cta_type, template_params_extra, rationale)

def c_digest(kind, trg, m, cat, cust, hi, sal):
    p = trg.get("payload") or {}
    item_id = p.get("top_item_id") or p.get("digest_item_id") or p.get("alert_id")
    kinds = {"research_digest": ("research",), "regulation_change": ("compliance",),
             "cde_opportunity": ("cde",), "supply_alert": ("supply", "alert")}.get(kind, ())
    d = find_digest(cat, item_id, kinds)
    parts = []
    if not d:
        return None
    src = f" ({d['source']})" if d.get("source") else ""
    lead = {"regulation_change": T(hi, "compliance update", "compliance update"),
            "supply_alert": T(hi, "supply alert", "supply alert"),
            "cde_opportunity": T(hi, "CDE opportunity", "CDE opportunity")}.get(kind, T(hi, "new research", "nayi research"))
    parts.append(f"{sal}, {lead}{src}: {d.get('title', '')}.")
    if d.get("trial_n"):
        parts.append(T(hi, f"Trial size n={num(d['trial_n'])}.", f"Trial size n={num(d['trial_n'])}."))
    if d.get("summary"):
        parts.append(d["summary"])
    if p.get("affected_batches"):
        parts.append(T(hi, f"Affected batches: {', '.join(p['affected_batches'])}.",
                       f"Affected batches: {', '.join(p['affected_batches'])}."))
    dl = fmt_date(p.get("deadline_iso") or d.get("date"))
    if dl:
        parts.append(T(hi, f"Key date: {dl}.", f"Date yaad rakhein: {dl}."))
    if p.get("credits") or d.get("credits"):
        parts.append(f"{p.get('credits') or d.get('credits')} CDE credits.")
    seg = d.get("patient_segment")
    agg = m.get("customer_aggregate") or {}
    if seg == "high_risk_adults" and agg.get("high_risk_adult_count"):
        parts.append(T(hi, f"This touches your {num(agg['high_risk_adult_count'])} high-risk adult patients.",
                       f"Yeh aapke {num(agg['high_risk_adult_count'])} high-risk adult patients ko affect karta hai."))
    if d.get("actionable"):
        parts.append(T(hi, f"Suggested step: {d['actionable']}.", f"Next step: {d['actionable']}."))
    cta = T(hi, "Want me to draft a 1-page summary + patient WhatsApp note? Reply YES or STOP.",
            "Kya main 1-page summary + customer WhatsApp note draft kar doon? Reply YES ya STOP.")
    return parts, cta, "binary_yes_stop", [d.get("title", "")], f"{kind}: digest item {d.get('id')} with source cited; offers drafted follow-up (effort externalization)"


def c_perf(kind, trg, m, cat, cust, hi, sal):
    p = trg.get("payload") or {}
    metric = human(p.get("metric") or "views")
    dp = pct(p.get("delta_pct"))
    parts = []
    if dp:
        win = re.sub(r"^(\d+)d$", r"\1 days", str(p.get("window") or "7d"))
        win = T(hi, win, win.replace("days", "din"))
        if kind == "perf_spike":
            parts.append(T(hi, f"{sal}, your {metric} are up {dp} in the last {win}.",
                           f"{sal}, aapke {metric} pichhle {win} mein {dp} badhe hain."))
        else:
            parts.append(T(hi, f"{sal}, your {metric} moved {dp} in the last {win}.",
                           f"{sal}, aapke {metric} pichhle {win} mein {dp} change hue hain."))
    else:
        parts.append(T(hi, f"{sal}, quick look at {biz_name(m)}'s numbers.",
                       f"{sal}, {biz_name(m)} ke numbers dekhe."))
    if p.get("vs_baseline") is not None:
        parts.append(T(hi, f"Baseline was {num(p['vs_baseline'])}.", f"Baseline {num(p['vs_baseline'])} tha."))
    if p.get("likely_driver"):
        parts.append(T(hi, f"Likely driver: {human(p['likely_driver'])}.", f"Likely reason: {human(p['likely_driver'])}."))
    if p.get("is_expected_seasonal") and p.get("season_note"):
        parts.append(T(hi, f"This is the expected seasonal pattern ({human(p['season_note'])}), so no panic.",
                       f"Yeh seasonal pattern hai ({human(p['season_note'])}), ghabrane ki baat nahi."))
    pl = perf_line(m, cat, hi)
    if pl:
        parts.append(pl)
    offer = pick_offer(m, cat)
    if kind == "perf_spike":
        cta = T(hi, "Want me to post a follow-up to ride this momentum? Reply YES or STOP.",
                "Is momentum ke liye ek follow-up post daal doon? Reply YES ya STOP.")
    elif offer:
        parts.append(T(hi, f"A Google post pushing '{offer}' usually lifts calls fastest.",
                       f"'{offer}' wala Google post calls jaldi badhata hai."))
        cta = T(hi, "Shall I draft that post for you? Reply YES or STOP.",
                "Main woh post draft kar doon? Reply YES ya STOP.")
    else:
        cta = T(hi, "Shall I draft a recovery post? Reply YES or STOP.", "Recovery post draft kar doon? Reply YES ya STOP.")
    return parts, cta, "binary_yes_stop", [metric, dp or ""], f"{kind}: performance delta from trigger + 30d perf vs peer; one concrete fix"


def c_account(kind, trg, m, cat, cust, hi, sal):
    p = trg.get("payload") or {}
    sub = m.get("subscription") or {}
    parts = []
    if kind == "renewal_due":
        days = p.get("days_remaining", sub.get("days_remaining"))
        plan = p.get("plan") or sub.get("plan")
        if days is not None:
            parts.append(T(hi, f"{sal}, your {plan or 'magicpin'} plan ends in {days} days.",
                           f"{sal}, aapka {plan or 'magicpin'} plan {days} din mein khatam ho raha hai."))
        else:
            parts.append(T(hi, f"{sal}, your plan renewal is coming up.", f"{sal}, aapka plan renewal aa raha hai."))
        if p.get("renewal_amount"):
            parts.append(T(hi, f"Renewal is ₹{num(p['renewal_amount'])}.", f"Renewal ₹{num(p['renewal_amount'])} ka hai."))
        pl = perf_line(m, cat, hi)
        if pl:
            parts.append(T(hi, "What the plan delivered: ", "Plan se mila: ") + pl)
        cta = T(hi, "Want me to send the renewal link now? Reply YES or STOP.", "Renewal link abhi bhej doon? Reply YES ya STOP.")
    elif kind == "winback_eligible":
        parts.append(T(hi, f"{sal}, it's been {p.get('days_since_expiry', 'a few')} days since {biz_name(m)}'s plan lapsed.",
                       f"{sal}, {biz_name(m)} ka plan expire hue {p.get('days_since_expiry', 'kuch')} din ho gaye."))
        if p.get("perf_dip_pct") is not None:
            parts.append(T(hi, f"Visibility is {pct(p['perf_dip_pct'])} since then.", f"Tab se visibility {pct(p['perf_dip_pct'])} hai."))
        if p.get("lapsed_customers_added_since_expiry"):
            parts.append(T(hi, f"{p['lapsed_customers_added_since_expiry']} more customers have lapsed meanwhile.",
                           f"Is beech {p['lapsed_customers_added_since_expiry']} aur customers lapse ho gaye."))
        cta = T(hi, "Want me to reactivate with your old settings? Reply YES or STOP.",
                "Purani settings ke saath reactivate kar doon? Reply YES ya STOP.")
    elif kind == "gbp_unverified":
        parts.append(T(hi, f"{sal}, {biz_name(m)}'s Google profile is still unverified.",
                       f"{sal}, {biz_name(m)} ka Google profile abhi unverified hai."))
        if p.get("estimated_uplift_pct"):
            parts.append(T(hi, f"Verified profiles typically see about {pct(p['estimated_uplift_pct'], False)} more visibility.",
                           f"Verified profiles ko lagbhag {pct(p['estimated_uplift_pct'], False)} zyada visibility milti hai."))
        if p.get("verification_path"):
            parts.append(T(hi, f"Path: {human(p['verification_path'])}, about 5 minutes of your time.",
                           f"Tarika: {human(p['verification_path'])}, sirf 5 minute ka kaam."))
        cta = T(hi, "Shall I start verification for you? Reply YES or STOP.", "Verification shuru kar doon? Reply YES ya STOP.")
    else:  # dormant_with_vera
        days = p.get("days_since_last_merchant_message")
        parts.append(T(hi, f"{sal}, {'it has been ' + str(days) + ' days since we last spoke' if days else 'checking in'}.",
                       f"{sal}, {'humari pichhli baat ko ' + str(days) + ' din ho gaye' if days else 'ek quick update'}."))
        pl = perf_line(m, cat, hi)
        if pl:
            parts.append(pl)
        offer = pick_offer(m, cat)
        if offer:
            parts.append(T(hi, f"I can put '{offer}' in front of nearby searchers this week.",
                           f"Main is hafte '{offer}' ko nearby searchers tak pahuncha sakti hoon."))
        cta = T(hi, "Want me to set it up? Reply YES or STOP.", "Set up kar doon? Reply YES ya STOP.")
    return parts, cta, "binary_yes_stop", [biz_name(m)], f"{kind}: account-state nudge with real plan/perf numbers"


def c_event(kind, trg, m, cat, cust, hi, sal):
    p = trg.get("payload") or {}
    offer = pick_offer(m, cat)
    parts = []
    if kind == "ipl_match_today":
        match = p.get("match") or "IPL match"
        t = parse_dt(p.get("match_time_iso"))
        when = f" at {t.strftime('%I:%M %p').lstrip('0')}" if t else ""
        venue = f" ({p['venue']})" if p.get("venue") else ""
        parts.append(T(hi, f"{sal}, {match} is on today{when}{venue}.", f"{sal}, aaj {match} hai{when}{venue}."))
        dig = find_digest(cat, None, ("seasonal", "trend"))
        if dig and "ipl" in str(dig.get("id", "")).lower() and dig.get("summary"):
            parts.append(dig["summary"])
        if offer:
            parts.append(T(hi, f"A match-time push on '{offer}' fits this window.",
                           f"Match time pe '{offer}' push karna sahi rahega."))
        cta = T(hi, "Want me to publish a match-night post now? Reply YES or STOP.",
                "Match-night post abhi publish kar doon? Reply YES ya STOP.")
    else:
        fest = p.get("festival") or "the festival"
        d = fmt_date(p.get("date"))
        du = p.get("days_until")
        when = f" on {d}" if d else ""
        parts.append(T(hi, f"{sal}, {fest} is coming up{when}{f' ({du} days away)' if du is not None else ''}.",
                       f"{sal}, {fest}{' ' + d + ' ko' if d else ''} aa raha hai{f' ({du} din baaki)' if du is not None else ''}."))
        if offer:
            parts.append(T(hi, f"Early listings with a clear price like '{offer}' get the first wave of searches.",
                           f"'{offer}' jaisa clear price wala offer pehli searches pakadta hai."))
        cta = T(hi, f"Want me to draft a {fest} offer post? Reply YES or STOP.",
                f"{fest} offer post draft kar doon? Reply YES ya STOP.")
    return parts, cta, "binary_yes_stop", [p.get("match") or p.get("festival") or "", offer or ""], f"{kind}: time-bound event + merchant's service@price offer"


def c_reputation(kind, trg, m, cat, cust, hi, sal):
    p = trg.get("payload") or {}
    parts = []
    if kind == "review_theme_emerged":
        theme = human(p.get("theme") or "a review theme")
        occ = p.get("occurrences_30d")
        parts.append(T(hi, f"{sal}, '{theme}' came up in {occ} reviews in the last 30 days" if occ else f"{sal}, '{theme}' is showing up in reviews",
                       f"{sal}, pichhle 30 din mein {occ} reviews mein '{theme}' aaya hai" if occ else f"{sal}, reviews mein '{theme}' aa raha hai")
                     + (f" ({human(p['trend'])})." if p.get("trend") else "."))
        if p.get("common_quote"):
            parts.append(T(hi, f"One customer wrote: \"{p['common_quote']}\".", f"Ek customer ne likha: \"{p['common_quote']}\"."))
        cta = T(hi, "Want me to draft a polite public reply for these reviews? Reply YES or STOP.",
                "In reviews ka polite reply draft kar doon? Reply YES ya STOP.")
    elif kind == "milestone_reached":
        metric = human(p.get("metric") or "reviews")
        parts.append(T(hi, f"{sal}, {biz_name(m)} is at {num(p.get('value_now'))} {metric}, close to {num(p.get('milestone_value'))}." if p.get("value_now") else f"{sal}, {biz_name(m)} is near a milestone.",
                       f"{sal}, {biz_name(m)} abhi {num(p.get('value_now'))} {metric} pe hai, {num(p.get('milestone_value'))} bas paas hai." if p.get("value_now") else f"{sal}, {biz_name(m)} milestone ke paas hai."))
        if p.get("value_now") and p.get("milestone_value"):
            gap = p["milestone_value"] - p["value_now"]
            parts.append(T(hi, f"Just {gap} more to go.", f"Sirf {gap} aur chahiye."))
        cta = T(hi, "Want me to send a review request to your recent customers? Reply YES or STOP.",
                "Recent customers ko review request bhej doon? Reply YES ya STOP.")
    else:  # competitor_opened
        name = p.get("competitor_name")
        dist = p.get("distance_km")
        if name:
            parts.append(T(hi, f"{sal}, {name} opened {f'{dist} km away ' if dist else 'nearby '}" + (f"on {fmt_date(p.get('opened_date'))}." if fmt_date(p.get("opened_date")) else "."),
                           f"{sal}, {name} {f'{dist} km door ' if dist else 'paas mein '}khula hai" + (f" ({fmt_date(p.get('opened_date'))})." if fmt_date(p.get("opened_date")) else ".")))
        else:
            parts.append(T(hi, f"{sal}, a new competitor opened near {biz_name(m)}.", f"{sal}, {biz_name(m)} ke paas naya competitor khula hai."))
        if p.get("their_offer"):
            parts.append(T(hi, f"Their headline offer: {p['their_offer']}.", f"Unka offer: {p['their_offer']}."))
        offer = pick_offer(m, cat)
        if offer:
            parts.append(T(hi, f"Your '{offer}' plus your reviews is a strong counter.", f"Aapka '{offer}' aur reviews strong jawab hain."))
        cta = T(hi, "Want me to refresh your listing to highlight it? Reply YES or STOP.",
                "Listing refresh karke highlight kar doon? Reply YES ya STOP.")
    return parts, cta, "binary_yes_stop", [biz_name(m)], f"{kind}: reputation/competition signal with verifiable numbers"


def c_planning(kind, trg, m, cat, cust, hi, sal):
    p = trg.get("payload") or {}
    parts = []
    if kind == "active_planning_intent":
        topic = human(p.get("intent_topic") or "your plan")
        parts.append(T(hi, f"{sal}, following up on {topic}" + (f' - you said "{p["merchant_last_message"]}".' if p.get("merchant_last_message") else "."),
                       f"{sal}, {topic} pe follow-up" + (f' - aapne kaha tha "{p["merchant_last_message"]}".' if p.get("merchant_last_message") else ".")))
        offer = pick_offer(m, cat)
        if offer:
            parts.append(T(hi, f"I'll structure it like your '{offer}': one clear service, one price, one booking slot.",
                           f"Main ise '{offer}' jaisa rakhungi: ek service, ek price, ek booking slot."))
        cta = T(hi, "Shall I send the draft now? Reply YES or STOP.", "Draft abhi bhej doon? Reply YES ya STOP.")
        return parts, cta, "binary_yes_stop", [topic], f"{kind}: merchant already showed intent; moving straight to a draft"
    # curious_ask_due
    parts.append(T(hi, f"{sal}, quick question for {biz_name(m)} this week.", f"{sal}, {biz_name(m)} ke liye ek quick sawaal."))
    trend = (cat.get("trend_signals") or [None])[0]
    if trend and trend.get("query") and trend.get("delta_yoy") is not None:
        parts.append(T(hi, f"Searches for '{trend['query']}' are {pct(trend['delta_yoy'])} YoY.",
                       f"'{trend['query']}' ki searches {pct(trend['delta_yoy'])} YoY hain."))
    cta = T(hi, "Which service are customers asking for most this week?", "Is hafte customers sabse zyada kaunsi service pooch rahe hain?")
    return parts, cta, "open_ended", [biz_name(m)], f"{kind}: asking-the-merchant lever with a category trend hook"


def c_seasonal(kind, trg, m, cat, cust, hi, sal):
    p = trg.get("payload") or {}
    parts = [T(hi, f"{sal}, {human(p.get('season') or 'season')} demand shift is here.",
               f"{sal}, {human(p.get('season') or 'season')} ka demand shift aa gaya hai.")]
    trends = p.get("trends") or []
    if trends:
        parts.append(T(hi, "Signals: ", "Signals: ") + ", ".join(human(t).replace(" +", " +").replace(" -", " -") for t in trends[:4]) + ".")
    cta = T(hi, "Want a shelf + Google post plan for this week? Reply YES or STOP.",
            "Is hafte ka shelf + Google post plan bhej doon? Reply YES ya STOP.")
    return parts, cta, "binary_yes_stop", [human(p.get("season"))], f"{kind}: category-level seasonal demand data"


def c_customer(kind, trg, m, cat, cust, hi, sal):
    p = trg.get("payload") or {}
    cname = (cust.get("identity") or {}).get("name") or "there"
    rel = cust.get("relationship") or {}
    bn = biz_name(m)
    offer = pick_offer(m, cat)
    parts = []
    slots = p.get("available_slots") or p.get("next_session_options") or []
    slot_labels = [s.get("label") for s in slots if isinstance(s, dict) and s.get("label")]
    if kind == "recall_due":
        svc = human(p.get("service_due") or "check-up")
        last = fmt_date(p.get("last_service_date") or rel.get("last_visit"))
        parts.append(T(hi, f"Hi {cname}, {bn} here - your {svc} is due" + (f" (last visit {last})." if last else "."),
                       f"Hi {cname}, {bn} se - aapka {svc} due hai" + (f" (last visit {last})." if last else ".")))
    elif kind in ("customer_lapsed_hard", "customer_lapsed_soft"):
        days = p.get("days_since_last_visit")
        parts.append(T(hi, f"Hi {cname}, {bn} here - " + (f"it's been {days} days since your last visit." if days else "we've missed you."),
                       f"Hi {cname}, {bn} se - " + (f"aapki last visit ko {days} din ho gaye." if days else "aapko miss kar rahe hain.")))
        if p.get("previous_focus"):
            parts.append(T(hi, f"Your {human(p['previous_focus'])} progress is easy to pick back up.",
                           f"Aapka {human(p['previous_focus'])} progress phir se shuru karna aasaan hai."))
    elif kind == "chronic_refill_due":
        mols = p.get("molecule_list") or []
        runout = fmt_date(p.get("stock_runs_out_iso"))
        parts.append(T(hi, f"Hi {cname}, {bn} here - your refill" + (f" ({', '.join(mols)})" if mols else "") + (f" runs out on {runout}." if runout else " is due."),
                       f"Hi {cname}, {bn} se - aapki dawai" + (f" ({', '.join(mols)})" if mols else "") + (f" {runout} ko khatam hogi." if runout else " refill due hai.")))
        if p.get("delivery_address_saved"):
            parts.append(T(hi, "We have your delivery address saved.", "Aapka delivery address saved hai."))
        cta = T(hi, "Reply YES to get it delivered.", "Delivery ke liye YES reply karein.")
        return parts, cta, "binary_yes_stop", [cname, ", ".join(mols)], f"{kind}: refill reminder with molecule list and run-out date"
    elif kind == "trial_followup":
        td = fmt_date(p.get("trial_date"))
        parts.append(T(hi, f"Hi {cname}, {bn} here - thanks for the trial" + (f" on {td}." if td else "."),
                       f"Hi {cname}, {bn} se - trial ke liye shukriya" + (f" ({td})." if td else ".")))
    elif kind == "wedding_package_followup":
        wd = fmt_date(p.get("wedding_date"))
        dtw = p.get("days_to_wedding")
        parts.append(T(hi, f"Hi {cname}, {bn} here" + (f" - {dtw} days to your wedding on {wd}." if wd and dtw else "."),
                       f"Hi {cname}, {bn} se" + (f" - aapki shaadi ({wd}) mein {dtw} din baaki." if wd and dtw else ".")))
        if p.get("next_step_window_open"):
            parts.append(T(hi, f"The {human(p['next_step_window_open'])} window is open now.",
                           f"{human(p['next_step_window_open'])} ka window ab khula hai."))
    elif kind == "appointment_tomorrow":
        parts.append(T(hi, f"Hi {cname}, {bn} here - reminder of your appointment tomorrow.",
                       f"Hi {cname}, {bn} se - kal aapka appointment hai."))
        cta = T(hi, "Reply YES to confirm.", "Confirm karne ke liye YES reply karein.")
        return parts, cta, "binary_yes_stop", [cname], f"{kind}: appointment reminder"
    else:
        parts.append(T(hi, f"Hi {cname}, {bn} here with a quick update.", f"Hi {cname}, {bn} se ek quick update."))
    if offer and kind != "wedding_package_followup":
        parts.append(T(hi, f"Current offer: {offer}.", f"Abhi ka offer: {offer}."))
    if slot_labels:
        parts.append(T(hi, f"Open slots: {' or '.join(slot_labels[:2])}.", f"Slots: {' ya '.join(slot_labels[:2])}."))
        cta = T(hi, f"Reply YES to book {slot_labels[0]}.", f"{slot_labels[0]} book karne ke liye YES reply karein.")
    else:
        cta = T(hi, "Reply YES and we'll book you in.", "Booking ke liye YES reply karein.")
    return parts, cta, "binary_yes_stop", [cname, bn], f"{kind}: customer-facing on merchant's behalf with real visit history/slots"


def c_generic(kind, trg, m, cat, cust, hi, sal):
    p = trg.get("payload") or {}
    parts = [T(hi, f"{sal}, quick update on {biz_name(m)} ({human(kind)}).", f"{sal}, {biz_name(m)} ke liye update ({human(kind)}).")]
    pl = perf_line(m, cat, hi)
    if pl:
        parts.append(pl)
    offer = pick_offer(m, cat)
    if offer:
        parts.append(T(hi, f"Your best lever right now is '{offer}'.", f"Abhi sabse accha lever '{offer}' hai."))
    cta = T(hi, "Want me to draft a Google post around it? Reply YES or STOP.", "Iska Google post draft kar doon? Reply YES ya STOP.")
    return parts, cta, "binary_yes_stop", [biz_name(m)], f"{kind}: generic fallback using perf + offer only (no invented data)"


ROUTES = {
    "research_digest": c_digest, "regulation_change": c_digest, "cde_opportunity": c_digest, "supply_alert": c_digest,
    "perf_dip": c_perf, "perf_spike": c_perf, "seasonal_perf_dip": c_perf,
    "renewal_due": c_account, "winback_eligible": c_account, "gbp_unverified": c_account, "dormant_with_vera": c_account,
    "festival_upcoming": c_event, "ipl_match_today": c_event,
    "review_theme_emerged": c_reputation, "milestone_reached": c_reputation, "competitor_opened": c_reputation,
    "active_planning_intent": c_planning, "curious_ask_due": c_planning,
    "category_seasonal": c_seasonal,
    "recall_due": c_customer, "customer_lapsed_hard": c_customer, "customer_lapsed_soft": c_customer,
    "chronic_refill_due": c_customer, "trial_followup": c_customer, "wedding_package_followup": c_customer,
    "appointment_tomorrow": c_customer,
}


def compose(category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None) -> Optional[dict]:
    kind = trigger.get("kind") or "generic"
    customer_scope = trigger.get("scope") == "customer" or bool(trigger.get("customer_id"))
    if customer_scope and not customer:
        return None
    hi = is_hindi(merchant, customer if customer_scope else None)
    sal = merchant_salutation(merchant, category)
    fn = ROUTES.get(kind)
    if customer_scope and fn is not c_customer:
        fn = c_customer
    res = None
    try:
        res = fn(kind, trigger, merchant, category, customer, hi, sal) if fn else None
    except Exception:
        res = None
    if not res:
        res = c_generic(kind, trigger, merchant, category, customer, hi, sal)
    parts, cta_sentence, cta_type, extra, rationale = res
    core = scrub_taboo(join(parts), category)
    cta_sentence = scrub_taboo(cta_sentence, category)
    body = join([core, cta_sentence])
    send_as = "merchant_on_behalf" if customer_scope else "vera"
    lead = (customer.get("identity") or {}).get("name") if customer_scope and customer else sal
    return {
        "body": body,
        "cta": cta_type,
        "send_as": send_as,
        "template_name": f"{'merchant' if customer_scope else 'vera'}_{kind}_v1",
        "template_params": [str(x) for x in [lead] + list(extra) if x is not None],
        "suppression_key": trigger.get("suppression_key") or f"{kind}:{trigger.get('merchant_id')}",
        "rationale": rationale,
        "hindi": hi,
        "core": core,
        "cta_sentence": cta_sentence,
        "must_keep": [str(lead)] + re.findall(r"'([^']{3,})'", core),
    }


# ---------------------------------------------------------------- reply classifier
AUTO_PHRASES = ["thank you for contacting", "thanks for contacting", "automated", "auto-reply", "auto reply",
                "will get back", "get back to you", "our team will", "team tak pahuncha", "out of office",
                "currently unavailable", "business hours", "this is an automated"]
OPTOUT = [r"\bstop\b", r"not interested", r"nahi chahiye", r"\bunsubscribe\b", r"don'?t (message|contact)",
          r"band karo", r"\bno thanks\b", r"mat bhejo"]
INTENT = [r"\byes\b", r"\bhaan\b", r"\bhan\b", r"\bhaa\b", r"let'?s do it", r"go ahead", r"ok(ay)? do it", r"judna hai",
          r"\bdo it\b", r"\bsure\b", r"\bproceed\b", r"kar do", r"karo\b", r"send (it|me)", r"\bconfirm", r"\bbook\b",
          r"please do", r"\bdone\b", r"\bchalega\b", r"\bok let'?s\b"]
ABUSE = [r"\bidiot", r"\bstupid", r"\bbakwas", r"shut up", r"\buseless", r"\bfraud", r"\bscam", r"\bpagal",
         r"\bnonsense", r"\bdamn", r"\bbloody", r"\bf\*+", r"\bfuck", r"\bchutiya", r"\bspam"]
OFFTOPIC = [r"\bgst\b", r"\bloan\b", r"\btax", r"\bitr\b", r"\binsurance\b", r"\bcredit card\b", r"\baccountant\b"]
LATER = [r"\blater\b", r"\bbusy\b", r"baad mein", r"\bkal\b", r"tomorrow", r"not now", r"abhi nahi", r"\bafter\b"]
HINDI_MARKERS = [r"\bhaan\b", r"\bnahi\b", r"\bkya\b", r"\bhai\b", r"\bkaro\b", r"\bmein\b", r"\baap", r"\bbhai\b", r"\bji\b", r"\bchahiye\b"]


def any_re(pats, text):
    return any(re.search(p, text) for p in pats)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()


def reply_lang(text: str, conv: dict) -> bool:
    if re.search(r"[ऀ-ॿ]", text) or any_re(HINDI_MARKERS, text.lower()):
        return True
    return conv.get("hindi", False)


QUESTION_RE = r"\?|\b(what|how|why|when|which|where|kitna|kitne|kya|kaise|kab|kaun|kyun|price|cost|charge|fees?)\b"

# (pattern, English label, Hinglish label) - first match wins
TIME_PHRASES = [
    (r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", None, None),
    (r"(\d{1,2})\s*baje", None, None),
    (r"(\d+)\s*(min|mins|minutes|minute)\b", None, None),
    (r"(\d+)\s*(hour|hours|hrs|ghante|ghanta)\b", None, None),
    (r"\b(tonight|raat)\b", "tonight at 8 PM", "aaj raat 8 baje"),
    (r"\b(evening|shaam|sham)\b", "this evening at 6 PM", "aaj shaam 6 baje"),
    (r"\b(next week|agle hafte|agle week)\b", "Monday at 10 AM", "agle Monday subah 10 baje"),
    (r"\b(weekend|saturday|sunday|shanivar|ravivar)\b", "Saturday at 10 AM", "Saturday subah 10 baje"),
    (r"\b(tomorrow|kal)\b", "tomorrow at 10 AM", "kal subah 10 baje"),
    (r"\b(morning|subah)\b", "tomorrow at 10 AM", "kal subah 10 baje"),
]


def time_phrase(text: str, hi: bool) -> str:
    t = text.lower()
    for pat, en, hin in TIME_PHRASES:
        mt = re.search(pat, t)
        if not mt:
            continue
        if en:
            return T(hi, en, hin)
        g = mt.groups()
        if "am" in pat:
            hh = g[0] + (":" + g[1] if g[1] else "")
            return T(hi, f"at {hh} {g[2].upper()}", f"{hh} {g[2].upper()}")
        if "baje" in pat:
            return T(hi, f"at {g[0]} o'clock", f"{g[0]} baje")
        if "min" in pat:
            return T(hi, f"in {g[0]} minutes", f"{g[0]} minute mein")
        return T(hi, f"in {g[0]} hours", f"{g[0]} ghante mein")
    return T(hi, "in 2 hours", "2 ghante baad")


def classify(text: str, conv: dict) -> str:
    t = text.lower()
    n = norm(text)
    if n and n in conv.get("seen", []) and not any_re(ABUSE + OFFTOPIC + INTENT + OPTOUT, t):
        return "auto_reply"
    if any(p in t for p in AUTO_PHRASES):
        return "auto_reply"
    if any_re(OPTOUT, t):
        return "opt_out"
    if any_re(INTENT, t):
        return "intent_later" if any_re(LATER, t) else "intent"
    if any_re(ABUSE, t):
        return "abuse"
    if any_re(OFFTOPIC, t):
        return "off_topic"
    if any_re(LATER, t):
        return "later"
    if re.search(QUESTION_RE, t) or len(t.split()) > 4:
        return "question"
    return "other"  # short, non-engaging reply ("ok", "hmm")


ABUSE_VARIANTS = [
    ("Sorry for the bother. I'm only here to help {biz} get more customers - reply YES if you want the draft.",
     "Pareshani ke liye maafi. Main sirf {biz} ke customers badhane mein madad ke liye hoon - draft chahiye to YES reply karein."),
    ("Understood, no pressure. The draft for {biz} is ready whenever you are - just reply YES.",
     "Samajh sakti hoon, koi pressure nahi. {biz} ka draft ready hai - jab theek lage YES reply karein."),
    ("Noted. I'll keep this short: one reply of YES and I'll handle everything for {biz}.",
     "Theek hai, chhota rakhti hoon: bas YES reply karein, {biz} ka sab kaam main kar dungi."),
]
OFFTOPIC_VARIANTS = [
    ("I can't help with that one - a CA is the right person for it. What I can do today is get your{back} offer in front of nearby customers; reply YES to go ahead.",
     "Us mein main madad nahi kar sakti - uske liye CA sahi rahenge. Main aaj aapka{back} offer nearby customers tak pahuncha sakti hoon; YES reply karein."),
    ("That's outside what I handle, sorry - your CA will sort it faster. Meanwhile, your{back} offer is ready to go live; reply YES.",
     "Yeh mere kaam ke bahar hai, maafi - aapke CA jaldi help karenge. Tab tak aapka{back} offer live karne ke liye ready hai; YES reply karein."),
    ("I'll have to pass on that one. My focus is getting {biz} more customers - reply YES and I'll publish the{back} offer today.",
     "Is par main madad nahi kar paungi. Mera kaam {biz} ke customers badhana hai - YES reply karein, aaj hi{back} offer publish kar dungi."),
]


def build_facts(conv: dict, m: dict, cat: dict) -> str:
    ident = m.get("identity") or {}
    lines = [f"Business: {ident.get('name')} ({cat.get('slug')}), {ident.get('locality')}, {ident.get('city')}"]
    perf = m.get("performance") or {}
    if perf:
        lines.append(f"Last {perf.get('window_days', 30)} days: views {perf.get('views')}, calls {perf.get('calls')}, directions {perf.get('directions')}, CTR {perf.get('ctr')}")
    peer = cat.get("peer_stats") or {}
    if peer:
        lines.append(f"Peer averages: rating {peer.get('avg_rating')}, reviews {peer.get('avg_review_count')}, CTR {peer.get('avg_ctr')}")
    sub = m.get("subscription") or {}
    if sub:
        lines.append(f"Plan: {sub.get('plan')} ({sub.get('status')}), days remaining {sub.get('days_remaining')}")
    offers = [o.get("title") for o in m.get("offers") or [] if o.get("status") == "active"]
    if offers:
        lines.append("Active offers: " + "; ".join(offers))
    trg = get_ctx("trigger", conv.get("trigger_id")) or {}
    if trg:
        lines.append(f"Current topic: {trg.get('kind')} {trg.get('payload')}")
    if conv.get("sent"):
        lines.append("Vera's first message: " + conv["sent"][0])
    return "\n".join(lines)


def next_step(conv: dict, m: Optional[dict], hi: bool) -> str:
    kind = conv.get("kind") or ""
    cust = conv.get("customer_id")
    slot = conv.get("slot")
    if cust:
        if slot:
            return T(hi, f"Booked - {slot} is confirmed; you'll get a reminder 2 hours before.",
                     f"Ho gaya - {slot} confirm hai; 2 ghante pehle reminder aayega.")
        return T(hi, "Done - your request is confirmed; the team will message your slot shortly.",
                 "Ho gaya - request confirm hai; team jaldi slot bhejegi.")
    steps = {
        "renewal_due": ("Done - sending the renewal link in this chat now; your listing stays live without a gap.",
                        "Ho gaya - renewal link isi chat mein bhej rahi hoon; listing bina gap ke live rahegi."),
        "winback_eligible": ("Done - reactivating with your previous settings; your listing will be live within 24 hours.",
                             "Ho gaya - purani settings ke saath reactivate kar rahi hoon; 24 ghante mein listing live."),
        "gbp_unverified": ("Done - starting verification now; I'll share the Google code step here within 10 minutes.",
                           "Ho gaya - verification shuru; 10 minute mein Google code wala step yahin bhejti hoon."),
        "review_theme_emerged": ("Done - drafting public replies now; you'll get them here to approve in 15 minutes.",
                                 "Ho gaya - replies draft kar rahi hoon; 15 minute mein approval ke liye yahin bhejungi."),
        "milestone_reached": ("Done - sending review requests to your recent customers today; I'll report the count tomorrow.",
                              "Ho gaya - aaj recent customers ko review request ja rahi hai; kal count bataungi."),
    }
    en, hin = steps.get(kind, ("Done - drafting it now; you'll have it here to approve within 15 minutes, nothing goes live without your OK.",
                               "Ho gaya - abhi draft kar rahi hoon; 15 minute mein yahin approval ke liye bhejungi, aapke OK ke bina kuch live nahi hoga."))
    return T(hi, en, hin)


def handle_reply(body: dict) -> dict:
    cid = str(body.get("conversation_id") or "")
    msg = str(body.get("message") or "")
    conv = conversations.get(cid)
    if conv is None:
        mid = body.get("merchant_id")
        m = get_ctx("merchant", mid) or {}
        conv = {"merchant_id": mid, "customer_id": body.get("customer_id"), "kind": None, "sent": [],
                "seen": [], "unproductive": 0, "auto_tries": 0, "hindi": is_hindi(m) if m else False,
                "done": False, "offer": None, "slot": None}
        conversations[cid] = conv
    m = get_ctx("merchant", conv.get("merchant_id")) or {}
    cat = get_ctx("category", m.get("category_slug")) or {}
    hi = reply_lang(msg, conv)
    label = classify(msg, conv)
    conv["seen"].append(norm(msg))
    sal = merchant_salutation(m, cat) if m else ""
    offer = conv.get("offer") or (pick_offer(m, cat) if m else None)

    def send(text, cta, why):
        text = scrub_taboo(text, cat) if cat else text
        if text in conv["sent"]:
            text = text + T(hi, " (Following up once more.)", " (Ek baar aur yaad dila rahi hoon.)")
        conv["sent"].append(text)
        return {"action": "send", "body": text, "cta": cta, "rationale": why}

    def end(why):
        conv["done"] = True
        return {"action": "end", "rationale": why}

    conv["last_label"] = label
    biz = biz_name(m)

    if label == "auto_reply":
        conv["auto_tries"] += 1
        conv["unproductive"] += 1
        if conv["auto_tries"] == 1:
            return send(T(hi, "Looks like an auto-reply. If the owner sees this: it's a 2-minute decision - reply YES and I'll handle the rest.",
                          "Lagta hai yeh auto-reply hai. Owner dekhein to: 2 minute ka kaam hai - YES reply karein, baaki main sambhal lungi."),
                        "binary_yes_stop", "Auto-reply detected; one short attempt to reach the owner")
        return end("Repeated auto-reply; exiting gracefully instead of wasting turns")
    if label == "opt_out":
        conv["done"] = True
        return {"action": "end", "rationale": "Merchant opted out; ending politely with no further messages",
                "body": T(hi, "Understood, I won't message about this again. All the best!", "Samajh gayi, is baare mein dobara message nahi karungi. All the best!")}
    if label in ("intent", "intent_later"):
        conv["unproductive"] = 0
        if conv.get("done_intent"):
            return end("Action already confirmed; closing conversation")
        conv["done_intent"] = True
        if label == "intent_later":
            when = time_phrase(msg, hi)
            conv["scheduled_for"] = when
            txt = T(hi, f"Done - locked in for {when}. I'll have everything ready and send it here then; nothing goes live without your OK.",
                    f"Ho gaya - {when} ke liye pakka kar diya. Tab tak sab ready rakh kar yahin bhej dungi; aapke OK ke bina kuch live nahi hoga.")
            return send(txt, "none", f"Intent with a time phrase; confirmed the action and scheduled it for {when} instead of just waiting")
        return send(next_step(conv, m, hi), "none", "Explicit intent detected; switched to action mode with concrete next step, no further qualifying")
    if label == "later":
        return {"action": "wait", "wait_seconds": 1800, "rationale": "Merchant is busy / asked for later; backing off 30 minutes"}
    if label == "abuse":
        # Hostile replies are not counted as unproductive: stay calm and on-mission.
        i = conv.get("abuse_n", 0)
        conv["abuse_n"] = i + 1
        en, hin = ABUSE_VARIANTS[i % len(ABUSE_VARIANTS)]
        return send(T(hi, en, hin).format(biz=biz), "binary_yes_stop", "Hostile reply; calm one-liner and redirect to the single CTA")
    if label == "off_topic":
        i = conv.get("offtopic_n", 0)
        conv["offtopic_n"] = i + 1
        back = f" '{offer}'" if offer else ""
        en, hin = OFFTOPIC_VARIANTS[i % len(OFFTOPIC_VARIANTS)]
        return send(T(hi, en, hin).format(biz=biz, back=back), "binary_yes_stop", "Off-topic request politely declined; redirected to the original offer")
    if label == "question":
        conv["unproductive"] = 0
        cta = T(hi, "Reply YES and I'll set it up.", "YES reply karein, main set up kar dungi.")
        if conv.get("done_intent"):
            cta = ""
        ans = ""
        if llm.enabled() and m:
            try:
                ans = llm.answer(msg, build_facts(conv, m, cat), hi, cat)
            except Exception:
                ans = ""
        if ans:
            return send(join([ans, cta]), "binary_yes_stop" if cta else "none", "Genuine merchant question answered from pushed context only (LLM, validated)")
        qn = conv.get("question_n", 0)
        conv["question_n"] = qn + 1
        if qn % 2 == 1:
            txt = join([T(hi, f"I'd anchor it on '{offer}' - one clear service and price, drafted for your approval in 15 minutes." if offer else "I'll keep it to one clear service and price, drafted for your approval in 15 minutes.",
                          f"Main ise '{offer}' pe rakhungi - ek clear service aur price, 15 minute mein aapke approval ke liye draft." if offer else "Ek clear service aur price rakhungi, 15 minute mein aapke approval ke liye draft."),
                        cta])
            return send(txt, "binary_yes_stop" if cta else "none", "Follow-up question answered with the concrete offer anchor; single CTA")
        pl = perf_line(m, cat, hi) if m else None
        txt = join([T(hi, f"{sal}, good question." if sal else "Good question.", f"{sal}, accha sawaal." if sal else "Accha sawaal."),
                    pl, T(hi, f"The quickest win is promoting '{offer}'." if offer else "", f"Sabse jaldi fayda '{offer}' promote karne se hoga." if offer else ""),
                    cta])
        return send(txt, "binary_yes_stop" if cta else "none", "Answered briefly from merchant context and restated the single CTA")
    # short non-engaging reply
    if conv.get("done_intent"):
        return end("Action already confirmed earlier; closing after acknowledgement")
    conv["unproductive"] += 1
    if conv["unproductive"] >= 3:
        return end("3 replies with no engagement; stopping to avoid spam")
    nudges = [T(hi, f"Quick one: shall I go ahead for {biz}? Reply YES.", f"Bas itna bataiye: {biz} ke liye aage badhoon? YES reply karein."),
              T(hi, "No rush - the draft stays ready. Reply YES whenever you want it live.", "Koi jaldi nahi - draft ready rahega. Jab live karna ho, YES reply karein.")]
    return send(nudges[(conv["unproductive"] - 1) % 2], "binary_yes_stop", "Low-engagement reply; one short nudge with the single CTA")


# ---------------------------------------------------------------- endpoints
@app.exception_handler(Exception)
async def all_errors(request: Request, exc: Exception):
    return JSONResponse(status_code=200, content={"error": "internal", "detail": str(exc)[:200]})


@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(DEMO_HTML)


_SEED_CACHE: dict = {}


@app.get("/demo/seed")
async def demo_seed():
    """Read-only helper for the demo page: the seed dataset as /v1/context bodies. Does not touch bot state."""
    try:
        if not _SEED_CACHE:
            base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
            ctxs, names = [], {}
            cat_dir = os.path.join(base, "categories")
            for fn in sorted(os.listdir(cat_dir)):
                if fn.endswith(".json"):
                    with open(os.path.join(cat_dir, fn), encoding="utf-8") as f:
                        p = json.load(f)
                    ctxs.append({"scope": "category", "context_id": p["slug"], "payload": p})
            trigger_ids = []
            for scope, fname, key, idk in [("merchant", "merchants_seed", "merchants", "merchant_id"),
                                           ("customer", "customers_seed", "customers", "customer_id"),
                                           ("trigger", "triggers_seed", "triggers", "id")]:
                with open(os.path.join(base, f"{fname}.json"), encoding="utf-8") as f:
                    items = json.load(f)[key]
                for p in items:
                    ctxs.append({"scope": scope, "context_id": p[idk], "payload": p})
                    if scope == "merchant":
                        names[p[idk]] = (p.get("identity") or {}).get("name") or p[idk]
                    if scope == "trigger":
                        trigger_ids.append(p[idk])
            _SEED_CACHE.update({"contexts": ctxs, "trigger_ids": trigger_ids, "merchant_names": names})
        return _SEED_CACHE
    except Exception as e:
        return JSONResponse(status_code=404, content={"error": "seed dataset unavailable", "detail": str(e)[:200]})


@app.get("/v1/healthz")
async def healthz():
    try:
        counts = {s: 0 for s in SCOPES}
        for (scope, _) in list(contexts.keys()):
            counts[scope] = counts.get(scope, 0) + 1
        return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": counts}
    except Exception:
        return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": {}}


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": "Upendra Kumar",
        "team_members": ["Upendra Kumar"],
        "model": f"deterministic-templates + {llm.model_name()} polish" if llm.enabled() else "deterministic-templates",
        "approach": "template-first composer with trigger-kind routing and rule-based reply classifier",
        "contact_email": "upendrakumar_23it165@dtu.ac.in",
        "version": "1.0.0",
        "submitted_at": "2026-12-10T00:00:00Z",
    }


@app.post("/v1/context")
async def push_context(request: Request):
    try:
        body = await request.json()
        if not isinstance(body, dict):
            return ok({"accepted": False, "reason": "invalid_body", "details": "body must be an object"}, 400)
        scope = body.get("scope")
        cid = body.get("context_id")
        if scope not in SCOPES:
            return ok({"accepted": False, "reason": "invalid_scope", "details": f"scope must be one of {list(SCOPES)}"}, 400)
        if not cid or not isinstance(body.get("payload"), dict):
            return ok({"accepted": False, "reason": "invalid_body", "details": "context_id and payload required"}, 400)
        try:
            version = int(body.get("version", 1))
        except (TypeError, ValueError):
            return ok({"accepted": False, "reason": "invalid_version", "details": "version must be int"}, 400)
        key = (scope, str(cid))
        cur = contexts.get(key)
        ack = {"accepted": True, "ack_id": f"ack_{uuid.uuid4().hex[:12]}", "stored_at": now_iso()}
        if cur:
            if cur["version"] == version:
                return ok(ack)
            if cur["version"] > version:
                return ok({"accepted": False, "reason": "stale_version", "current_version": cur["version"]}, 409)
        contexts[key] = {"version": version, "payload": body["payload"]}
        return ok(ack)
    except Exception as e:
        return ok({"accepted": False, "reason": "invalid_body", "details": str(e)[:200]}, 400)


@app.post("/v1/tick")
async def tick(request: Request):
    t_start = time.time()
    try:
        try:
            body = await request.json()
        except Exception:
            body = {}
        now = parse_dt((body or {}).get("now")) or datetime.now(timezone.utc)
        trg_ids = (body or {}).get("available_triggers") or []
        candidates = []
        for tid in trg_ids:
            trg = get_ctx("trigger", tid)
            if not trg:
                continue
            exp = parse_dt(trg.get("expires_at"))
            if exp and exp < now:
                continue
            sk = trg.get("suppression_key") or f"trg:{tid}"
            if sk in used_suppression:
                continue
            m = get_ctx("merchant", trg.get("merchant_id"))
            if not m:
                continue
            candidates.append((tid, trg, m))
        candidates.sort(key=lambda x: -(x[1].get("urgency") or 0))
        actions, seen_targets, polish_jobs = [], set(), []
        for tid, trg, m in candidates:
            if len(actions) >= 10:
                break
            target = (trg.get("merchant_id"), trg.get("customer_id"))
            if target in seen_targets:
                continue
            try:
                cat = get_ctx("category", m.get("category_slug")) or {}
                cust = get_ctx("customer", trg.get("customer_id"))
                msg = compose(cat, m, {**trg, "id": trg.get("id", tid)}, cust)
            except Exception:
                msg = None
            if not msg or not msg.get("body"):
                continue
            seen_targets.add(target)
            used_suppression.add(msg["suppression_key"])
            conv_id = f"conv_{uuid.uuid4().hex[:16]}"
            p = trg.get("payload") or {}
            slots = p.get("available_slots") or p.get("next_session_options") or []
            conversations[conv_id] = {
                "merchant_id": trg.get("merchant_id"), "customer_id": trg.get("customer_id"), "kind": trg.get("kind"),
                "trigger_id": tid, "sent": [msg["body"]], "seen": [], "unproductive": 0, "auto_tries": 0,
                "hindi": msg["hindi"], "offer": pick_offer(m, cat),
                "slot": slots[0].get("label") if slots and isinstance(slots[0], dict) else None,
            }
            actions.append({
                "conversation_id": conv_id,
                "merchant_id": trg.get("merchant_id"),
                "customer_id": trg.get("customer_id"),
                "send_as": msg["send_as"],
                "trigger_id": tid,
                "template_name": msg["template_name"],
                "template_params": msg["template_params"],
                "body": msg["body"],
                "cta": msg["cta"],
                "suppression_key": msg["suppression_key"],
                "rationale": msg["rationale"],
            })
            polish_jobs.append((msg, cat))
        if llm.enabled() and actions:
            # Polish in parallel; whatever isn't back before the budget keeps its template.
            remaining = TICK_BUDGET_S - (time.time() - t_start)
            try:
                cores = await asyncio.wait_for(
                    asyncio.to_thread(llm.polish_many, [(mg["core"], c, mg["must_keep"]) for mg, c in polish_jobs], remaining - 0.5),
                    timeout=max(0.5, remaining))
            except Exception:
                cores = [mg["core"] for mg, _ in polish_jobs]
            for a, (mg, c), core in zip(actions, polish_jobs, cores):
                if core and core != mg["core"]:
                    a["body"] = join([core, mg["cta_sentence"]])
                    a["rationale"] += " (wording polished by LLM; facts validated against template)"
                    conversations[a["conversation_id"]]["sent"] = [a["body"]]
        return {"actions": actions}
    except Exception:
        return {"actions": []}


@app.post("/v1/reply")
async def reply(request: Request):
    try:
        body = await request.json()
        if not isinstance(body, dict):
            body = {}
        try:
            return await asyncio.wait_for(asyncio.to_thread(handle_reply, body), timeout=REPLY_BUDGET_S)
        except asyncio.TimeoutError:
            return {"action": "wait", "wait_seconds": 300, "rationale": "Reply composition exceeded time budget; backing off briefly"}
    except Exception as e:
        return {"action": "wait", "wait_seconds": 600, "rationale": f"Could not process reply safely: {str(e)[:80]}"}


@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    used_suppression.clear()
    conversations.clear()
    return {"ok": True}


# ---------------------------------------------------------------- demo page (GET /)
DEMO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vera bot - magicpin AI Challenge</title>
<style>
  :root { --bg:#f4f1ea; --panel:#fff; --ink:#1d2321; --muted:#5f6b66; --line:#e2ddd2;
          --accent:#0b7a5c; --bubble-in:#fff; --bubble-out:#d9fdd3; --chat:#efe7dc; --warn:#9a3412; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); }
  header { padding:28px 24px 8px; max-width:1100px; margin:auto; }
  h1 { margin:0 0 4px; font-size:26px; letter-spacing:-.01em; }
  .sub { color:var(--muted); margin:0; max-width:760px; }
  main { max-width:1100px; margin:auto; padding:8px 24px 48px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin:14px 0; }
  .card h2 { font-size:15px; margin:0 0 10px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); }
  .eps { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:8px; }
  .ep { border:1px solid var(--line); border-radius:8px; padding:8px 10px; font-size:13px; }
  .ep code { font-weight:600; color:var(--accent); }
  .ep span { display:block; color:var(--muted); }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  button { font:inherit; border:0; border-radius:8px; padding:9px 16px; cursor:pointer; background:var(--accent); color:#fff; font-weight:600; }
  button.secondary { background:#fff; color:var(--ink); border:1px solid var(--line); }
  button:disabled { opacity:.5; cursor:not-allowed; }
  #status { color:var(--muted); font-size:14px; }
  #status.warn { color:var(--warn); font-weight:600; }
  .layout { display:grid; grid-template-columns:minmax(0,1fr) 340px; gap:16px; align-items:start; }
  @media (max-width:860px) { .layout { grid-template-columns:1fr; } }
  .merchant { background:var(--chat); border-radius:12px; margin:0 0 14px; overflow:hidden; border:1px solid var(--line); }
  .mhead { background:#075e54; color:#fff; padding:8px 14px; font-weight:600; display:flex; justify-content:space-between; gap:8px; }
  .mhead small { font-weight:400; opacity:.85; }
  .thread { padding:12px; display:flex; flex-direction:column; gap:8px; }
  .bubble { max-width:85%; padding:8px 11px 6px; border-radius:9px; box-shadow:0 1px 1px rgba(0,0,0,.08); white-space:pre-wrap; word-wrap:break-word; }
  .bubble.bot { background:var(--bubble-in); align-self:flex-start; border-top-left-radius:2px; }
  .bubble.user { background:var(--bubble-out); align-self:flex-end; border-top-right-radius:2px; }
  .bubble.sys { align-self:center; background:#fff7d6; font-size:12px; color:var(--muted); }
  .bubble.selected { outline:2px solid var(--accent); }
  .meta { display:block; font-size:11px; color:var(--muted); margin-top:4px; }
  .tag { display:inline-block; font-size:11px; padding:1px 6px; border-radius:99px; background:#eef6f2; color:var(--accent); margin-right:4px; }
  .pick { font-size:12px; padding:3px 8px; margin-top:6px; }
  aside { position:sticky; top:12px; }
  select, textarea { width:100%; font:inherit; border:1px solid var(--line); border-radius:8px; padding:8px; background:#fff; }
  textarea { min-height:80px; resize:vertical; }
  .quick { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0; }
  .quick button { font-size:12px; padding:4px 9px; background:#fff; color:var(--ink); border:1px solid var(--line); font-weight:500; }
  .empty { color:var(--muted); font-size:14px; }
</style>
</head>
<body>
<header>
  <h1>Vera bot</h1>
  <p class="sub">magicpin AI Challenge. A template-first composer with trigger-kind routing and a rule-based reply classifier. Every fact comes from the pushed context; an optional LLM pass rewrites wording only, and a validator falls back to the template if it changes any fact.</p>
</header>
<main>
  <section class="card">
    <h2>Endpoints</h2>
    <div class="eps">
      <div class="ep"><code>POST /v1/context</code><span>Store category, merchant, customer or trigger context (versioned)</span></div>
      <div class="ep"><code>POST /v1/tick</code><span>Compose proactive messages for active triggers</span></div>
      <div class="ep"><code>POST /v1/reply</code><span>Next move for a merchant reply: send, wait or end</span></div>
      <div class="ep"><code>GET /v1/healthz</code><span>Liveness and loaded-context counts</span></div>
      <div class="ep"><code>GET /v1/metadata</code><span>Team, model and approach</span></div>
    </div>
  </section>

  <section class="card">
    <h2>Demo</h2>
    <div class="row">
      <button id="run">Run demo</button>
      <button id="end" class="secondary" disabled>End demo and clear data</button>
      <span id="status">Loads the seed dataset, runs ticks and shows the composed messages. Data is cleared when you end the demo or leave the page.</span>
    </div>
  </section>

  <div class="layout">
    <section id="chats"><p class="empty">No messages yet. Press "Run demo".</p></section>
    <aside class="card">
      <h2>Reply as the merchant</h2>
      <label for="conv" class="meta">Conversation</label>
      <select id="conv" disabled><option>Run the demo first</option></select>
      <div class="quick" id="quick">
        <button data-t="ok let's do it">ok let's do it</button>
        <button data-t="haan kal karo">haan kal karo</button>
        <button data-t="can you help me file my GST?">GST question</button>
        <button data-t="Thank you for contacting us! Our team will get back to you shortly.">auto-reply</button>
        <button data-t="busy right now">busy</button>
        <button data-t="not interested">not interested</button>
      </div>
      <textarea id="msg" placeholder="Type a merchant reply" disabled></textarea>
      <div class="row" style="margin-top:8px"><button id="send" disabled>Send reply</button></div>
    </aside>
  </div>
</main>

<script>
(function () {
  "use strict";
  var NOW = "2026-04-26T10:30:00Z";
  var convs = {};      // conversation_id -> {action, thread element, turn}
  var demoActive = false;
  var idleTimer = null;
  var $ = function (id) { return document.getElementById(id); };

  function setStatus(text, warn) { var s = $("status"); s.textContent = text; s.className = warn ? "warn" : ""; }

  async function api(method, path, body) {
    var opts = { method: method, headers: { "Content-Type": "application/json" } };
    if (body !== undefined) opts.body = JSON.stringify(body);
    var r = await fetch(path, opts);
    var data = null;
    try { data = await r.json(); } catch (e) { data = null; }
    return { status: r.status, data: data };
  }

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }

  function bubble(thread, who, text, meta) {
    var b = el("div", "bubble " + who, text);
    if (meta) b.appendChild(el("span", "meta", meta));
    thread.appendChild(b);
    thread.scrollTop = thread.scrollHeight;
    return b;
  }

  function resetIdle() {
    clearTimeout(idleTimer);
    idleTimer = setTimeout(function () { if (demoActive) endDemo("Demo cleared after 10 minutes idle."); }, 600000);
  }

  async function runDemo() {
    $("run").disabled = true;
    try {
      var h = await api("GET", "/v1/healthz");
      var counts = (h.data && h.data.contexts_loaded) || {};
      var total = Object.keys(counts).reduce(function (a, k) { return a + (counts[k] || 0); }, 0);
      if (total > 0) {
        setStatus("The bot already holds " + total + " contexts (possibly a live judge test). Demo not started, so that data is left untouched.", true);
        $("run").disabled = false;
        return;
      }
      setStatus("Loading seed dataset...");
      var seed = await api("GET", "/demo/seed");
      if (seed.status !== 200 || !seed.data) throw new Error("could not load seed dataset");
      demoActive = true;
      $("end").disabled = false;
      var ctxs = seed.data.contexts;
      for (var i = 0; i < ctxs.length; i += 10) {
        await Promise.all(ctxs.slice(i, i + 10).map(function (c) {
          return api("POST", "/v1/context", { scope: c.scope, context_id: c.context_id, version: 1, payload: c.payload, delivered_at: NOW });
        }));
        setStatus("Pushed " + Math.min(i + 10, ctxs.length) + " / " + ctxs.length + " contexts...");
      }
      var all = [];
      for (var t = 0; t < 5; t++) {
        setStatus("Tick " + (t + 1) + ": composing messages...");
        var r = await api("POST", "/v1/tick", { now: NOW, available_triggers: seed.data.trigger_ids });
        var acts = (r.data && r.data.actions) || [];
        if (!acts.length) break;
        all = all.concat(acts);
      }
      render(all, seed.data.merchant_names || {});
      setStatus(all.length + " messages composed across " + Object.keys(groupBy(all)).length + " merchants. Pick one on the right to reply.");
      resetIdle();
    } catch (e) {
      setStatus("Demo failed: " + e.message, true);
      if (demoActive) await endDemo();
      $("run").disabled = false;
    }
  }

  function groupBy(actions) {
    var g = {};
    actions.forEach(function (a) { (g[a.merchant_id] = g[a.merchant_id] || []).push(a); });
    return g;
  }

  function render(actions, names) {
    var root = $("chats");
    root.innerHTML = "";
    convs = {};
    var sel = $("conv");
    sel.innerHTML = "";
    var groups = groupBy(actions);
    Object.keys(groups).forEach(function (mid) {
      var box = el("div", "merchant");
      var head = el("div", "mhead");
      head.appendChild(el("span", null, names[mid] || mid));
      head.appendChild(el("small", null, groups[mid].length + " message" + (groups[mid].length > 1 ? "s" : "")));
      box.appendChild(head);
      var thread = el("div", "thread");
      box.appendChild(thread);
      groups[mid].forEach(function (a) {
        var b = bubble(thread, "bot", a.body);
        var meta = el("span", "meta");
        [a.send_as === "merchant_on_behalf" ? "to customer " + a.customer_id : "to merchant", a.template_name]
          .forEach(function (x) { meta.appendChild(el("span", "tag", x)); });
        meta.appendChild(el("span", null, a.rationale));
        b.appendChild(meta);
        var pick = el("button", "secondary pick", "Reply to this");
        pick.addEventListener("click", function () { selectConv(a.conversation_id); });
        b.appendChild(pick);
        convs[a.conversation_id] = { action: a, thread: thread, bubble: b, turn: 2, ended: false };
        var o = el("option", null, (names[mid] || mid) + " - " + a.trigger_id);
        o.value = a.conversation_id;
        sel.appendChild(o);
      });
      root.appendChild(box);
    });
    sel.disabled = false; $("msg").disabled = false; $("send").disabled = false;
    if (actions.length) selectConv(actions[0].conversation_id);
  }

  function selectConv(id) {
    $("conv").value = id;
    Object.keys(convs).forEach(function (k) { convs[k].bubble.classList.toggle("selected", k === id); });
    convs[id].bubble.scrollIntoView({ behavior: "smooth", block: "center" });
    $("msg").focus();
  }

  async function sendReply() {
    var id = $("conv").value, text = $("msg").value.trim();
    var c = convs[id];
    if (!c || !text) return;
    if (c.ended) { bubble(c.thread, "sys", "This conversation has ended."); return; }
    $("send").disabled = true;
    bubble(c.thread, "user", text, "merchant");
    $("msg").value = "";
    try {
      var r = await api("POST", "/v1/reply", {
        conversation_id: id, merchant_id: c.action.merchant_id, customer_id: c.action.customer_id,
        from_role: c.action.customer_id ? "customer" : "merchant", message: text, received_at: new Date().toISOString(), turn_number: c.turn++
      });
      var d = r.data || {};
      if (d.action === "send") bubble(c.thread, "bot", d.body, "send: " + (d.rationale || ""));
      else if (d.action === "wait") bubble(c.thread, "sys", "Bot waits " + d.wait_seconds + "s: " + (d.rationale || ""));
      else if (d.action === "end") {
        if (d.body) bubble(c.thread, "bot", d.body);
        bubble(c.thread, "sys", "Conversation ended: " + (d.rationale || ""));
        c.ended = true;
      } else bubble(c.thread, "sys", "Unexpected response (HTTP " + r.status + ")");
    } catch (e) {
      bubble(c.thread, "sys", "Request failed: " + e.message);
    }
    $("send").disabled = false;
    resetIdle();
  }

  async function endDemo(note) {
    clearTimeout(idleTimer);
    await api("POST", "/v1/teardown");
    demoActive = false;
    $("end").disabled = true; $("run").disabled = false;
    $("conv").disabled = true; $("msg").disabled = true; $("send").disabled = true;
    setStatus(note || "Demo data cleared (teardown). The bot is empty again.");
  }

  $("run").addEventListener("click", runDemo);
  $("end").addEventListener("click", function () { endDemo(); });
  $("send").addEventListener("click", sendReply);
  $("msg").addEventListener("keydown", function (e) { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) sendReply(); });
  Array.prototype.forEach.call(document.querySelectorAll("#quick button"), function (b) {
    b.addEventListener("click", function () { $("msg").value = b.getAttribute("data-t"); $("msg").focus(); });
  });
  window.addEventListener("pagehide", function () {
    if (demoActive && navigator.sendBeacon) navigator.sendBeacon("/v1/teardown", new Blob(["{}"], { type: "application/json" }));
  });
})();
</script>
</body>
</html>
"""
