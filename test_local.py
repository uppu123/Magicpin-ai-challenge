"""Local smoke test: load dataset, tick all triggers, exercise reply rules, time every call.

Usage: python test_local.py            (LLM layer on only if NVIDIA_API_KEY is set)
"""
import glob
import json
import statistics
import time

from fastapi.testclient import TestClient

import llm
from main import app

c = TestClient(app)
ds = "dataset"
MAX_S = 25.0
timings = []


def call(method, path, **kw):
    t0 = time.time()
    r = getattr(c, method)(path, **kw)
    dt = time.time() - t0
    timings.append((path, dt))
    assert dt < MAX_S, f"{path} took {dt:.1f}s"
    assert r.status_code < 500, r.text
    return r


# demo page + seed helper: served, and fetching the seed does not load anything into the bot
r = call("get", "/")
assert r.status_code == 200 and "text/html" in r.headers["content-type"] and "Run demo" in r.text, "demo page"
seed = call("get", "/demo/seed").json()
assert len(seed["contexts"]) == 55 and len(seed["trigger_ids"]) == 25, "seed helper"
assert sum(call("get", "/v1/healthz").json()["contexts_loaded"].values()) == 0, "seed fetch must not touch state"
print("demo page OK:", len(r.text), "bytes; seed helper OK")

for f in glob.glob(f"{ds}/categories/*.json"):
    p = json.load(open(f, encoding="utf-8"))
    assert call("post", "/v1/context", json={"scope": "category", "context_id": p["slug"], "version": 1, "payload": p, "delivered_at": "x"}).status_code == 200
for scope, fname, key, idk in [("merchant", "merchants_seed", "merchants", "merchant_id"),
                               ("customer", "customers_seed", "customers", "customer_id"),
                               ("trigger", "triggers_seed", "triggers", "id")]:
    for p in json.load(open(f"{ds}/{fname}.json", encoding="utf-8"))[key]:
        assert call("post", "/v1/context", json={"scope": scope, "context_id": p[idk], "version": 1, "payload": p, "delivered_at": "x"}).status_code == 200

assert call("post", "/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": {"slug": "dentists"}}).status_code == 200
assert call("post", "/v1/context", json={"scope": "category", "context_id": "dentists", "version": 0, "payload": {}}).status_code == 409
assert call("post", "/v1/context", json={"scope": "x", "context_id": "a", "version": 1, "payload": {}}).status_code == 400
print("healthz:", call("get", "/v1/healthz").json())
print("metadata model:", call("get", "/v1/metadata").json()["model"])
print("LLM enabled:", llm.enabled(), "| model:", llm.model_name() if llm.enabled() else "-")

trg_ids = [t["id"] for t in json.load(open(f"{ds}/triggers_seed.json", encoding="utf-8"))["triggers"]]
all_actions = []
for now in ["2026-04-26T10:30:00Z", "2026-04-26T10:35:00Z", "2026-04-26T10:40:00Z", "2026-04-26T10:45:00Z"]:
    t0 = time.time()
    acts = call("post", "/v1/tick", json={"now": now, "available_triggers": trg_ids}).json()["actions"]
    print(f"tick {now}: {len(acts)} actions in {time.time() - t0:.2f}s")
    all_actions += acts
assert len(all_actions) == 25, len(all_actions)
for a in all_actions:
    assert a["body"] and a["body"].count("Reply YES") + a["body"].count("YES reply") <= 1, a["body"]
print(f"Total actions: {len(all_actions)}")
for a in all_actions[:5]:
    print(f"\n[{a['trigger_id']}] {a['send_as']} / {a['cta']}\n  {a['body']}")


def convo(idx, msgs, label):
    a = all_actions[idx]
    print(f"\n--- {label} ({a['trigger_id']})")
    out = []
    for i, msg in enumerate(msgs):
        r = call("post", "/v1/reply", json={"conversation_id": a["conversation_id"], "merchant_id": a["merchant_id"],
                                            "customer_id": a["customer_id"], "from_role": "merchant", "message": msg,
                                            "received_at": "x", "turn_number": i + 2}).json()
        out.append(r)
        print(f"  M: {msg}\n  B: {r['action']} | {r.get('body', r.get('wait_seconds', ''))}")
        if r["action"] == "end":
            break
    return out


r = convo(0, ["Thank you for contacting us! Our team will get back to you shortly."] * 4, "auto-reply hell")
assert [x["action"] for x in r] == ["send", "end"]
r = convo(1, ["you people are useless", "can you help me file my GST?", "stupid bot", "what about my income tax?", "this is nonsense"], "hostile / off-topic x5")
assert [x["action"] for x in r] == ["send"] * 5, r
assert len({x["body"] for x in r}) == 5, "repeated body"
r = convo(2, ["what would the post say?", "how much does it cost?", "ok let's do it"], "intent transition")
assert r[-1]["action"] == "send" and "?" not in r[-1]["body"]
r = convo(3, ["haan kal karo"], "intent + time (hi)")
assert r[0]["action"] == "send" and "kal" in r[0]["body"]
r = convo(4, ["yes but later, after 6 pm"], "intent + time (en)")
assert r[0]["action"] == "send" and "6" in r[0]["body"]
r = convo(5, ["busy right now"], "later")
assert r[0]["action"] == "wait"
r = convo(6, ["ok", "hmm", "k"], "no engagement x3")
assert r[-1]["action"] == "end"
r = convo(7, ["not interested"], "opt-out")
assert r[0]["action"] == "end"
print("garbage ->", call("post", "/v1/reply", content=b"not json").json())
print("garbage tick ->", call("post", "/v1/tick", content=b"{{").json())

print("\nSlowest calls:", sorted(timings, key=lambda x: -x[1])[:3])
if llm.enabled():
    lat = sorted(llm.stats["latencies"])
    if lat:
        p95 = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))]
        print(f"LLM latency over {len(lat)} calls: p50={statistics.median(lat):.2f}s p95={p95:.2f}s")
    print("LLM stats:", {k: v for k, v in llm.stats.items() if k != "latencies"})
    for before, after in llm.pairs[:5]:
        print(f"\nBEFORE: {before}\nAFTER:  {after}")
print("\nALL CHECKS PASSED")
