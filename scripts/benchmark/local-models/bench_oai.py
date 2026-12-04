#!/usr/bin/env python3
"""Same scenarios and grading as bench.py, against an OpenAI-compatible llama-server.

Only the transport changes: messages are converted to the OpenAI shape and the reply is
converted back to the Ollama shape that bench.py's graders read.

Usage: OAI_HOST=127.0.0.1:8090 bench_oai.py LABEL [--reps 3] [--ctx 32768]
"""
import argparse, json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

HOST = os.environ.get("OAI_HOST", "127.0.0.1:8090")
# Remote OpenAI-compatible endpoint (e.g. a marketplace API): full base URL, optional
# bearer key and model name. When OAI_BASE is set it wins over OAI_HOST.
BASE = os.environ.get("OAI_BASE", "").rstrip("/")
API_KEY = os.environ.get("OAI_API_KEY", "")
MODEL = os.environ.get("OAI_MODEL", "bonsai")


def to_oai(msgs):
    out, n, last_ids = [], 0, []
    for m in msgs:
        if m["role"] == "assistant" and m.get("tool_calls"):
            last_ids = []
            tcs = []
            for c in m["tool_calls"]:
                n += 1
                last_ids.append(f"call_{n}")
                tcs.append({"id": f"call_{n}", "type": "function",
                            "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"])}})
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": last_ids.pop(0) if last_ids else f"call_{n}", "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def chat(msgs, ctx, seed):
    chat._t0 = time.time()
    body = {"model": MODEL, "messages": [{"role": "system", "content": bench.W["system"]}] + to_oai(msgs),
            "tools": bench.TOOLS, "stream": False, "max_tokens": 4096, "temperature": 0.6, "top_p": 0.95, "seed": seed}
    if BASE:
        url = BASE + "/chat/completions"
    else:
        url = f"http://{HOST}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = "Bearer " + API_KEY
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=1800) as resp:
        r = json.load(resp)
    msg = r["choices"][0]["message"]
    tcs = []
    for c in msg.get("tool_calls") or []:
        args = c["function"].get("arguments") or "{}"
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except json.JSONDecodeError:
            args = {"__unparseable__": args}
        tcs.append({"function": {"name": c["function"]["name"], "arguments": args}})
    t = r.get("timings", {})
    if not t.get("predicted_per_second"):
        ct = r.get("usage", {}).get("completion_tokens", 0)
        t["predicted_per_second"] = ct / max(time.time() - chat._t0, 0.1)
    return {"message": {"content": msg.get("content") or "", "tool_calls": tcs},
            "prompt_eval_count": r.get("usage", {}).get("prompt_tokens", 0), "tok_s": t.get("predicted_per_second", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=32768)
    a = ap.parse_args()
    results = []
    for name, (build, grade) in bench.SCENARIOS.items():
        for rep in range(a.reps):
            t = time.time()
            try:
                r = chat(build(), a.ctx, seed=rep + 1)
                ok, why = grade(r)
                ptok, tps = r["prompt_eval_count"], r["tok_s"]
            except Exception as e:  # noqa: BLE001
                ok, why, ptok, tps = False, f"error {e}", 0, 0
            row = dict(model=a.label, scenario=name, rep=rep, ok=ok, why=why, prompt_tokens=ptok,
                       tok_s=round(tps, 1), secs=round(time.time() - t, 1))
            results.append(row)
            print(json.dumps(row), flush=True)
    out = os.path.join(os.environ.get("BENCH_OUT", "benchmark-results"), f"local-models-oai-{int(time.time())}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(results, open(out, "w"), indent=1)
    per = [f"{sum(r['ok'] for r in results if r['scenario'] == s)}/{a.reps}" for s in bench.SCENARIOS]
    print(f"\n{a.label} | " + " | ".join(per) + f" | {sum(r['ok'] for r in results)}/{len(results)}")


if __name__ == "__main__":
    main()
