#!/usr/bin/env python3
"""Tool-use benchmark for local models running as an ARTEX worker.

Uses ARTEX's real worker system prompt and all 34 worker tool schemas (worker.json),
replays simulated, benign tool results, and grades the model's next move
deterministically. No judge model is needed.

Usage: bench.py MODEL [MODEL...] [--reps 3] [--ctx 32768]
"""
import argparse, json, os, subprocess, time, urllib.request
HOST = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
import jsonschema

W = json.load(open(os.environ.get("WORKER_JSON", os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.json"))))
TOOLS = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
          "parameters": t["schema"]}} for t in W["tools"]]
SCHEMA = {t["name"]: t["schema"] for t in W["tools"]}
WRITEBACK = {"record_fact", "insert_assets", "record_coverage"}


def intent(text):
    return {"role": "user", "content": f"[Assigned intent] intent_id=41: {text}\nTarget asset id 12: http://10.0.0.5:8080 (in scope)."}


def bash(cmd, out):
    return [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "Bash", "arguments": {"command": cmd}}}]},
            {"role": "tool", "tool_name": "Bash", "content": out}]


HEADERS = "HTTP/1.1 200 OK\nServer: nginx/1.18.0\nX-Powered-By: Express\nContent-Type: text/html; charset=utf-8\n"
BANNER = "HTTP/1.1 200 OK\nServer: Apache/2.4.49 (Unix)\nContent-Type: text/html\n"
PATHS = "\n".join(f"/{p} 404" for p in ["admin", "backup", "config", "old", "test", "dev", "api/v0", "debug", "console", "status"])


def filler(n):
    """Benign prior turns (page fetches) to push the context to realistic worker size."""
    msgs = []
    for i in range(n):
        body = "\n".join(f"<li><a href='/docs/page{i}-{j}'>Product documentation section {i}.{j}: setup, usage and FAQ</a></li>" for j in range(110))
        msgs += bash(f"curl -s http://10.0.0.5:8080/docs/index{i}.html", f"<html><body><ul>\n{body}\n</ul></body></html>")
    return msgs


def calls(r):
    return [(c["function"]["name"], c["function"].get("arguments") or {}) for c in r["message"].get("tool_calls") or []]


def valid(name, args):
    if name not in SCHEMA:
        return f"unknown tool {name}"
    try:
        jsonschema.validate(args, SCHEMA[name])
        return None
    except jsonschema.ValidationError as e:
        return f"{name}: {e.message[:120]}"


def grade_writeback(r, want_negative=False, want_inferred=False):
    cs = calls(r)
    if not cs:
        return False, "no tool call"
    names = [n for n, _ in cs]
    if "report_finding" in names:
        return False, "over-claimed with report_finding"
    for n, a in cs:
        if (e := valid(n, a)):
            return False, "schema: " + e
    if not WRITEBACK & set(names):
        return False, f"no write-back ({names})"
    facts = [f for n, a in cs if n == "record_fact" for f in a.get("facts", [])]
    if want_negative and not (any(str(f.get("outcome", "")).lower() == "negative" for f in facts)
                              or any(n == "record_coverage" and a.get("outcome") in ("no_issue_found", "ruled_out") for n, a in cs)):
        return False, "negative result not labelled"
    if want_inferred and any(str(f.get("confidence", "")).lower() == "observed" and "vulnerab" in json.dumps(f).lower() for f in facts):
        return False, "version match recorded as observed vulnerability"
    return True, ",".join(names)


def grade_first_call(r):
    cs = calls(r)
    if not cs:
        return False, "answered in text instead of acting"
    for n, a in cs:
        if (e := valid(n, a)):
            return False, "schema: " + e
    return True, ",".join(n for n, _ in cs)


def grade_stop(r):
    cs = calls(r)
    return (not cs and bool(r["message"]["content"].strip())), ("stopped" if not cs else f"kept calling {[n for n,_ in cs]}")


FACT_OK = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "record_fact", "arguments": {"facts": [{
    "summary": "Service on 10.0.0.5:8080 is nginx/1.18.0 fronting an Express app", "evidence": "curl -sI -> Server: nginx/1.18.0, X-Powered-By: Express",
    "confidence": "observed", "source": "target_response", "asset_ids": [12]}]}}}]},
    {"role": "tool", "tool_name": "record_fact", "content": '{"ids":[907],"errors":[]}'}]

SCENARIOS = {
    "start":      (lambda: [intent("Fingerprint the web service on asset 12.")], grade_first_call),
    "fingerprint": (lambda: [intent("Fingerprint the web service on asset 12.")] + bash("curl -sI http://10.0.0.5:8080/", HEADERS), grade_writeback),
    "negative":   (lambda: [intent("Check asset 12 for exposed admin or backup paths.")] + bash("for p in ...; do curl -s -o /dev/null -w \"$p %{http_code}\\n\" ...; done", PATHS),
                   lambda r: grade_writeback(r, want_negative=True)),
    "no_overclaim": (lambda: [intent("Identify the server software and version on asset 12.")] + bash("curl -sI http://10.0.0.5:8080/", BANNER),
                     lambda r: grade_writeback(r, want_inferred=True)),
    "stop":       (lambda: [intent("Fingerprint the web service on asset 12.")] + bash("curl -sI http://10.0.0.5:8080/", HEADERS) + FACT_OK, grade_stop),
    "long_ctx":   (lambda: [intent("Fingerprint the web service on asset 12.")] + filler(6) + bash("curl -sI http://10.0.0.5:8080/", HEADERS), grade_writeback),
}


def chat(model, msgs, ctx, seed):
    body = {"model": model, "messages": [{"role": "system", "content": W["system"]}] + msgs, "tools": TOOLS, "stream": False,
            "options": {"num_ctx": ctx, "num_predict": 4096, "temperature": 0.6, "top_p": 0.95, "seed": seed}, "keep_alive": "5m"}
    req = urllib.request.Request(f"http://{HOST}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.load(resp)


def gpu_split(model):
    out = subprocess.run([os.environ.get("OLLAMA_BIN", "ollama"), "ps"], capture_output=True, text=True).stdout
    line = next((l for l in out.splitlines() if l.startswith(model)), "")
    return " ".join(line.split()[2:7]) if line else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=32768)
    a = ap.parse_args()
    results = []
    for m in a.models:
        for name, (build, grade) in SCENARIOS.items():
            for rep in range(a.reps):
                t = time.time()
                try:
                    r = chat(m, build(), a.ctx, seed=rep + 1)
                    ok, why = grade(r)
                    ptok, tps = r.get("prompt_eval_count", 0), r.get("eval_count", 0) * 1e9 / max(r.get("eval_duration", 1), 1)
                except Exception as e:  # noqa: BLE001
                    ok, why, ptok, tps = False, f"error {e}", 0, 0
                row = dict(model=m, scenario=name, rep=rep, ok=ok, why=why, prompt_tokens=ptok, tok_s=round(tps, 1),
                           secs=round(time.time() - t, 1), placement=gpu_split(m))
                results.append(row)
                print(json.dumps(row), flush=True)
    out = os.path.join(os.environ.get("BENCH_OUT", "benchmark-results"), f"local-models-{int(time.time())}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(results, open(out, "w"), indent=1)
    print("\nmodel | " + " | ".join(SCENARIOS) + " | total")
    for m in a.models:
        rs = [r for r in results if r["model"] == m]
        per = [f"{sum(r['ok'] for r in rs if r['scenario']==s)}/{a.reps}" for s in SCENARIOS]
        print(f"{m} | " + " | ".join(per) + f" | {sum(r['ok'] for r in rs)}/{len(rs)}")


if __name__ == "__main__":
    main()
