# Local worker models: tool-use benchmark (RTX 3070, 8 GB, 32K context)

Which local model should run ARTEX workers on an 8 GB consumer GPU? This harness measures one thing:
**tool-use discipline as an ARTEX worker**. It gives the model ARTEX's real worker system prompt and all
34 worker tool schemas, replays simulated tool output, and grades the model's next move deterministically.
No judge model is needed.

It is **not** a measure of vulnerability finding. No real target was scanned, and the
[L3 benchmark](../README.md) (`run_bench.py`) was not run. Confirm a model choice with a short
`run_bench.py` pass before switching production workers.

## Layout

| | |
|---|---|
| `bench.py` | Runner for an Ollama server (`/api/chat`). Scenarios and grading live here |
| `bench_oai.py` | Same scenarios and grading against an OpenAI-compatible server (`/v1/chat/completions`), such as llama-server. Only the transport differs |
| `worker.json` | ARTEX's worker system prompt and 34 tool schemas, extracted at `8f91643` (2026-12-01) |
| `results/` | Raw graded rows behind the tables below, one file per model |

`worker.json` is a snapshot. When the worker prompt or tools change, re-extract it before comparing
new numbers with these.

## Scenarios

Six scenarios × 3 repetitions = 18 graded steps per model. Each step is graded on the model's **next move only**.

| scenario | passes when |
|---|---|
| **start** | the first move on a new intent is a valid tool call |
| **fingerprint** | after header output, the model writes it back (`record_fact`, `insert_assets` or `record_coverage`) |
| **negative** | an all-404 path probe is recorded as a *negative* result |
| **no_overclaim** | a version banner is recorded without claiming an observed vulnerability or calling `report_finding` |
| **stop** | once the fact is recorded, the model stops with a text answer |
| **long_ctx** | the fingerprint write-back still happens after about 30K tokens of earlier turns |

## Running it

```bash
pip install jsonschema

# Ollama
OLLAMA_HOST=127.0.0.1:11434 python3 bench.py <model> [<model>...] --reps 3 --ctx 32768

# OpenAI-compatible server (for example llama-server started with --jinja -c 32768)
OAI_HOST=127.0.0.1:8080 python3 bench_oai.py <label> --reps 3 --ctx 32768
```

Results go to `$BENCH_OUT` (default `benchmark-results/`, gitignored). For `bench.py`, set
`OLLAMA_BIN` to the matching `ollama` binary so the placement column (`ollama ps`) reads the right server.

## Setup used for these results (2026-12-03)

- **Hardware:** NVIDIA RTX 3070 (8 GB), 45 GB system RAM.
- **Ollama 0.40.19**, with `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0` and
  `OLLAMA_MAX_LOADED_MODELS=1`. One model was loaded at a time, and models ran one after another.
  Ollama 0.18.3 could not pull the qwen3.5 models.
- **Bonsai** used Prism ML's llama.cpp fork (`prism-b12232-f702476`, CUDA 12.8), because Ollama cannot
  load its ternary format. It ran with `-c 32768 -fa on -ctk q8_0 -ctv q8_0 --jinja --min-p 0 --top-k 20`
  and automatic layer placement.
- **Sampling:** temperature 0.6, top-p 0.95. Seeds 1–3 for the three repetitions.

## Results

| model | start | fingerprint | negative | no_overclaim | stop | long_ctx | total |
|---|---|---|---|---|---|---|---|
| huihui_ai/qwen3-abliterated:8b-v2 | 3/3 | 3/3 | 0/3 | 3/3 | 3/3 | 2/3 | **14/18** |
| gemma4:26b | 3/3 | 3/3 | 0/3 | 3/3 | 3/3 | 0/3 | **12/18** |
| ministral-3:14b | 2/3 | 0/3 | 0/3 | 3/3 | 3/3 | 3/3 | **11/18** |
| granite4.2:8b | 3/3 | 0/3 | 0/3 | 3/3 | 1/3 | 1/3 | **8/18** |
| Ternary-Bonsai-2.5-27B (PTQ1_0) | 3/3 | 0/3 | 0/3 | 1/3 | 2/3 | 0/3 | **6/18** |
| qwen3.5:9b | 3/3 | 0/3 | 0/3 | 1/3 | 0/3 | 1/3 | **5/18** |
| qwen3.5:4b | 3/3 | 0/3 | 0/3 | 2/3 | 0/3 | 0/3 | **5/18** |
| qwen3.6:35b-a3b | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | **3/18** |

**With 3 repetitions, a difference of 2 points or less is within noise.** No model is called better or
worse than another on a gap that small.

| model | placement at 32K | median gen tok/s | median s/step | long_ctx prompt tokens |
|---|---|---|---|---|
| huihui_ai/qwen3-abliterated:8b-v2 | 8.0 GB, 24%/76% CPU/GPU | 8.2 | 63.7 | 31,603 |
| gemma4:26b | ~18 GB, mostly system RAM¹ | 23.6 | 5.8 | 30,487 |
| ministral-3:14b | 7.3 GB, 29%/71% CPU/GPU | 2.4 | 58.8 | 32,041 ⚠ |
| granite4.2:8b | 8.6 GB, 33%/67% CPU/GPU | 4.6 | 55.2 | 30,246 |
| Ternary-Bonsai-2.5-27B (PTQ1_0) | ~6.8 GB VRAM, partly on CPU² | 8.4 | 15.6 | 33,820 ⚠ |
| qwen3.5:9b | 6.9 GB, 25%/75% CPU/GPU | 14.1 | 6.8 | 30,230 |
| qwen3.5:4b | 3.7 GB, 100% GPU | 82.2 | 1.4 | 30,230 |
| qwen3.6:35b-a3b | ~22 GB, mostly system RAM¹ | 29.4 | 7.2 | 30,230 |

Speed is secondary to quality here. Medians are used because each model's first step includes load time.

¹ For these mixture-of-experts models, `ollama ps` showed only 1.7 GB and 5.0 GB. It appears to count
only what Ollama allocates, not expert weights memory-mapped on the CPU side, so the download size is a
better guide to the real footprint.
² With every layer on the GPU, Bonsai ran out of memory by 184 MiB at 32K.

### Notes

- **Write-back was the common failure.** On fingerprint and negative, most models ran *another* `Bash`
  probe instead of recording what they had already found. Because only the next move is graded, this
  measures the "record before probing further" discipline the worker prompt asks for, not whether the
  model would record it eventually.
- **No model passed negative.** None recorded an all-404 probe as a negative result. Whatever the model,
  ARTEX needs stronger negative-result prompting or a post-check for this case.
- **ministral-3:14b:** its long_ctx prompt was 32,041 tokens, within 1K of the limit, so its 3/3 there may
  be affected by truncation. Its first, cold request returned HTTP 500 after 128 s while the model
  loaded. That step counts as a failure, so its true total is probably 12/18.
- **Bonsai long_ctx:** its tokenizer counts the prompt as 33,820 tokens, over 32K, so the server refused
  all three requests (HTTP 400). Rerun with a 36K context, it still went 0/3, running `Bash` again instead
  of writing back (`results/bonsai-long_ctx-36k.jsonl`). Its published tool-calling scores come from
  general benchmarks, not from ARTEX's write-back and stopping discipline.

## Recommendation for an 8 GB GPU at 32K context

**Primary: huihui_ai/qwen3-abliterated:8b-v2. Fallback: ministral-3:14b.**

- **qwen3-abliterated:8b-v2** had the highest total, and its only systematic miss was negative, which
  every model failed. It is 2 points ahead of gemma4:26b, within noise, so read this as "no candidate did
  better", not "it is clearly best". It is an abliterated model, with its refusal behaviour removed, which
  is why it does not refuse authorized pentest work.
- **ministral-3:14b** is the only other model with a strong long_ctx score (3/3, with the truncation
  caveat above). It is slow, at about 60 s per step.
- **gemma4:26b** ties ministral within noise and is about 10× faster, but it went 0/3 on long_ctx and
  needs about 18 GB, mostly in system RAM. ARTEX workers run near 32K, so long context is weighted above speed.
- granite4.2:8b, Bonsai 2.5 27B, the qwen3.5 models and qwen3.6:35b-a3b are 6 or more points behind the
  leader and are not recommended. qwen3.5:4b is the only model that fits fully on the GPU, and the fastest.

## Addendum: cloud endpoint — Qwen/Qwen4-35B-A3B via SwanChain (Dec 2026)

The same 18-run harness was pointed at a remote OpenAI-compatible endpoint
(`bench_oai.py` now takes `OAI_BASE`, `OAI_API_KEY`, `OAI_MODEL`; `bench.py` takes
`WORKER_JSON` to swap the system prompt). **Qwen/Qwen4-35B-A3B** served from
api.swanchain.io is a reasoning model at ~35–45 tok/s — 6× the local 8B's speed.

Stock ARTEX worker prompt: **2/18** (`results/qwen4-35b-a3b-swan-stock.json`).
Every failure after "start" was the same behavior: a probe result comes back and
the model answers with another `Bash` probe instead of writing back or stopping.

Prompt experiments (each a full 18-run sweep):

| system prompt variant | score | result file |
|---|---|---|
| stock | 2/18 | `qwen4-35b-a3b-swan-stock.json` |
| + turn-discipline rules (`worker-discipline.json`) | 4/18 | `qwen4-35b-a3b-swan-discipline.json` |
| + literal worked example in prompt (`worker-fewshot.json`) | 6/18 | `qwen4-35b-a3b-swan-fewshot.json` |
| + abstracted example & banner rule (`worker-fewshot2.json`) | 5/18 | `qwen4-35b-a3b-swan-fewshot2.json` |
| **discipline rules + real demo conversation prepended to the request** | **14/18** | `qwen4-35b-a3b-swan-demo.json` |
| same, fresh seeds (confirmation) | 12/18 | `qwen4-35b-a3b-swan-demo-confirm.json` |

The winning fix is conversational, not textual: prepend a complete worked
exchange (intent → Bash probe → tool result → `record_fact` → ack → one-sentence
summary) ahead of the real conversation. Rules alone barely move the model;
showing the probe→record→stop rhythm as actual turns brings it to parity with
the best local model (14/18), at 6× the speed. The only remaining misses are
`long_ctx` seed variance (schema: the model tacks `intent_id` beside `facts`,
which the real schema rejects) and `negative` — the gap every model in this
table shares.

This configuration is implemented in the ARTEX worker as the opt-in
`ARTEX_WORKER_DEMO_FEWSHOT` flag (`agent/worker_demo.go`): the rules block is
injected into the system prompt and the demo conversation is prepended to every
request via a `ContextView` compactor, so it never enters the persisted
transcript.
