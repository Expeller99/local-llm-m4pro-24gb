<div align="center">

# Local LLMs on a 24 GB MacBook Pro

**What actually decides how fast (and how well) a local model runs on an M4 Pro, measured request by request.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-2%20models%20measured-2ea44f)
![Mac](https://img.shields.io/badge/Mac-M4%20Pro%20·%2024%20GB-lightgrey?logo=apple)
![Engine](https://img.shields.io/badge/LM%20Studio-0.4.29%20·%20llama.cpp%20Metal-6a4ce2)
![Models](https://img.shields.io/badge/models-Qwen3.8--27B%20·%20Qwen3.5--9B-257de0)
![Requests](https://img.shields.io/badge/logged%20requests-3%2C500%2B-orange)

[Findings](#findings) · [27B vs 9B](#27b-or-9b) · [Checklist](#checklist-get-full-speed-on-your-mac) · [Methods](#what-is-measured) · [Reproduce](#reproduce) · [Add your Mac](#add-your-mac) · [🇷🇺 Русская версия](README.ru.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero_power_dark.png">
  <img alt="Qwen3.8-27B on a 24 GB M4 Pro: about 9 tokens/s on battery in Low Power Mode, 20 on battery in High Power, 24 plugged in" src="assets/hero_power_light.png">
</picture>

</div>

> **The first "it's too slow" verdict was wrong.** The 27B model looked unusable at 6–9 tokens/s, and the obvious suspect was memory: only 24 GB, a 14 GB model, 15 GB of swap. Most of the slowdown turned out to be the battery's **Low Power Mode**. The same model, on the same Mac, generates 2–3× faster when plugged in or set to High Power. Memory pressure, once tested properly, barely mattered.

## Findings

Every number links back to raw JSON lines in [`results/`](results); the full analysis with charts and tests is in [`analysis.ipynb`](analysis.ipynb).

1. **Power mode beats everything else.** Qwen3.8-27B generation: **9.2 → 20.1 → 24.1 tokens/s** (battery Low Power → battery High Power → plugged in, High Power). Prompt processing: **49 → 98 → 115 tokens/s**. Check `pmset -g batt` and `pmset -g custom` before you benchmark anything.
2. **Swap from the model file doesn't slow generation.** A naive regression says page-ins hurt. Compare requests *within the same test* (block fixed effects, n = 863) and the effect is gone: p = 0.42. Heavy swapping by *other* apps costs about 0.5 token/s per 100 MB/s. Close big apps, but don't expect miracles.
3. **A dense 27B is usable on 24 GB.** It runs at 75% of the memory-bandwidth ceiling (273 GB/s ÷ 14.35 GB ≈ 19 tokens/s). MTP speculative decoding adds **+5.4 tokens/s** and cuts energy per token by 16%.
4. **The small model is 2× faster, 3.5× faster on prompts and uses a third of the energy, but it is less accurate.** See [27B or 9B?](#27b-or-9b) below.
5. **LM Studio can silently change your context length.** When a load runs out of GPU memory, LM Studio still reports "model loaded". The next request respawns the model at the default **8192** context and succeeds, so a "64k" test actually ran at 8k. [`audit_loads.py`](audit_loads.py) checks every row against LM Studio's server log; 12 rows were caught and excluded. After changing context, check `lms ps`.
6. **The Python SDK and `lms load` are not the same load.** SDK loads get 4 parallel slots, `lms load --parallel 1` gets one. On the 27B the single-slot load generates **11% faster** (20.3 vs 18.2 tokens/s, p = 0.006) and fits more context: **48k** vs 32k. On the 9B there's no speed difference.
7. **Prompt caching saves agents.** A 7.9k-token system prompt takes ~70 s cold and **~0.5 s** when it's reused unchanged. Keep agent prompts stable and append-only.
8. **Russian costs a few points.** On the same 150 MGSM problems both models score about 5 points lower in Russian than in English (9B 91 → 85%, 27B 90 → 85%; not significant at this size).
9. **It gets hot, but the scheduler doesn't throttle.** The GPU reaches 99–101 °C during long prompts. macOS never raised a thermal warning, and 20 long answers in a row kept the same speed (trend −0.01 tokens/s per answer, p = 0.63).

## 27B or 9B?

Same scripts, same prompts, same questions (seed 42), same token caps. Only the model changes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/models_dark.png">
  <img alt="Qwen3.8-27B vs Qwen3.5-9B: generation 18 vs 39 tokens/s, prompt processing 117 vs 410 tokens/s, 5.1 vs 1.9 joules per token; 27B more accurate on most benchmark subsets" src="assets/models_light.png">
</picture>

| | Qwen3.8-27B `UD-IQ4_XS` (14.35 GB) | Qwen3.5-9B `Q4_K_M` (5.68 GB) |
|---|---|---|
| Generation, plugged in | 19.8 tokens/s with MTP, 14.3 without | **39.1** tokens/s (no MTP head in this GGUF) |
| Prompt processing | ~115 tokens/s | **~410** tokens/s |
| Energy per generated token (whole Mac) | 5.1 J with MTP, 6.0 J without | **1.9 J** |
| Largest working context (`lms load --parallel 1`) | 48k (a 41k-token prompt in 7 min) | **128k** (a 109k-token prompt in 7.9 min) |
| Free RAM during runs (median) | 7%, swap up to 18.8 GB | 29%, swap up to 9.8 GB |
| Accuracy on paired questions | **ahead in 11 of 13 subsets** | tied on easy math and Russian instructions |

**How sure are we about accuracy?** On questions where the two models disagreed (all subsets without thinking), the 27B was right **100 times** and the 9B **55 times**: McNemar p = 0.0004. No single subset survives Holm correction across all 13. The biggest single gaps (HumanEval 97 vs 83%; with thinking, GSM8K 97 vs 77% and MMLU-Pro 73 vs 47%) have p ≈ 0.02–0.03 before correction. With thinking on, the 9B reasons longer and hits the token cap more often (20% and 47% of answers truncated). A re-run of truncated answers with higher caps is in progress, so the thinking gaps may shrink.

**Bottom line for a 24 GB Mac.** For chat, agents with long prompts, long documents and battery life, the 9B is the better tool: 2–3.5× faster, about a third of the energy per token, nearly three times the context. For hard reasoning and code, the 27B is measurably better, if you can wait.

## Checklist: get full speed on your Mac

- [ ] **Plug in, or set Energy Mode to High Power** (System Settings → Battery). Low Power Mode roughly halves tokens/s.
- [ ] **Load with `lms load --parallel 1`** (or check `lms ps`) if you need maximum speed and context from one chat. SDK loads use 4 slots.
- [ ] **After changing context, verify it.** An out-of-memory load can silently fall back to 8192 tokens.
- [ ] **Keep the system prompt stable** so the prefix cache hits. Changing anything near the top makes the model re-read everything.
- [ ] **Turn thinking off for simple tasks**, and give it a big token budget when you do need it: truncated reasoning counts as a wrong answer.
- [ ] **Measure prompt processing, not only generation.** Agents send 10–20k tokens per turn; at ~115 tokens/s that's two minutes before the first word on a 27B.
- [ ] **Leave flash attention on.** Without it the 27B ran out of GPU memory at 32k context.

## What is measured

Twenty hypotheses about *why* the speed is what it is: memory and swap, GPU wired limit, model architecture, quant format, MTP, thinking, prompt cache, KV cache type, batch size, heat and power. Each one has a test and a data file: [`HYPOTHESES.md`](HYPOTHESES.md). Things that came up along the way: [`FINDINGS.md`](FINDINGS.md). Other people's numbers we compare against: [`SOURCES.md`](SOURCES.md).

| Suite | Script | What it measures |
|---|---|---|
| First pass | [`bench.py`](bench.py) | generation with/without MTP, prefill 1.5k–11k tokens, 5 tool calls, thinking |
| Extended | [`bench2.py`](bench2.py) | repeatability, answer length, prefill 0.5k–16k, prefix cache, 20 tool-calling scenarios × 3, 8 real tasks, thinking vs accuracy, load variants (mmap vs RAM, context, KV q8), flash attention, batch size |
| Other people's claims | [`bench3.py`](bench3.py) | MTP vs prefill, MTP draft length, prompt reuse, KV f16 vs q8, batch, context, CPU offload, 20 long answers in a row (heat) |
| Standard benchmarks | [`bench4.py`](bench4.py) | llama-bench method (pp512/pp2048/tg128/tg512), determinism, GSM8K, MMLU, MMLU-Pro, MMLU in Russian (Global-MMLU), IFEval-style instructions in Russian, HumanEval pass@1, needle in a haystack up to 24k, structured output, multi-turn tools, two parallel requests |
| Energy and language | [`bench5.py`](bench5.py) | watts, temperature and fan via [macmon](https://github.com/vladkens/macmon) (no sudo), joules per token; MGSM, 150 problems in English and Russian |
| Context limits | [`ctx_boundary_cli.py`](ctx_boundary_cli.py), [`slots_test.py`](slots_test.py) | the largest context that loads *and* answers an 85%-full prompt; SDK vs CLI load |
| Second model | [`run_9b.py`](run_9b.py) | the same suite on Qwen3.5-9B with every script unchanged |
| Load audit | [`audit_loads.py`](audit_loads.py) | matches every row to the context LM Studio actually served |

Every request is one JSON line: time to first token, generation and prompt speed, page-ins and swap during the request, GPU utilisation, free RAM, power source and mode, and the model's answer.

**Statistics:** mean with t-based 95% CI; Wilson intervals for success rates; Welch and Mann–Whitney tests, bootstrap differences and Cohen's d for speed; exact McNemar for paired answers (same question, two models or two settings); Holm correction across subsets; ABBA ordering for load variants; regression with block fixed effects and HC3 errors for memory pressure. Rows that overlap background activity ([`results/interference_log.jsonl`](results/interference_log.jsonl)) or a misreported load ([`results/load_audit.csv`](results/load_audit.csv)) are excluded.

## Setup

| | |
|---|---|
| Mac | MacBook Pro, Apple M4 Pro: 14 CPU cores, 20 GPU cores, Metal 4 |
| Memory | 24 GB unified, 273 GB/s |
| OS | macOS 27.2.1 |
| Engine | LM Studio 0.4.29, llama.cpp Metal runtime 2.84.0 |
| Model 1 | [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) GGUF `UD-IQ4_XS`, 14.35 GB, with MTP layers |
| Model 2 | [Qwen3.5-9B](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) GGUF `Q4_K_M`, 5.68 GB |

Full environment: [`results/environment.txt`](results/environment.txt).

## Reproduce

You need LM Studio (server on `localhost:1234`), `python3` and [`uv`](https://docs.astral.sh/uv/).

```bash
python3 fetch_data.py      # fixed seed-42 subsets of GSM8K, MMLU, MMLU-Pro, Global-MMLU (ru), HumanEval, MGSM
./run_all.sh               # bench2 → bench3 → bench → memory variants; writes results/*.jsonl
caffeinate -is uv run -q --with lmstudio python run_9b.py    # the same suite on a second model → results/qwen3.5-9b/
python3 audit_loads.py     # check every load against LM Studio's server log → results/load_audit.csv
```

```bash
python3 build_notebook.py
uv run --with jupyter --with pandas --with matplotlib --with scipy --with statsmodels \
  jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

- Prompt-processing tests use a long Russian document as filler (`docs/HARNESS_PLAN.md`, two folders up). It's a private planning note and isn't included; put any long text there.
- The scripts stop themselves if free RAM drops below 3%, swap exceeds 30 GB, free disk drops below 25 GB, or the battery falls below 15%.

## Add your Mac

Different chip, more memory, MLX instead of GGUF? **[Open a "Mac results" issue](../../issues/new?template=mac-results.yml)** with your numbers. The form asks for exactly what's needed to compare runs fairly: chip, GPU cores, memory, power mode, engine and model file. Results will be collected into a community table here.

## Roadmap

- [x] Qwen3.8-27B: speed, memory, power, MTP, prompt cache, tools, quality subsets
- [x] Qwen3.5-9B on the same suite: does a small model that fits comfortably beat a big one that swaps?
- [x] Energy per token without sudo (macmon), MGSM English vs Russian
- [ ] Re-run of answers that hit the token cap, with higher caps (running)
- [ ] MoE models with few active parameters (LFM2.5-24B-A2B, Gemma 4 26B-A4B)
- [ ] MLX vs GGUF on the same model
- [ ] Community results table

## Limitations

One machine. Benchmark subsets are small (13–250 items): good for comparing models on the same questions, not equal to official full-set scores. Token caps are the same for both models, and truncated answers count as wrong; the share of truncated answers is reported next to every score. The power-mode comparison uses runs from different times of day; the controlled model comparison does not. Energy is measured with macmon (system and chip watts, no sudo), not with a wall meter.

## Citation

If this helps your work, cite it via [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

Code: [MIT](LICENSE). Data subsets in `data/` come from open datasets with their own licences: GSM8K (MIT), MMLU (MIT), MMLU-Pro (MIT), Global-MMLU (Apache-2.0), HumanEval (MIT), MGSM (CC BY-SA 4.0).
