<div align="center">

# Local LLMs on a 24 GB MacBook Pro

**What actually decides how fast a local model runs on an M4 Pro, measured request by request.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-overnight%20runs%20in%20progress-orange)
![Mac](https://img.shields.io/badge/Mac-M4%20Pro%20·%2024%20GB-lightgrey?logo=apple)
![Engine](https://img.shields.io/badge/LM%20Studio-0.4.29%20·%20llama.cpp%20Metal-6a4ce2)
![Models](https://img.shields.io/badge/models-Qwen3.8--27B%20·%20Qwen3.5--9B-257de0)

[Findings](#findings-so-far) · [Checklist](#checklist-get-full-speed-on-your-mac) · [Methods](#what-is-measured) · [Reproduce](#reproduce) · [Add your Mac](#add-your-mac) · [🇷🇺 Русская версия](README.ru.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero_power_dark.png">
  <img alt="Qwen3.8-27B on a 24 GB M4 Pro: about 9 tokens/s on battery in Low Power Mode, 20 on battery in High Power, 25 plugged in" src="assets/hero_power_light.png">
</picture>

</div>

> **The first "it's too slow" verdict was wrong.** The 27B model looked unusable at 6–9 tokens/s, and the obvious suspect was memory: only 24 GB, a 14 GB model, 15 GB of swap. Most of the slowdown turned out to be the battery's **Low Power Mode**. The same model, on the same Mac, generates 2–3× faster when plugged in or set to High Power.

## Findings so far

Preliminary numbers. Full runs are still going; every number links to raw data in [`results/`](results).

1. **Power mode beats everything else.** Qwen3.8-27B generation: **9.2 → 20.1 → 25.1 tokens/s** (battery Low Power → battery High Power → plugged in, High Power). Prompt processing: **49 → 98 → 114 tokens/s**. Check `pmset -g batt` and `pmset -g custom` before you benchmark anything.
2. **A dense 27B is usable on 24 GB.** With the right power setting it reaches the memory-bandwidth ceiling (273 GB/s ÷ 14.35 GB ≈ 19 tokens/s; MTP speculative decoding pushes it past that).
3. **Prompt caching saves agents.** A 7.9k-token system prompt takes ~70 s cold and **~0.5 s** when it's reused unchanged. Keep agent prompts stable and append-only.
4. **Memory pressure is real but secondary.** With 6–8% RAM free and swap growing, speed drops as disk page-ins rise during a request. Closing apps moved the mean from 8.4 to 9.9 tokens/s, far less than the power mode did.
5. **Tool calling works for simple single-step tasks** (10/10 in the first pass; the 20-scenario × 3 suite with "no tool needed" and multi-call cases is in progress).

> These comparisons come from runs at different times, and free RAM also differed between them. Controlled, interleaved re-runs are in progress. Treat the effect sizes as direction, not as final values.

## Checklist: get full speed on your Mac

- [ ] **Plug in, or set Energy Mode to High Power** (System Settings → Battery). Low Power Mode roughly halves tokens/s.
- [ ] **Leave headroom.** Model file + KV cache + ~6–8 GB for macOS and apps. On 24 GB a 14 GB model works but swaps; close heavy apps.
- [ ] **Keep the system prompt stable** so the prefix cache hits. Changing anything near the top makes the model re-read everything.
- [ ] **Turn thinking off for simple tasks.** Thinking mode multiplies the answer time on easy prompts.
- [ ] **Measure prompt processing, not only generation.** Agents send 10–20k tokens per turn; at ~100 tokens/s that's minutes before the first word.

## What is measured

Twenty hypotheses about *why* the speed is what it is: memory and swap, GPU wired limit, model architecture, quant format, MTP, thinking, prompt cache, KV cache type, batch size, heat and power. Each one has a test and a data file: [`HYPOTHESES.md`](HYPOTHESES.md). Other people's numbers we compare against: [`SOURCES.md`](SOURCES.md).

| Suite | Script | What it measures |
|---|---|---|
| First pass | [`bench.py`](bench.py) | generation with/without MTP, prefill 1.5k–11k tokens, 5 tool calls, thinking |
| Extended | [`bench2.py`](bench2.py) | repeatability, answer length, prefill 0.5k–16k, prefix cache, 20 tool-calling scenarios × 3, 8 real tasks, thinking vs accuracy, load variants (mmap vs RAM, context, KV q8), flash attention, batch size |
| Other people's claims | [`bench3.py`](bench3.py) | MTP vs prefill, MTP draft length, prompt reuse, KV f16 vs q8, batch, context, CPU offload, 20 long answers in a row (heat) |
| Standard benchmarks | [`bench4.py`](bench4.py) | llama-bench method (pp512/pp2048/tg128/tg512), determinism, GSM8K, MMLU, MMLU in Russian (Global-MMLU), IFEval-style instructions in Russian, HumanEval pass@1, needle in a haystack up to 24k |
| Second model | `run_9b.py` | the same suite on Qwen3.5-9B Q4_K_M (5.7 GB): same family, no memory pressure |

Every request is one JSON line: time to first token, generation and prompt speed, page-ins and swap during the request, GPU utilisation, free RAM, power source and mode, and the model's answer.

**Statistics:** mean ± sd with t-based 95% CI and median; Wilson intervals for success rates; bootstrap differences, Cohen's d and Holm correction for comparisons; McNemar for paired thinking-on/off answers. Full analysis with charts: [`analysis.ipynb`](analysis.ipynb).

## Setup

| | |
|---|---|
| Mac | MacBook Pro, Apple M4 Pro: 14 CPU cores, 20 GPU cores, Metal 4 |
| Memory | 24 GB unified, 273 GB/s |
| OS | macOS 27.2.1 |
| Engine | LM Studio 0.4.29, llama.cpp Metal runtime 2.84.0 |
| Model 1 | [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) GGUF `UD-IQ4_XS`, 14.35 GB |
| Model 2 | [Qwen3.5-9B](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) GGUF `Q4_K_M`, 5.68 GB |

Full environment: [`results/environment.txt`](results/environment.txt).

## Reproduce

You need LM Studio (server on `localhost:1234`), `python3` and [`uv`](https://docs.astral.sh/uv/).

```bash
python3 fetch_data.py      # fixed seed-42 subsets of GSM8K, MMLU, Global-MMLU (ru), HumanEval
./run_all.sh               # bench2 → bench3 → bench → memory variants; writes results/*.jsonl
python3 analyze.py         # results/summary.md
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
- [ ] Qwen3.5-9B on the same suite: does a small model that fits comfortably beat a big one that swaps?
- [ ] Interleaved re-runs of the power and memory comparisons
- [ ] MoE models with few active parameters (LFM2.5-24B-A2B, Gemma 4 26B-A4B)
- [ ] MLX vs GGUF on the same model, energy per token without sudo (macmon)
- [ ] Community results table

## Limitations

One machine. Benchmark subsets are small (20–150 items): good for comparing models on the same questions, not equal to official full-set scores. Ordinary apps were open during some runs; free RAM is logged on every row.

## Citation

If this helps your work, cite it via [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

Code: [MIT](LICENSE). Data subsets in `data/` come from open datasets with their own licences: GSM8K (MIT), MMLU (MIT), Global-MMLU (Apache-2.0), HumanEval (MIT).
