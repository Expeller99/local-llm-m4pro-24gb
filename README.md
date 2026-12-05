<div align="center">

# Local LLMs on a 24 GB MacBook Pro

**Which local model to run on an M4 Pro, why it is as fast as it is, and how accurate it really is: measured request by request.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-2%20models%20measured-2ea44f)
![Mac](https://img.shields.io/badge/Mac-M4%20Pro%20·%2024%20GB-lightgrey?logo=apple)
![Engine](https://img.shields.io/badge/LM%20Studio-0.4.29%20·%20llama.cpp%20Metal-6a4ce2)
![Models](https://img.shields.io/badge/models-Qwen3.8--27B%20·%20Qwen3.5--9B-257de0)
![Requests](https://img.shields.io/badge/logged%20requests-3%2C700%2B-orange)

[TL;DR](#tldr) · [Which model?](#which-model-for-which-job) · [27B vs 9B](#27b-vs-9b-in-numbers) · [Token caps](#what-the-token-cap-was-hiding) · [Speed findings](#what-decides-speed) · [Checklist](#checklist-get-full-speed-on-your-mac) · [Methods](#methods) · [Reproduce](#reproduce) · [🇷🇺 Русская версия](README.ru.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero_power_dark.png">
  <img alt="Qwen3.8-27B on a 24 GB M4 Pro: about 9 tokens/s on battery in Low Power Mode, 20 on battery in High Power, 24 plugged in" src="assets/hero_power_light.png">
</picture>

</div>

## TL;DR

- **For everyday work on a 24 GB Mac, run the 9B.** It generates **2× faster** (39 vs 20 tokens/s), reads prompts **3.4× faster**, handles **128k** context (the 27B stops at 48k) and uses **2.7× less energy** per token. On math, Russian, instructions and hard questions with thinking, it is as accurate as the 27B within what these samples can tell apart.
- **For code, run the 27B.** HumanEval 97% vs 82% is the clearest accuracy gap in the study (p = 0.012). The 27B is also ahead on hard knowledge questions answered without thinking (MMLU-Pro 54% vs 46%, p = 0.029).
- **With thinking on, the 9B's speed advantage disappears.** It reasons 2–3× longer, so a hard question takes a median **102 s on the 9B and 40 s on the 27B**.
- **Short token caps were hiding real accuracy.** Our first run counted truncated answers as wrong. Re-running every truncated answer with a larger cap raised the 9B on MMLU-Pro with thinking from **47% to 73%** and closed the "27B is much better at reasoning" gap. [Details below.](#what-the-token-cap-was-hiding)
- **The biggest speed factor is not memory but the power mode.** On battery in Low Power Mode the same 27B runs at 9 tokens/s instead of 24.

Every number links back to raw JSON lines in [`results/`](results). The full analysis, with 27 charts, every statistical test and a plain-language interpretation after each section, is in [`analysis.ipynb`](analysis.ipynb).

## Which model for which job

Same Mac, same scripts, same questions (seed 42), same token caps. Only the model changes. "27B / 9B" is the share of correct answers on the same questions.

| Job | Pick | Why |
|---|---|---|
| Chat, explanations, writing in Russian | **9B** | no measurable accuracy gap (MMLU-ru 63% / 59%, Russian instructions 90% / 88%); 2× faster |
| School math, short solutions | **9B** | GSM8K 95% / 94%, MGSM English 95% / 95%, MGSM Russian 91% / 89%; 2× faster |
| Hard knowledge questions, no thinking | **27B** | MMLU-Pro 54% / 46% (p = 0.029), MMLU 78% / 73% |
| Hard problems with thinking | **27B** if you wait for the answer, **9B** if tokens/s matter | accuracy is close (MMLU-Pro 77% / 73%, GSM8K 97% / 83%, both n.s.), but the 9B thinks much longer: median 102 s vs 40 s per MMLU-Pro answer |
| Code | **27B** | HumanEval 97% / 82% (p = 0.012), the clearest gap |
| Agents with tools (multi-step) | **9B** for speed, **27B** for reliability | 27B made no mistake on the second tool turn (100% / 78%, n = 18, p = 0.13); first agent turn with a 14k prompt: 2.1 min vs 35 s |
| Long documents (over 40k tokens) | **9B** | the 27B doesn't load above 48k context on 24 GB; the 9B works at 128k |
| On battery | **9B**, plugged in if you can | Low Power Mode halves speed; the 9B uses a third of the energy per token |

## 27B vs 9B in numbers

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/models_dark.png">
  <img alt="Qwen3.8-27B vs Qwen3.5-9B: generation 18 vs 39 tokens/s, prompt processing 117 vs 410 tokens/s, 5.1 vs 1.9 joules per token; accuracy on 11 subsets, 27B significantly ahead on HumanEval and MMLU-Pro" src="assets/models_light.png">
</picture>

| | Qwen3.8-27B `UD-IQ4_XS` (14.35 GB) | Qwen3.5-9B `Q4_K_M` (5.68 GB) |
|---|---|---|
| Generation, plugged in | 19.8 tokens/s with MTP, 14.3 without | **39.1** tokens/s (no MTP head in this GGUF) |
| Prompt processing (2k-token prompt) | 121 tokens/s | **415** tokens/s |
| Wait for the first word of an agent turn (14k prompt) | 2.1 min | **35 s** |
| Largest working context (`lms load --parallel 1`) | 48k (a 41k-token prompt in 7 min) | **128k** (a 109k-token prompt in 7.9 min) |
| Energy per generated token (whole Mac) | 5.1 J with MTP, 6.0 J without | **1.9 J** |
| Free RAM during runs (minimum) | 4%, swap up to 18.8 GB | 22%, swap up to 9.8 GB |
| Median time per hard question with thinking (MMLU-Pro) | **40 s** | 102 s |
| Accuracy on paired questions | **ahead in 13 of 15 subsets**, significant in 2 | ahead in 1 (structured JSON), 1 tie |

**Why the 9B is 2× faster.** Generation on Apple Silicon is limited by memory bandwidth: every token reads the whole model. 273 GB/s ÷ 14.35 GB gives a ceiling of ~19 tokens/s for the 27B; ÷ 5.68 GB gives ~48 for the 9B. Both reach about 80% of their ceiling, so the speed ratio is simply the file-size ratio. MTP (multi-token prediction) lets the 27B guess a few tokens ahead and gains +5.4 tokens/s, but can't close a 2.5× gap in size.

**How sure are we about accuracy?**
- On questions without thinking where the two models disagreed, the 27B was right **109 times** and the 9B **59 times** (13 subsets pooled, exact McNemar p = 0.0001). The 27B is ahead in 13 of 15 subsets. So it is more accurate *on average*, by a few points.
- Per subset, only two gaps are significant before correction: **HumanEval** (97% vs 82%, p = 0.012) and **MMLU-Pro without thinking** (54% vs 46%, p = 0.029). After Holm correction for 15 subsets none survives (minimum p = 0.18). The subsets are small (13–250 questions), so gaps under ~10 points are within noise.
- **Russian costs both models a few points.** On the same 150 MGSM problems: 27B 95% English / 91% Russian (p = 0.15), 9B 95% / 89% (p = 0.039). The direction repeats on MMLU (27B 78% / 63%, 9B 73% / 59%, different questions). The bigger model doesn't close the language gap.

## What the token cap was hiding

The first run used fixed answer limits: 700–800 tokens without thinking, 3,500–4,000 with thinking. An answer that hit the limit was cut and **counted as wrong**. The 9B reasons longer, so it was cut more often: 20% of GSM8K and **47%** of MMLU-Pro answers with thinking. That made the 27B look much better at reasoning than it is.

**The fix** ([`bench6.py`](bench6.py)): every truncated answer was asked again with a larger cap (8,192 tokens without thinking, 16,384 with thinking). A new answer was **accepted only if it was again longer than the old cap**. Short answers to that question were already counted in the first run, so this keeps the estimate unbiased (rejection sampling from the "long answer" case). Up to 3–4 tries per question. A question where no long answer came up in 3 tries stays *unresolved*. All 71 truncated answers of both models were processed. The original results are kept as a separate configuration.

| Subset | 27B: old cap → large cap | 9B: old cap → large cap |
|---|---|---|
| MMLU-Pro with thinking | 73% → **77%** (77–80%) | 47% → **73%** (73–80%) |
| GSM8K with thinking | 97% (nothing cut) | 77% → **83%** (83–97%) |
| GSM8K without thinking | 91% → **95%** (95–97%) | 91% → **94%** (94–95%) |
| MGSM English | 89% → **95%** (95–97%) | 91% → **95%** |
| MGSM Russian | 85% → **91%** (91–94%) | 85% → **89%** (89–91%) |
| HumanEval | 97% → 97% | 83% → 82% (82–83%) |

**Bold** is the cautious estimate used everywhere in this README: unresolved answers count as wrong. In brackets, the range up to "all unresolved answers are right".

**What changed:**
- The cap understated both models by 4–9 points on math and by **26 points** for the 9B on MMLU-Pro with thinking.
- Two conclusions flipped from "27B is better" to "no measurable difference": **GSM8K with thinking** and **MMLU-Pro with thinking**.
- Part of the English/Russian gap was the cap too: Russian answers are longer and were cut more often.
- **How the verdict is checked:** for each subset the winner is computed twice, once with every unresolved answer favouring the 27B and once favouring the 9B. A verdict is reported only if both agree; otherwise the subset is marked "unclear". No subset ended up unclear.

## What decides speed

1. **Power mode beats everything else.** Qwen3.8-27B generation: **9.2 → 20.1 → 24.1 tokens/s** (battery Low Power → battery High Power → plugged in, High Power). Prompt processing: **49 → 98 → 115 tokens/s**. Check `pmset -g batt` and `pmset -g custom` before you benchmark anything.
2. **Swap from the model file doesn't slow generation.** A naive regression says page-ins hurt. Compare requests *within the same test* (block fixed effects, n = 863) and the effect is gone: p = 0.42. Heavy swapping by *other* apps costs about 0.5 token/s per 100 MB/s. Close big apps, but don't expect miracles.
3. **A dense 27B is usable on 24 GB.** It runs at ~80% of the memory-bandwidth ceiling. MTP speculative decoding adds **+5.4 tokens/s** and cuts energy per token by 16%; draft length 3–4 is best.
4. **LM Studio can silently change your context length.** When a load runs out of GPU memory, LM Studio still reports "model loaded". The next request respawns the model at the default **8192** context and succeeds, so a "64k" test actually ran at 8k. [`audit_loads.py`](audit_loads.py) checks every row against LM Studio's server log; 12 rows were caught and excluded. After changing context, check `lms ps`.
5. **The Python SDK and `lms load` are not the same load.** SDK loads get 4 parallel slots, `lms load --parallel 1` gets one. On the 27B the single-slot load generates **11% faster** (20.3 vs 18.2 tokens/s, p = 0.006) and fits more context: **48k** vs 32k. On the 9B there's no speed difference.
6. **Prompt caching saves agents.** A 7.9k-token system prompt takes ~70 s cold and **~0.5 s** when it's reused unchanged. Keep agent prompts stable and append-only.
7. **Everything on the GPU.** Any layer offloaded to the CPU slows generation; flash attention on; KV cache `q8_0` gives more context at no speed cost.
8. **It gets hot, but it doesn't throttle.** The GPU reaches 99–101 °C during long prompts. macOS never raised a thermal warning, and 20 long answers in a row kept the same speed (trend −0.01 tokens/s per answer, p = 0.63).
9. **Temperature 0 is reproducible.** Answers matched byte for byte across repeats, with and without MTP.

## Checklist: get full speed on your Mac

- [ ] **Plug in, or set Energy Mode to High Power** (System Settings → Battery). Low Power Mode roughly halves tokens/s.
- [ ] **Load with `lms load <model> -c 32768 --gpu max --parallel 1`** (plus `--speculative-draft-mtp` for MTP models). SDK loads use 4 slots.
- [ ] **After changing context, verify it with `lms ps`.** An out-of-memory load can silently fall back to 8192 tokens.
- [ ] **Keep the system prompt stable** so the prefix cache hits. Changing anything near the top makes the model re-read everything.
- [ ] **Turn thinking off for simple tasks, and give it a big token budget when you need it.** A cut-off chain of thought is a wrong answer: use 16k+ tokens for hard problems.
- [ ] **Measure prompt processing, not only generation.** Agents send 10–20k tokens per turn; at ~120 tokens/s that's two minutes before the first word on a 27B.
- [ ] **Leave flash attention on.** Without it the 27B ran out of GPU memory at 32k context.

## Methods

### What is measured

Twenty-three hypotheses about *why* speed and quality are what they are: memory and swap, GPU wired limit, model architecture, quant format, MTP, thinking, prompt cache, KV cache type, batch size, heat, power, token caps. Each one has a test, a data file and a verdict: [`HYPOTHESES.md`](HYPOTHESES.md). Things found along the way: [`FINDINGS.md`](FINDINGS.md). Other people's numbers we compare against: [`SOURCES.md`](SOURCES.md).

| Suite | Script | What it measures |
|---|---|---|
| First pass | [`bench.py`](bench.py) | generation with/without MTP, prefill 1.5k–11k tokens, 5 tool calls, thinking |
| Extended | [`bench2.py`](bench2.py) | repeatability, answer length, prefill 0.5k–16k, prefix cache, 20 tool-calling scenarios × 3, 8 real tasks, thinking vs accuracy, load variants (mmap vs RAM, context, KV q8), flash attention, batch size |
| Other people's claims | [`bench3.py`](bench3.py) | MTP vs prefill, MTP draft length, prompt reuse, KV f16 vs q8, batch, context, CPU offload, 20 long answers in a row (heat) |
| Standard benchmarks | [`bench4.py`](bench4.py) | llama-bench method (pp512/pp2048/tg128/tg512), determinism, GSM8K, MMLU, MMLU-Pro, MMLU in Russian (Global-MMLU), IFEval-style instructions in Russian, HumanEval pass@1, needle in a haystack up to 24k, structured output, multi-turn tools, two parallel requests |
| Energy and language | [`bench5.py`](bench5.py) | watts, temperature and fan via [macmon](https://github.com/vladkens/macmon) (no sudo), joules per token; MGSM, 150 problems in English and Russian |
| Token-cap re-run | [`bench6.py`](bench6.py) | every answer that hit the cap, asked again with a larger cap (rejection sampling); gentle mode with cool-down pauses |
| Context limits | [`ctx_boundary_cli.py`](ctx_boundary_cli.py), [`slots_test.py`](slots_test.py) | the largest context that loads *and* answers an 85%-full prompt; SDK vs CLI load |
| Second model | [`run_9b.py`](run_9b.py) | the same suite on Qwen3.5-9B with every script unchanged |
| Load audit | [`audit_loads.py`](audit_loads.py) | matches every row to the context LM Studio actually served |
| Flight recorder | [`blackbox.py`](blackbox.py) | temperatures, watts, memory and swap every 10 s, with an optional emergency unload at 102 °C |

Every request is one JSON line: time to first token, generation and prompt speed, page-ins and swap during the request, GPU utilisation, free RAM, power source and mode, temperature, and the model's answer.

### Statistics

- **Speed:** mean with t-based 95% CI; Welch and Mann–Whitney tests, bootstrap differences and Cohen's d; ABBA ordering for load variants; regression with block fixed effects and HC3 errors for memory pressure.
- **Accuracy:** Wilson intervals; exact McNemar on paired answers (same question, two models or two settings); Holm correction across subsets; unresolved re-run answers bounded both ways (see above).
- **Exclusions:** rows that overlap background activity ([`results/interference_log.jsonl`](results/interference_log.jsonl)) or a misreported load ([`results/load_audit.csv`](results/load_audit.csv), [`results/exclusions.jsonl`](results/exclusions.jsonl)) are dropped from speed comparisons. Accuracy doesn't depend on background load, so quality uses every valid load.
- **Equal conditions:** both models ran the same scripts, prompts, samples (seed 42), caps and load path; speed comparisons use plugged-in, High Power runs only.

### The notebook

[`analysis.ipynb`](analysis.ipynb) is generated by [`build_notebook.py`](build_notebook.py). Every number and every sentence of interpretation is computed from raw data by [`nb_summary.py`](nb_summary.py), so text and charts can't drift apart. It goes in this order: the main answer and a dashboard → environment → speed (decode, prefill, MTP, prompt cache, engine settings) → memory and swap → power and heat → tools and agents → quality (both models, same questions) → token-cap re-run → hypotheses table → limitations → recommendations.

## Setup

| | |
|---|---|
| Mac | MacBook Pro 14", Apple M4 Pro: 14 CPU cores, 20 GPU cores, Metal 4 |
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
caffeinate -is uv run -q --with lmstudio python bench6.py --deadline 23:00   # re-run answers that hit the token cap
```

```bash
python3 build_notebook.py
uv run --with jupyter --with pandas --with matplotlib --with scipy --with statsmodels \
  jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
uv run --with matplotlib --with pandas --with scipy python make_readme_charts.py   # the two README charts
```

- Prompt-processing tests use a long Russian document as filler (`docs/HARNESS_PLAN.md`, two folders up). It's a private planning note and isn't included; put any long text there.
- The scripts stop themselves if free RAM drops below 3%, swap exceeds 30 GB, free disk drops below 25 GB, or the battery falls below 15%. `bench6.py` is gentler: it pauses when the GPU is above 85 °C until it cools to 65 °C, and rests after every answer.

## Repository layout

```
bench*.py, memtest.py        measurements
run_9b.py                    the same suite on the second model
audit_loads.py               load audit against LM Studio's server log
blackbox.py                  flight recorder: temperature, memory, emergency unload
nb_helpers.py, nb_summary.py, nb_story.py, build_notebook.py   data, statistics, interpretation text, notebook build
analysis.ipynb               the analysis notebook
analyze.py, plots.py, make_readme_charts.py   Markdown summary and charts
data/                        subsets of GSM8K, MMLU, MMLU-Pro, Global-MMLU (ru), HumanEval, MGSM
results/                     raw Qwen3.8-27B measurements (JSONL) and summaries
  qwen3.5-9b/                the same measurements for Qwen3.5-9B
  bench6_cap.jsonl           token-cap re-run (27B; the 9B's is in qwen3.5-9b/)
  preliminary/               the very first manual runs
  battery_lowpower/          runs on battery in Low Power Mode (archive)
  power_switch/              runs around the power-mode switch
assets/                      README charts
```

## Add your Mac

Different chip, more memory, MLX instead of GGUF? **[Open a "Mac results" issue](../../issues/new?template=mac-results.yml)** with your numbers. The form asks for exactly what's needed to compare runs fairly: chip, GPU cores, memory, power mode, engine and model file. Results will be collected into a community table here.

## Roadmap

- [x] Qwen3.8-27B: speed, memory, power, MTP, prompt cache, tools, quality subsets
- [x] Qwen3.5-9B on the same suite: does a small model that fits comfortably beat a big one that swaps?
- [x] Energy per token without sudo (macmon), MGSM English vs Russian
- [x] Re-run of every answer that hit the token cap, with larger caps
- [ ] MoE models with few active parameters (LFM2.5-24B-A2B, Gemma 4 26B-A4B)
- [ ] MLX vs GGUF on the same model, other quants
- [ ] A raised GPU wired-memory limit (`sudo`) for longer 27B context
- [ ] GPQA and an end-to-end agent run (OpenClaw)
- [ ] Community results table

## Limitations

- One machine, one quant per model.
- Benchmark subsets are small (13–250 questions): good for comparing two models on the same questions, not equal to official full-set scores. Gaps under ~10 points are not distinguishable.
- IFEval-ru is our own set of checkable instructions in the IFEval style, not the official set.
- Re-run answers were capped at 8,192 tokens without thinking and 16,384 with thinking (not unlimited), to bound continuous GPU load; one 9B MGSM answer hit even the 8,192 cap and counts as wrong.
- Energy tests are short (3 answers and 2 prompts per configuration) and use macmon system watts, not a wall meter: orders of magnitude, not exact percentages.
- The power-mode comparison uses runs from different times of day; the controlled model comparison does not.
- Official model-card scores use full precision and full sets, so they are only partly comparable (notebook section 15).

## Citation

If this helps your work, cite it via [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

Code: [MIT](LICENSE). Data subsets in `data/` come from open datasets with their own licences: GSM8K (MIT), MMLU (MIT), MMLU-Pro (MIT), Global-MMLU (Apache-2.0), HumanEval (MIT), MGSM (CC BY-SA 4.0).
