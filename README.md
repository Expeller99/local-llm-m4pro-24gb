# Two local language models on a 24 GB MacBook Pro M4 Pro

A study of the speed, limits and quality of Qwen3.8-27B and Qwen3.5-9B in LM Studio (llama.cpp, Metal).

[Русский](README.ru.md) · **Full paper:** [`analysis_en.ipynb`](analysis_en.ipynb) (English),
[`analysis_ru.ipynb`](analysis_ru.ipynb) (Russian)

## Abstract

I compared two models of one family, Qwen3.8-27B (a 14.35 GB file) and Qwen3.5-9B (a 5.68 GB file), both
4-bit quantized. Both ran on the same MacBook Pro M4 Pro with 24 GB of unified memory, with the same scripts and on
the same questions. The goal was to understand what decides the speed of a local model on such a laptop, and how
much accuracy is lost by moving to a smaller model. The data comprise 3 525 requests to the models, plus
215 repeated requests made while re-checking answers cut by the length cap.

1. Decode speed of both models is bound by memory bandwidth. Without MTP they use 75% and 81% of the
   theoretical ceiling. As a result, 9B decodes 2.0× faster, processes prompts 3.4× faster and uses
   2.7× less energy per token.
2. The memory shortage of 27B does not slow decoding, but it limits the context to 48k tokens (at least
   128k for 9B).
3. On the same questions 27B is more accurate in 13 of 15 sets, and the pooled difference is
   significant (p < 0.001). For individual sets the difference is visible only in code and in hard questions
   without thinking.
4. Low Power Mode cuts speed by 2.1×. These data come from a pilot run and are analyzed separately. All
   other results were measured on mains power in High Power mode.

## Main results

![Figure 1. Decode speed and the memory-bandwidth ceiling](assets/en/speed.png)

**Table 1.** Speed, memory and energy. All measurements on mains power, High Power mode.

| Measure | Qwen3.8-27B | Qwen3.5-9B | Paper section |
|---|---|---|---|
| Decode, tok/s | 19.8 with MTP, 14.3 without MTP | 39.1 | 5.1 |
| Theoretical decode ceiling (273 GB/s ÷ file size) | 19.0 | 48.1 | 3.6 |
| Share of the ceiling without MTP | 75% | 81% | 5.1 |
| Prefill, tok/s (2k tokens) | 121 | 415 | 5.4 |
| Time to first token for a 14k-token prompt | 123 s | 35 s | 5.4 |
| Largest working context | 48k | at least 128k | 5.8 |
| Energy per answer token, whole Mac | 5.09 J | 1.89 J | 5.9 |
| Free memory during work, minimum | 4% | 22% | 5.2 |

![Figure 11. Accuracy on the same items](assets/en/quality.png)

**Table 2.** Accuracy on the same items, exact McNemar test. For sets where answers were cut by the length cap,
the accuracy after the re-check (lower bound).

| Set | Items | Qwen3.8-27B | Qwen3.5-9B | p |
|---|---|---|---|---|
| GSM8K, math | 150 | 95% | 94% | p = 1.00 |
| GSM8K with thinking | 30 | 97% | 83% | p = 0.12 |
| MGSM, English | 150 | 95% | 95% | p = 1.00 |
| MGSM, Russian | 150 | 91% | 89% | p = 0.55 |
| MMLU, knowledge | 250 | 78% | 73% | p = 0.16 |
| MMLU in Russian | 150 | 63% | 59% | p = 0.43 |
| MMLU-Pro, thinking off | 150 | 54% | 46% | p = 0.029 |
| MMLU-Pro with thinking | 30 | 77% | 73% | p = 1.00 |
| HumanEval, code | 60 | 97% | 82% | p = 0.012 |
| Russian instructions | 40 | 90% | 88% | p = 1.00 |
| Tools, second turn | 18 | 100% | 78% | p = 0.12 |

After Holm correction for 15 sets no single difference is significant (smallest p = 0.18), because
the sets are small. Pooled over all sets, only 27B was correct in 109 item pairs and only 9B in 59
(p < 0.001).

## Study design

The study ran in stages; each stage answered a question raised by the previous one. Details are in Section 3 of
the paper.

| Stage | What I did | Why |
|---|---|---|
| 0. Pilot | first measurements of 27B; it turned out the Mac was on battery in Low Power Mode | data moved to a separate Section 6, not part of the main analysis |
| 1. Speed and settings | decode, prefill, memory, MTP, cache, KV cache, batch size, CPU offload, context (27B) | what limits speed and which settings affect it |
| 2. Quality | GSM8K, MMLU, MMLU-ru, MMLU-Pro, HumanEval, IFEval-ru, NIAH, tools, JSON (27B) | what the speed costs in accuracy |
| 3. Second model | stages 1–2 on 9B with the same scripts | a paired comparison of the models |
| 4. Energy and language | power via macmon; the same MGSM problems in English and Russian | energy per token; the language gap on the same problems |
| 5. Cap re-check | re-run of answers cut by the length cap, with a rejection-sampling rule | remove the accuracy bias caused by the cap |

Statistics: 95% confidence intervals (t for means, Wilson for proportions), Welch's t-test and bootstrap for
settings, the exact McNemar test for models on the same items, Holm correction, and a regression with block fixed
effects for the effect of memory.

## Hypotheses

| No. | Hypothesis | Result |
|---|---|---|
| H1 | Decode is bound by memory bandwidth | supported |
| H2 | Paging weights in from disk slows 27B decoding | rejected |
| H3 | Prefill is compute-bound; time to first token is linear | supported |
| H4–H6 | MTP speeds up decoding (+42%), slightly slows prefill (−4.7%), draft length matters | supported |
| H7 | The prompt cache does not work for the hybrid architecture | rejected |
| H8–H10 | KV cache q8, batch size and disabling flash attention affect speed | rejected |
| H11 | Measurement order biases the comparison | rejected |
| H12 | Under sustained load the Mac overheats and slows down | rejected |
| H13 | Thinking multiplies answer time | supported |
| H14 | Simple tool calls are reliable | supported |
| H15 | 27B is more accurate than 9B | supported overall, not significant for individual sets |
| H16 | Accuracy is lower in Russian than in English | partly supported |
| H17 | The original length cap understates accuracy | supported |
| H18 | Low Power Mode reduces speed | supported |

## Practical recommendations

| Task | Model | Basis |
|---|---|---|
| Chat, explanations, texts in Russian | 9B | no significant accuracy difference, 2.0× faster |
| School math | 9B | GSM8K 95% / 94% |
| Code | 27B | HumanEval 97% / 82% |
| Hard questions, tasks with thinking | 27B | MMLU-Pro 54% / 46%; with thinking 27B answers faster (40 s vs 102 s) |
| Multi-step agent with tools | 27B | second turn 18/18 vs 14/18 |
| Long documents, over 40k tokens | 9B | 27B is limited to 48k |
| Working on battery | 9B | 2.7× less energy per token |

Load settings: `lms load <model> -c 32768 --gpu max --parallel 1` (for 27B also `--speculative-draft-mtp`), all
layers on the GPU, flash attention on. Work on mains power or with Low Power Mode off.

## Limitations

One machine and one quantization per model; benchmark subsets of 13–250 items; model order not randomized (27B
always first); IFEval-ru, tools and JSON are my own sets modeled on published ones; energy measured on short
series. Details are in Section 8 of the paper.

## Repository layout

| Path | Contents |
|---|---|
| `analysis_en.ipynb`, `analysis_ru.ipynb` | the paper: text, tables, figures, all computations |
| `bench/` | measurement scripts; `bench/run_all.sh` runs the whole experiment in order |
| `analysis/` | statistics, paper texts and the notebook build |
| `data/` | benchmark subsets (seed 42) and official model scores |
| `results/` | raw data: one JSON line per request to a model |

To reproduce: `bench/run_all.sh` (needs LM Studio and both models). To rebuild the paper from the existing data:

```bash
uv run --with pandas --with matplotlib --with scipy --with statsmodels --with ipython --with jupyter python analysis/build_paper.py --execute
```

## Citation

Ustamchuk A. Two local language models on a 24 GB MacBook Pro M4 Pro: speed, limits and quality. 2026.
<https://github.com/Expeller99/local-llm-m4pro-24gb>

## License

MIT. Benchmark subsets are distributed under their original licenses.
