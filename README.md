# What Fits in 24 GB: Speed, Limits and Accuracy of Local Language Models on Apple M4 Pro

Multi-token prediction, prompt caching and a paired statistical evaluation of Qwen3.8-27B and Qwen3.5-9B in LM Studio
(llama.cpp, Metal): a reproducible study with open data, code and practical recommendations.

[Русский](README.ru.md) · **Full text of the study:** [`analysis_en.ipynb`](analysis_en.ipynb) (English),
[`analysis_ru.ipynb`](analysis_ru.ipynb) (Russian) · **Literature review:**
[`literature/review_en.md`](literature/review_en.md) · **Model table:**
[`analysis_models_en.ipynb`](analysis_models_en.ipynb)

## Scientific contribution

Results that disagree with published work or extend it. The full argument is at the start of the paper
([`analysis_en.ipynb`](analysis_en.ipynb), section "Scientific contribution"); the review of 63 publications is in
[`literature/review_en.md`](literature/review_en.md).

| Question | Published before | Result of this study |
|---|---|---|
| Does speculative decoding speed up decoding on Apple Silicon | no: on M2 Pro and M3 Ultra every method slowed 4-bit models of about 4B by 8.9–69.8% (Yemets et al., 2026, [arXiv:2610.31479](https://arxiv.org/abs/2610.31479)) | yes, if the model is large: MTP speeds up the 27B by +42% (14.2 → 20.1 tok/s); the gain grows with the cost of a model step |
| Does the prefix cache work in llama.cpp, including hybrid models | no: llama.cpp does not reuse a prefix (Rajesh et al., 2025, [arXiv:2511.05502](https://arxiv.org/abs/2511.05502)); bug reports llama.cpp #22384 and LM Studio #1818 | it works: a repeated 11 000-token prompt takes the 27B 0.16 s instead of 91.6 s |
| Does a shortage of RAM slow decoding | yes, if weights are read from storage for every token (Alizadeh et al., 2024, ACL, [arXiv:2312.11514](https://arxiv.org/abs/2312.11514)) | no: with 4% memory free, page-ins are not significant (p = 0.26); memory limits the context (48k against 128k) |
| How much worse do models solve problems in Russian | MGSM, PaLM-540B: 48.4% in Russian against 62.4% in English, 14 pp (Shi et al., 2023, ICLR, [arXiv:2210.03057](https://arxiv.org/abs/2210.03057)) | 4.0 pp for the 27B and 5.3 pp for the 9B on the same problems, paired |
| Does speculative decoding change the answer | not in theory (Leviathan et al., 2023, ICML); cloud models are not reproducible at T = 0 (Atil et al., 2024, [arXiv:2408.04667](https://arxiv.org/abs/2408.04667)) | answers with and without MTP are byte-identical, repeats at T = 0 are the same |
| Energy of speculative decoding on a laptop | measured only on server GPUs (Samsi et al., 2023; Luccioni et al., 2024) | MTP lowers the 27B's energy per token from 6.05 to 5.09 J; the 9B uses 1.89 J |
| Overthinking | described for reasoning models on simple tasks (Chen et al., 2025, ICML, [arXiv:2412.21187](https://arxiv.org/abs/2412.21187)) | the 9B with thinking answers more slowly than the 27B: 102 s against 40 s, despite twice the speed |
| Statistics in performance measurements | means or percentiles without hypothesis tests [A5, A9, A10, A12] | speed, memory, energy and accuracy on the same items, with intervals, paired tests, the Holm correction and a power analysis |
| The answer-length cap in thinking mode | understates accuracy (DeepSeek-AI, 2025, Nature; Chen et al., 2025) | re-run of cut answers and estimation by two bounds |

## Abstract

The study answers a practical question: which local language model to use on a laptop with 24 GB of unified memory,
with which settings and for which tasks. Two models of the same family, Qwen3.8-27B (14.35 GB file) and
Qwen3.5-9B (5.68 GB file), both 4-bit quantized, are compared on the same MacBook Pro M4 Pro, with the same
scripts and on the same questions: 3 525 requests to the models and 215 repeated requests when
rechecking answers truncated by the length cap.

**Practical recommendations.**

- **Text, explanations, correspondence in Russian, grade-school math, long documents: Qwen3.5-9B.** It generates
  2.0× faster, reads the prompt 3.4× faster, holds a context of at least 128k tokens (48k for
  27B), uses 2.7× less energy, and on these tasks its accuracy is not statistically different from that of 27B.
- **Code, hard questions, multi-step agents with tools, tasks with step-by-step reasoning: Qwen3.8-27B with MTP.**
  HumanEval 97% versus 82%, second turn of tool use 18/18 versus 14/18; with thinking, 27B even
  answers faster (40 s versus 102 s), because 9B reasons much longer. The cost: 19.8 tok/s,
  about 2.1 min until the agent's first answer with a 14k-token prompt, and almost all memory occupied.
- **Settings:** `lms load <model> -c 32768 --gpu max --parallel 1`, plus `--speculative-draft-mtp` for 27B; all layers
  on the GPU, flash attention on; do not change the beginning of the agent's system prompt, so that the cache works;
  work on mains power, since Low Power Mode slows the model down by a factor of 2.1.

**Main scientific results.**

1. Decode speed of both models is limited by memory bandwidth: without MTP they reach 75% and 81% of
   the theoretical ceiling, and the ratio of their speeds is close to the ratio of file sizes.
2. The RAM shortage of 27B does not slow decode but limits the context.
3. MTP speeds up 27B by +42% without changing the answer; the prompt cache works for the hybrid architecture.
4. On the same questions, 27B is more accurate in 13 of 15 sets; pooled, the difference is
   significant (p < 0.001); for individual sets only in code and in hard questions without thinking, and only without
   a correction for multiple comparisons.
5. Low Power Mode reduces speed by a factor of 2.1. These data come from a pilot run and are analyzed
   separately; all other results were measured on mains power in High Power mode.

**Novelty.** The mechanisms (decode bound by memory, prefill bound by compute) are known from the literature. The study
disagrees with published results on four points and extends them on five more (the "Scientific contribution" table above).

## Main results

![Figure 1. Decode speed and the memory-bandwidth ceiling](assets/en/speed.png)

**Table 1.** Speed, memory and energy. All measurements on mains power, High Power mode.

| Measure | Qwen3.8-27B | Qwen3.5-9B | Paper section |
|---|---|---|---|
| Decode, tok/s | 19.8 with MTP, 14.3 without MTP | 39.1 | 5.1 |
| Theoretical decode ceiling (273 GB/s ÷ file size) | 19.0 | 48.1 | 3.6 |
| Share of the ceiling without MTP | 75% | 81% | 5.1 |
| Prefill, tok/s (2k tokens) | 121 | 415 | 5.4 |
| Time to first token with a 14k-token prompt | 123 s | 35 s | 5.4 |
| Largest working context | 48k | at least 128k | 5.8 |
| Energy per answer token, whole Mac | 5.09 J | 1.89 J | 5.9 |
| Free memory during operation, minimum | 4% | 22% | 5.2 |

![Figure 11. Accuracy on the same questions](assets/en/quality.png)

**Table 2.** Accuracy on the same questions, exact McNemar test. For sets where answers were truncated by the length
cap, accuracy after the recheck (lower bound).

| Set | Questions | Qwen3.8-27B | Qwen3.5-9B | p |
|---|---|---|---|---|
| GSM8K, math | 150 | 95% | 94% | p = 1.00 |
| GSM8K with thinking | 30 | 97% | 83% | p = 0.12 |
| MGSM, English | 150 | 95% | 95% | p = 1.00 |
| MGSM, Russian | 150 | 91% | 89% | p = 0.55 |
| MMLU, knowledge | 250 | 78% | 73% | p = 0.16 |
| MMLU in Russian | 150 | 63% | 59% | p = 0.43 |
| MMLU-Pro without thinking | 150 | 54% | 46% | p = 0.029 |
| MMLU-Pro with thinking | 30 | 77% | 73% | p = 1.00 |
| HumanEval, code | 60 | 97% | 82% | p = 0.012 |
| Instructions in Russian | 40 | 90% | 88% | p = 1.00 |
| Tools, second turn | 18 | 100% | 78% | p = 0.12 |

After Holm correction for 15 sets, no individual difference is significant (smallest p = 0.18): the
sets are small. Pooled over all sets, only 27B answered correctly in 109 question pairs and only 9B in
59 (p < 0.001).

## Study design

The study was carried out in stages; each subsequent stage answered a question raised by the previous one. Details are
in Section 3 of the paper.

| Stage | Content | Purpose |
|---|---|---|
| 0. Pilot | first measurements of 27B; it turned out that the Mac was running on battery in Low Power Mode | data moved to a separate Section 6 and not included in the main analysis |
| 1. Speed and settings | decode, prefill, memory, MTP, cache, KV cache, batch size, CPU offload, context (27B) | what limits speed and which settings affect it |
| 2. Quality | GSM8K, MMLU, MMLU-ru, MMLU-Pro, HumanEval, IFEval-ru, NIAH, tools, JSON (27B) | what the speed costs in accuracy |
| 3. Second model | stages 1–2 on 9B with the same scripts | paired comparison of the models |
| 4. Energy and language | power via macmon; the same MGSM problems in English and Russian | energy per token; the language difference on the same problems |
| 5. Cap check | rerun of answers truncated by the length cap, with a rejection-sampling rule | remove the underestimation of accuracy caused by the cap |

Statistics: 95% confidence intervals (t for means, Wilson for proportions), Welch's t-test and bootstrap for settings,
the exact McNemar test for models on the same questions, Holm correction, and a regression with block fixed effects
for the effect of memory.

## Hypotheses

| No. | Hypothesis | Conclusion |
|---|---|---|
| H1 | Decode is limited by memory bandwidth | confirmed |
| H2 | Paging in weights from disk slows down 27B decode | refuted |
| H3 | Prefill is compute-bound, time to first token is linear | confirmed |
| H4–H6 | MTP speeds up decode (+42%), slightly slows prefill (−4.7%), draft length matters | confirmed |
| H7 | The prompt cache does not work for the hybrid architecture | refuted |
| H8–H10 | A q8 KV cache, batch size and disabling flash attention affect speed | refuted |
| H11 | Measurement order distorts the comparison | refuted |
| H12 | Under sustained load the Mac overheats and slows down | refuted |
| H13 | Thinking multiplies response time | confirmed |
| H14 | Simple tool calls are reliable | confirmed |
| H15 | 27B is more accurate than 9B | confirmed overall, not significant for individual sets |
| H16 | Accuracy is lower in Russian than in English | partially confirmed |
| H17 | The original length cap underestimates accuracy | confirmed |
| H18 | Low Power Mode reduces speed | confirmed |

## Practical recommendations

| Task | Model | Rationale |
|---|---|---|
| Chat, explanations, texts in Russian | 9B | accuracy without a significant difference, 2.0× faster |
| Grade-school math | 9B | GSM8K 95% / 94% |
| Code | 27B | HumanEval 97% / 82% |
| Hard questions, tasks with thinking | 27B | MMLU-Pro 54% / 46%; with thinking 27B answers faster (40 s versus 102 s) |
| Agent with tools, several steps | 27B | second turn 18/18 versus 14/18 |
| Long documents, over 40k tokens | 9B | 27B is limited to 48k |
| Working on battery | 9B | 2.7× less energy per token |

Loading settings: `lms load <model> -c 32768 --gpu max --parallel 1` (plus `--speculative-draft-mtp` for 27B), all
layers on the GPU, flash attention on. Work on mains power or with Low Power Mode off.

## Limitations

One machine and one quant per model; benchmark subsamples of 13–250 questions; model order not randomized (27B always
first); IFEval-ru, tools and JSON are custom sets modeled on published ones; energy measured in short series. Details
are in Section 8 of the paper; directions for further work are in Section 10.

## Research programme

1. **Mechanisms and method** on two models of one family: this study.
2. **Models of different families and architectures** (dense, MoE, hybrid) with the same test suite on the same
   computer: how well the models themselves work. A model is added with one entry in `bench/models.toml`, compared in
   [`analysis_models_en.ipynb`](analysis_models_en.ipynb), and speed is normalised to text characters.
3. **Models inside an agent environment (harness):** fundamentally different models solve multi-step tool tasks on the
   same computer; share of solved tasks, time and energy per task, typical failures.

## Repository structure

| Path | Contents |
|---|---|
| `analysis_en.ipynb`, `analysis_ru.ipynb` | the paper: text, tables, figures, all computations |
| `analysis_models_en.ipynb`, `analysis_models_ru.ipynb` | the table of every model with data: speed, accuracy, ranks with confidence intervals |
| `literature/` | literature review (63 publications) in English and Russian |
| `bench/` | measurement scripts; `bench/models.toml` lists the models, `bench/suite.py` runs the suite on one model, `bench/run_all.sh --paper` reruns this study |
| `analysis/` | statistics, paper texts and the notebook build; `analysis/models.py` takes the model list from the registry |
| `data/` | benchmark subsamples (seed 42) and official model results |
| `results/` | raw data: one JSON line per model request |

To reproduce: `bench/run_all.sh --paper` (requires LM Studio and both models). To add a new model: an entry in
`bench/models.toml`, then `bench/suite.py <model key>`; the model then appears in the model table
(`analysis/build_paper.py --target models --execute`). To rebuild the paper from the existing data:

```bash
uv run --with pandas --with matplotlib --with scipy --with statsmodels --with ipython --with jupyter python analysis/build_paper.py --execute
```

## Citation

Ustamchuk A. What Fits in 24 GB: Speed, Limits and Accuracy of Local Language Models on Apple M4 Pro. 2026.
<https://github.com/Expeller99/local-llm-m4pro-24gb>

## License

MIT. Benchmark subsamples are distributed under the terms of their original licenses.
