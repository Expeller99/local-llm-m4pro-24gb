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
| Does speculative decoding speed up decoding on Apple Silicon | no: on M2 Pro and M3 Ultra every method slowed 4-bit models of about 4B by 8.9–69.8% (Yemets et al., 2026, [arXiv:2610.31479](https://arxiv.org/abs/2610.31479)) | yes, if the model is large: MTP speeds up the 27B by {{mtp_chg}} ({{mtp_off}} → {{mtp_on}} tok/s); the gain grows with the cost of a model step |
| Does the prefix cache work in llama.cpp, including hybrid models | no: llama.cpp does not reuse a prefix (Rajesh et al., 2025, [arXiv:2511.05502](https://arxiv.org/abs/2511.05502)); bug reports llama.cpp #22384 and LM Studio #1818 | it works: a repeated {{pfx_tok}}-token prompt takes the 27B {{pfx_id27}} s instead of {{pfx_cold27}} s |
| Does a shortage of RAM slow decoding | yes, if weights are read from storage for every token (Alizadeh et al., 2024, ACL, [arXiv:2312.11514](https://arxiv.org/abs/2312.11514)) | no: with {{free_min27}}% memory free, page-ins are not significant ({{fe_pagein_p}}); memory limits the context ({{ctx27}}k against {{ctx9}}k) |
| How much worse do models solve problems in Russian | MGSM, PaLM-540B: 48.4% in Russian against 62.4% in English, 14 pp (Shi et al., 2023, ICLR, [arXiv:2210.03057](https://arxiv.org/abs/2210.03057)) | {{ru_gap27}} pp for the 27B and {{ru_gap9}} pp for the 9B on the same problems, paired |
| Does speculative decoding change the answer | not in theory (Leviathan et al., 2023, ICML); cloud models are not reproducible at T = 0 (Atil et al., 2024, [arXiv:2408.04667](https://arxiv.org/abs/2408.04667)) | answers with and without MTP are byte-identical, repeats at T = 0 are the same |
| Energy of speculative decoding on a laptop | measured only on server GPUs (Samsi et al., 2023; Luccioni et al., 2024) | MTP lowers the 27B's energy per token from {{j27p}} to {{j27}} J; the 9B uses {{j9}} J |
| Overthinking | described for reasoning models on simple tasks (Chen et al., 2025, ICML, [arXiv:2412.21187](https://arxiv.org/abs/2412.21187)) | the 9B with thinking answers more slowly than the 27B: {{w_pro_th9}} s against {{w_pro_th27}} s, despite twice the speed |
| Statistics in performance measurements | means or percentiles without hypothesis tests [A5, A9, A10, A12] | speed, memory, energy and accuracy on the same items, with intervals, paired tests, the Holm correction and a power analysis |
| The answer-length cap in thinking mode | understates accuracy (DeepSeek-AI, 2025, Nature; Chen et al., 2025) | re-run of cut answers and estimation by two bounds |

## Abstract

The study answers a practical question: which local language model to use on a laptop with 24 GB of unified memory,
with which settings and for which tasks. Two models of the same family, Qwen3.8-27B ({{size27}} GB file) and
Qwen3.5-9B ({{size9}} GB file), both 4-bit quantized, are compared on the same MacBook Pro M4 Pro, with the same
scripts and on the same questions: {{n_total}} requests to the models and {{n_bench6}} repeated requests when
rechecking answers truncated by the length cap.

**Practical recommendations.**

- **Text, explanations, correspondence in Russian, grade-school math, long documents: Qwen3.5-9B.** It generates
  {{r_dec}}× faster, reads the prompt {{r_pp}}× faster, holds a context of at least {{ctx9}}k tokens ({{ctx27}}k for
  27B), uses {{r_j}}× less energy, and on these tasks its accuracy is not statistically different from that of 27B.
- **Code, hard questions, multi-step agents with tools, tasks with step-by-step reasoning: Qwen3.8-27B with MTP.**
  HumanEval {{q_he_27}} versus {{q_he_9}}, second turn of tool use {{mt27}} versus {{mt9}}; with thinking, 27B even
  answers faster ({{w_pro_th27}} s versus {{w_pro_th9}} s), because 9B reasons much longer. The cost: {{dec27}} tok/s,
  about {{tt14k27_min}} min until the agent's first answer with a 14k-token prompt, and almost all memory occupied.
- **Settings:** `lms load <model> -c 32768 --gpu max --parallel 1`, plus `--speculative-draft-mtp` for 27B; all layers
  on the GPU, flash attention on; do not change the beginning of the agent's system prompt, so that the cache works;
  work on mains power, since Low Power Mode slows the model down by a factor of {{pw_ratio}}.

**Main scientific results.**

1. Decode speed of both models is limited by memory bandwidth: without MTP they reach {{share27}} and {{share9}} of
   the theoretical ceiling, and the ratio of their speeds is close to the ratio of file sizes.
2. The RAM shortage of 27B does not slow decode but limits the context.
3. MTP speeds up 27B by {{mtp_chg}} without changing the answer; the prompt cache works for the hybrid architecture.
4. On the same questions, 27B is more accurate in {{lead27}} of {{q_nsets}} sets; pooled, the difference is
   significant ({{pool_p}}); for individual sets only in code and in hard questions without thinking, and only without
   a correction for multiple comparisons.
5. Low Power Mode reduces speed by a factor of {{pw_ratio}}. These data come from a pilot run and are analyzed
   separately; all other results were measured on mains power in High Power mode.

**Novelty.** The mechanisms (decode bound by memory, prefill bound by compute) are known from the literature. The study
disagrees with published results on four points and extends them on five more (the "Scientific contribution" table above).

## Main results

![Figure 1. Decode speed and the memory-bandwidth ceiling](assets/en/speed.png)

**Table 1.** Speed, memory and energy. All measurements on mains power, High Power mode.

| Measure | Qwen3.8-27B | Qwen3.5-9B | Paper section |
|---|---|---|---|
| Decode, tok/s | {{dec27}} with MTP, {{dec27p}} without MTP | {{dec9}} | 5.1 |
| Theoretical decode ceiling (273 GB/s ÷ file size) | {{ceil27}} | {{ceil9}} | 3.6 |
| Share of the ceiling without MTP | {{share27}} | {{share9}} | 5.1 |
| Prefill, tok/s (2k tokens) | {{pp27}} | {{pp9}} | 5.4 |
| Time to first token with a 14k-token prompt | {{tt14k27}} s | {{tt14k9}} s | 5.4 |
| Largest working context | {{ctx27}}k | at least {{ctx9}}k | 5.8 |
| Energy per answer token, whole Mac | {{j27}} J | {{j9}} J | 5.9 |
| Free memory during operation, minimum | {{free_min27}}% | {{free_min9}}% | 5.2 |

![Figure 11. Accuracy on the same questions](assets/en/quality.png)

**Table 2.** Accuracy on the same questions, exact McNemar test. For sets where answers were truncated by the length
cap, accuracy after the recheck (lower bound).

| Set | Questions | Qwen3.8-27B | Qwen3.5-9B | p |
|---|---|---|---|---|
| GSM8K, math | {{q_gsm_off_n}} | {{q_gsm_off_27}} | {{q_gsm_off_9}} | {{q_gsm_off_p}} |
| GSM8K with thinking | {{q_gsm_on_n}} | {{q_gsm_on_27}} | {{q_gsm_on_9}} | {{q_gsm_on_p}} |
| MGSM, English | {{q_mgsm_en_n}} | {{q_mgsm_en_27}} | {{q_mgsm_en_9}} | {{q_mgsm_en_p}} |
| MGSM, Russian | {{q_mgsm_ru_n}} | {{q_mgsm_ru_27}} | {{q_mgsm_ru_9}} | {{q_mgsm_ru_p}} |
| MMLU, knowledge | {{q_mmlu_n}} | {{q_mmlu_27}} | {{q_mmlu_9}} | {{q_mmlu_p}} |
| MMLU in Russian | {{q_mmlu_ru_n}} | {{q_mmlu_ru_27}} | {{q_mmlu_ru_9}} | {{q_mmlu_ru_p}} |
| MMLU-Pro without thinking | {{q_pro_off_n}} | {{q_pro_off_27}} | {{q_pro_off_9}} | {{q_pro_off_p}} |
| MMLU-Pro with thinking | {{q_pro_on_n}} | {{q_pro_on_27}} | {{q_pro_on_9}} | {{q_pro_on_p}} |
| HumanEval, code | {{q_he_n}} | {{q_he_27}} | {{q_he_9}} | {{q_he_p}} |
| Instructions in Russian | {{q_ife_n}} | {{q_ife_27}} | {{q_ife_9}} | {{q_ife_p}} |
| Tools, second turn | {{q_mt_n}} | {{q_mt_27}} | {{q_mt_9}} | {{q_mt_p}} |

After Holm correction for {{q_nsets}} sets, no individual difference is significant (smallest {{q_min_holm}}): the
sets are small. Pooled over all sets, only 27B answered correctly in {{pool27}} question pairs and only 9B in
{{pool9}} ({{pool_p}}).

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
| H4–H6 | MTP speeds up decode ({{mtp_chg}}), slightly slows prefill ({{mtp_pp_chg}}), draft length matters | confirmed |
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
| Chat, explanations, texts in Russian | 9B | accuracy without a significant difference, {{r_dec}}× faster |
| Grade-school math | 9B | GSM8K {{q_gsm_off_27}} / {{q_gsm_off_9}} |
| Code | 27B | HumanEval {{q_he_27}} / {{q_he_9}} |
| Hard questions, tasks with thinking | 27B | MMLU-Pro {{q_pro_off_27}} / {{q_pro_off_9}}; with thinking 27B answers faster ({{w_pro_th27}} s versus {{w_pro_th9}} s) |
| Agent with tools, several steps | 27B | second turn {{mt27}} versus {{mt9}} |
| Long documents, over 40k tokens | 9B | 27B is limited to {{ctx27}}k |
| Working on battery | 9B | {{r_j}}× less energy per token |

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
