# Two local language models on a 24 GB MacBook Pro M4 Pro

A study of the speed, limits and quality of Qwen3.8-27B and Qwen3.5-9B in LM Studio (llama.cpp, Metal).

[Русский](README.ru.md) · **Full paper:** [`analysis_en.ipynb`](analysis_en.ipynb) (English),
[`analysis_ru.ipynb`](analysis_ru.ipynb) (Russian)

## Abstract

I compared two models of one family, Qwen3.8-27B (a {{size27}} GB file) and Qwen3.5-9B (a {{size9}} GB file), both
4-bit quantized. Both ran on the same MacBook Pro M4 Pro with 24 GB of unified memory, with the same scripts and on
the same questions. The goal was to understand what decides the speed of a local model on such a laptop, and how
much accuracy is lost by moving to a smaller model. The data comprise {{n_total}} requests to the models, plus
{{n_bench6}} repeated requests made while re-checking answers cut by the length cap.

1. Decode speed of both models is bound by memory bandwidth. Without MTP they use {{share27}} and {{share9}} of the
   theoretical ceiling. As a result, 9B decodes {{r_dec}}× faster, processes prompts {{r_pp}}× faster and uses
   {{r_j}}× less energy per token.
2. The memory shortage of 27B does not slow decoding, but it limits the context to {{ctx27}}k tokens (at least
   {{ctx9}}k for 9B).
3. On the same questions 27B is more accurate in {{lead27}} of {{q_nsets}} sets, and the pooled difference is
   significant ({{pool_p}}). For individual sets the difference is visible only in code and in hard questions
   without thinking.
4. Low Power Mode cuts speed by {{pw_ratio}}×. These data come from a pilot run and are analyzed separately. All
   other results were measured on mains power in High Power mode.

## Main results

![Figure 1. Decode speed and the memory-bandwidth ceiling](assets/en/speed.png)

**Table 1.** Speed, memory and energy. All measurements on mains power, High Power mode.

| Measure | Qwen3.8-27B | Qwen3.5-9B | Paper section |
|---|---|---|---|
| Decode, tok/s | {{dec27}} with MTP, {{dec27p}} without MTP | {{dec9}} | 5.1 |
| Theoretical decode ceiling (273 GB/s ÷ file size) | {{ceil27}} | {{ceil9}} | 3.6 |
| Share of the ceiling without MTP | {{share27}} | {{share9}} | 5.1 |
| Prefill, tok/s (2k tokens) | {{pp27}} | {{pp9}} | 5.4 |
| Time to first token for a 14k-token prompt | {{tt14k27}} s | {{tt14k9}} s | 5.4 |
| Largest working context | {{ctx27}}k | at least {{ctx9}}k | 5.8 |
| Energy per answer token, whole Mac | {{j27}} J | {{j9}} J | 5.9 |
| Free memory during work, minimum | {{free_min27}}% | {{free_min9}}% | 5.2 |

![Figure 11. Accuracy on the same items](assets/en/quality.png)

**Table 2.** Accuracy on the same items, exact McNemar test. For sets where answers were cut by the length cap,
the accuracy after the re-check (lower bound).

| Set | Items | Qwen3.8-27B | Qwen3.5-9B | p |
|---|---|---|---|---|
| GSM8K, math | {{q_gsm_off_n}} | {{q_gsm_off_27}} | {{q_gsm_off_9}} | {{q_gsm_off_p}} |
| GSM8K with thinking | {{q_gsm_on_n}} | {{q_gsm_on_27}} | {{q_gsm_on_9}} | {{q_gsm_on_p}} |
| MGSM, English | {{q_mgsm_en_n}} | {{q_mgsm_en_27}} | {{q_mgsm_en_9}} | {{q_mgsm_en_p}} |
| MGSM, Russian | {{q_mgsm_ru_n}} | {{q_mgsm_ru_27}} | {{q_mgsm_ru_9}} | {{q_mgsm_ru_p}} |
| MMLU, knowledge | {{q_mmlu_n}} | {{q_mmlu_27}} | {{q_mmlu_9}} | {{q_mmlu_p}} |
| MMLU in Russian | {{q_mmlu_ru_n}} | {{q_mmlu_ru_27}} | {{q_mmlu_ru_9}} | {{q_mmlu_ru_p}} |
| MMLU-Pro, thinking off | {{q_pro_off_n}} | {{q_pro_off_27}} | {{q_pro_off_9}} | {{q_pro_off_p}} |
| MMLU-Pro with thinking | {{q_pro_on_n}} | {{q_pro_on_27}} | {{q_pro_on_9}} | {{q_pro_on_p}} |
| HumanEval, code | {{q_he_n}} | {{q_he_27}} | {{q_he_9}} | {{q_he_p}} |
| Russian instructions | {{q_ife_n}} | {{q_ife_27}} | {{q_ife_9}} | {{q_ife_p}} |
| Tools, second turn | {{q_mt_n}} | {{q_mt_27}} | {{q_mt_9}} | {{q_mt_p}} |

After Holm correction for {{q_nsets}} sets no single difference is significant (smallest {{q_min_holm}}), because
the sets are small. Pooled over all sets, only 27B was correct in {{pool27}} item pairs and only 9B in {{pool9}}
({{pool_p}}).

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
| H4–H6 | MTP speeds up decoding ({{mtp_chg}}), slightly slows prefill ({{mtp_pp_chg}}), draft length matters | supported |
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
| Chat, explanations, texts in Russian | 9B | no significant accuracy difference, {{r_dec}}× faster |
| School math | 9B | GSM8K {{q_gsm_off_27}} / {{q_gsm_off_9}} |
| Code | 27B | HumanEval {{q_he_27}} / {{q_he_9}} |
| Hard questions, tasks with thinking | 27B | MMLU-Pro {{q_pro_off_27}} / {{q_pro_off_9}}; with thinking 27B answers faster ({{w_pro_th27}} s vs {{w_pro_th9}} s) |
| Multi-step agent with tools | 27B | second turn {{mt27}} vs {{mt9}} |
| Long documents, over 40k tokens | 9B | 27B is limited to {{ctx27}}k |
| Working on battery | 9B | {{r_j}}× less energy per token |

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
