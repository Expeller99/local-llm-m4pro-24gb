# What Fits in 24 GB: Speed, Limits and Accuracy of Local Language Models on Apple M4 Pro

**Multi-token prediction, prompt caching and a paired statistical evaluation of Qwen3.8-27B and Qwen3.5-9B in LM Studio (llama.cpp, Metal)**

Andrey Ustamchuk · December 2026 · data, code and notebook: <https://github.com/Expeller99/what-fits-in-24gb>

## Scientific contribution: what the study adds to published results

The results below either disagree with published data or extend them. Mechanisms the study only confirms are not
counted as new: single-request decoding is bound by memory bandwidth and prompt processing by compute (Pope et al.,
2023 [A1]; Yuan et al., 2024 [A3]); a larger 4-bit model is more accurate than a smaller one (Jin et al., 2024 [B6];
Li et al., 2024 [B7]). They are discussed in Section 7.2. The numbers come from this study's data; annotations of every
cited publication are in the literature review ([`literature/review_en.md`](literature/review_en.md)).

**Disagreements with published results**

1. **Speculative decoding on Apple Silicon speeds up decoding when the target model is large enough.**
   Yemets et al. (2026, NeurIPS Workshop on On-Device Intelligence; [arXiv:2610.31479](https://arxiv.org/abs/2610.31479))
   [A12] obtained no speed-up from any speculation method on M2 Pro and M3 Ultra: with a 4-bit target model of about
   4B, decode speed fell by 8.9–69.8%. In this study the built-in MTP head speeds up decoding of a 4-bit 27B model on
   M4 Pro by {{mtp_chg}} ({{mtp_off}} → {{mtp_on}} tok/s, {{mtp_p}}). The disagreement is consistent with the authors' own
   cost model: the gain from speculation grows with the cost of a target-model step, and a 27B step is several times
   costlier than a 4B one. The conclusion of [A12] that speculation does not pay off on Apple Silicon therefore applies
   to small models. The gain stays below server estimates for MTP: 2.7–3.0× in Gloeckle et al. (2024, ICML;
   [arXiv:2404.19737](https://arxiv.org/abs/2404.19737)) [C2] and 1.8× for DeepSeek-V3 (DeepSeek-AI, 2024 [C3]).
2. **The prefix cache works for a hybrid model with recurrent state in llama.cpp.** Rajesh et al. (2025;
   [arXiv:2511.05502](https://arxiv.org/abs/2511.05502)) [A10] report that llama.cpp does not reuse a prefix across
   requests and degrades on long context; bug reports (llama.cpp #22384, LM Studio #1818) describe the cache as broken
   specifically for hybrid models, whose Gated DeltaNet layer state cannot be rolled back to the middle of a prompt.
   In this study a repeated request with the same {{pfx_tok}}-token prompt is processed by the 27B in {{pfx_id27}} s
   instead of {{pfx_cold27}} s, a new question about the same document in {{pfx_new27}} s, and a {{long27}}k-token
   document is read at {{long27_tps}} tok/s. The result agrees with [A12], where prefix reuse cut response time by
   33–57%. The conclusion of [A10] about llama.cpp thus depends on the engine version and wrapper and does not carry
   over to LM Studio 0.4.29.
3. **A shortage of RAM does not slow decoding as long as the weights in use stay in memory.** Alizadeh et al. (2024,
   ACL; [arXiv:2312.11514](https://arxiv.org/abs/2312.11514)) [A4] consider a setting in which the weights do not fit
   in memory and are read from flash for every token, so speed is set by the storage. Here the 27B takes almost all
   the memory ({{free_min27}}% free at the worst moment), yet page-ins from disk are not significant in a regression
   with test fixed effects ({{fe_pagein_p}}), and a copy of the weights in RAM is not faster than mmap. The memory
   shortage shows elsewhere: it limits the context ({{ctx27}}k tokens for the 27B against {{ctx9}}k for the 9B).
4. **The gap between English and Russian in current 4-bit models is about a third of that in 2022 models.**
   Shi et al. (2023, ICLR; [arXiv:2210.03057](https://arxiv.org/abs/2210.03057)) [E2] obtained 48.4% in Russian
   against 62.4% in English on MGSM for PaLM-540B with reasoning in the task language (a 14 pp gap). On the same
   problems, paired, the gap here is {{ru_gap27}} pp for the 27B ({{ru_p27}}) and {{ru_gap9}} pp for the 9B
   ({{ru_p9}}). The larger gap of the smaller model agrees in direction with Marchisio et al. (2024, Findings of
   EMNLP; [arXiv:2407.03211](https://arxiv.org/abs/2407.03211)) [B11], where quantization hurt non-English languages more.

**Extensions of published results**

5. **Speculative decoding does not change the answer of a quantized model in practice.** Leviathan et al. (2023,
   ICML; [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) [C1] proved that speculative sampling preserves the
   output distribution, and Atil et al. (2024; [arXiv:2408.04667](https://arxiv.org/abs/2408.04667)) [D7] showed that
   at temperature 0 cloud models do not reproduce their answers (accuracy varies by up to 15% between runs). This study
   tests both claims for a 4-bit model on Metal: at temperature 0 repeats give the same answer, and the answers with
   and without MTP are byte-identical (Section 5.5). MTP therefore speeds up without affecting quality, and results
   obtained with it are reproducible.
6. **MTP lowers the energy per token on a laptop.** Samsi et al. (2023, IEEE HPEC) [D9] and Luccioni et al. (2024,
   ACM FAccT; [arXiv:2311.16863](https://arxiv.org/abs/2311.16863)) [D10] measured inference energy on server GPUs and
   showed that it grows with model size; the literature reviewed has no measurements of the energy of speculative
   decoding on a laptop. Here MTP lowers the whole computer's energy per answer token of the 27B from {{j27p}} to
   {{j27}} J, and the 9B uses {{j9}} J, {{r_j}} times less than the 27B with MTP.
7. **A smaller model in thinking mode can answer more slowly than a larger one.** Chen et al. (2025, ICML;
   [arXiv:2412.21187](https://arxiv.org/abs/2412.21187)) [E12] described the "overthinking" of reasoning models on
   simple tasks. Here the same effect appears as a difference between models: on MMLU-Pro in thinking mode the 9B
   writes such long reasoning that its median answer time is {{w_pro_th9}} s against {{w_pro_th27}} s for the 27B,
   despite twice the decode speed. Speed in tokens per second thus does not predict answer time in thinking mode.
8. **Speed, memory, energy and accuracy are measured together, on the same items and with statistical inference.**
   Performance studies on mobile devices and Apple Silicon (Laskaridis et al., 2024, MobiCom [A5]; Benazir, Lin,
   2025 [A9]; Rajesh et al., 2025 [A10]; Yemets et al., 2026 [A12]) report means or percentiles without hypothesis
   tests, while studies of quantized-model accuracy [B6, B7] do not measure speed or energy. Here every quantity comes
   from one computer and the same items, with confidence intervals, paired McNemar tests, the Holm correction, an
   ABBA design and a power analysis, as recommended by Card et al. (2020, EMNLP) [D3] and Miller (2024;
   [arXiv:2411.00640](https://arxiv.org/abs/2411.00640)) [D4]. This separates stable differences from noise: overall
   the 27B is more accurate ({{pool27}} against {{pool9}} items solved by only one of the models, {{pool_p}}), yet no
   single set shows a significant difference after the correction.
9. **A method for answers cut by the length cap.** DeepSeek-AI (2025, Nature) [E11] and Chen et al. (2025) [E12]
   showed that reasoning length varies widely, so a fixed length cap systematically understates accuracy in thinking
   mode. The study proposes and applies a procedure: cut answers are re-asked with a large cap by rejection sampling,
   accuracy is estimated by two extreme bounds, and the claim "model A is more accurate" is accepted only if both
   bounds give it (Section 5.12).

## Abstract

**Objective.** The study answers a practical question: which local language model is worth using on a laptop with 24
GB of unified memory as a working assistant and agent, with which settings and for which tasks. To this end, two
models of the same family, Qwen3.8-27B ({{size27}} GB file) and Qwen3.5-9B ({{size9}} GB file), both 4-bit quantized,
are compared on the same MacBook Pro M4 Pro, with the same scripts and on the same questions. In total, {{n_total}}
requests were sent to the models, plus {{n_bench6}} repeated requests when rechecking truncated answers.

**Practical recommendations for a computer with 24 GB of unified memory.**

1. **Everyday text work, explanations, correspondence in Russian, grade-school math, long documents: Qwen3.5-9B.**
   Reasons: (a) it generates {{r_dec}}× faster ({{dec9}} versus {{dec27}} tok/s), because decode speed is determined
   by the size of the model file; (b) it reads the prompt {{r_pp}}× faster, and the first answer to a long prompt
   arrives after {{tt14k9}} s instead of {{tt14k27}} s; (c) on these tasks its accuracy is not statistically different
   from that of 27B (GSM8K {{q_gsm_off_9}} versus {{q_gsm_off_27}}, instructions in Russian {{q_ife_9}} versus
   {{q_ife_27}}); (d) it holds a context of at least {{ctx9}}k tokens versus {{ctx27}}k for 27B; (e) it uses {{r_j}}×
   less energy per token and leaves a noticeable part of memory free for other programs (median {{free_med9}}% versus
   {{free_med27}}% for 27B).
2. **Code, hard questions without step-by-step reasoning, multi-step agents with tools: Qwen3.8-27B with MTP.**
   Reasons: HumanEval {{q_he_27}} versus {{q_he_9}} ({{q_he_p}}), MMLU-Pro {{q_pro_off_27}} versus {{q_pro_off_9}}
   ({{q_pro_off_p}}), second turn of tool use {{mt27}} versus {{mt9}}. The cost of this choice: {{dec27}} tok/s, about
   {{tt14k27_min}} min of waiting for the agent's first answer with a 14k-token system prompt, a context of no more
   than {{ctx27}}k tokens and almost fully occupied memory ({{free_min27}}% free at the worst moment).
3. **Tasks where the model reasons step by step (thinking mode): 27B.** 9B writes such long reasoning that it answers
   more slowly than 27B (median {{w_pro_th9}} s versus {{w_pro_th27}} s on MMLU-Pro), despite twice the decode speed.
4. **Settings for both models:** `lms load <model> -c 32768 --gpu max --parallel 1`, plus `--speculative-draft-mtp`
   with a draft length of 3–4 for 27B; all layers on the GPU; flash attention on; a q8 KV cache if a long context is
   needed; do not change the beginning of the agent's system prompt between turns, so that the prompt cache works;
   work on mains power or with Low Power Mode off, since it reduces speed by a factor of {{pw_ratio}}.
5. **What does not speed things up:** a copy of the weights in RAM instead of mmap, a different batch size, a q8 KV
   cache (it saves memory, not time). Offloading part of the layers to the CPU and the parallel slots created by
   default by the LM Studio SDK slow decode down.

**Main scientific results.**

1. Decode speed of both models is limited by memory bandwidth, not by compute: without MTP they reach {{share27}} and
   {{share9}} of the theoretical ceiling, and the ratio of their speeds ({{r_dec_plain}}) is close to the ratio of
   file sizes ({{r_size}}). Prefill, by contrast, is compute-bound.
2. The RAM shortage of 27B does not slow decode: page-ins of weights from disk are not significant in a within-test
   regression ({{fe_pagein_p}}), and a copy of the weights in RAM is not faster than mmap. Memory limits something
   else: the usable context length.
3. MTP speeds up 27B decode by {{mtp_chg}} without changing the answer; the prompt cache works for the hybrid
   architecture, contrary to known bug reports.
4. On the same questions, 27B is more accurate in {{lead27}} of {{q_nsets}} sets; pooled, the difference is
   significant (only 27B correct in {{pool27}} pairs, only 9B in {{pool9}}, {{pool_p}}), but after correction for
   multiple comparisons no individual difference is significant. Russian lags behind English by
   {{ru_gap27}}–{{ru_gap9}} percentage points.
5. Low Power Mode on battery reduces decode speed by a factor of {{pw_ratio}}. These data come from a pilot run and
   are analyzed separately (Section 6); all other results were obtained on mains power in High Power mode.

**Novelty.** The study disagrees with published results on four points (speculative decoding on Apple Silicon, the
prefix cache of a hybrid model in llama.cpp, the effect of a memory shortage, the language gap) and extends them on five
more; each point, with the specific publications, is given in the section "Scientific contribution" before the abstract.

## Structure of the paper

The section "Scientific contribution" at the start of the document sets the main results against specific
publications. Section 1 describes the problem, the literature review, the relevance and the research programme. Section 2 states the questions and
hypotheses. Section 3 describes materials and methods: hardware, models, study stages, benchmarks, metrics and
statistics. Section 4 describes the collected data. Section 5 contains the results in the order of the research
questions, and Section 6 is devoted to the power mode. Then follow the discussion (Section 7), limitations (8),
conclusions (9), directions for further work (10) and the appendices. The full literature review is in a separate
document [`literature/review_en.md`](literature/review_en.md).

Every table and every figure is computed from the raw data in the code cell directly above it. The numbers in the text
are filled in from the same data when the notebook is built (`analysis/values.py`), so the text and the tables do not
diverge.

## 1. Introduction

### 1.1 Problem statement

A local language model on a laptop is attractive because data do not leave the computer, no subscription is needed and
work does not depend on the network. The main constraint is memory. The MacBook Pro M4 Pro has 24 GB of unified memory
shared by the CPU and the GPU, and it has to hold the operating system, working programs, the model weights and the
context cache. Hence the research question: which pays off more on such a computer, a large model working at the limit
of memory or a model three times smaller but with headroom?

The answer depends on what exactly limits speed and accuracy, so the study begins with mechanisms. The starting model
is Qwen3.8-27B: a dense model with a hybrid architecture (Gated DeltaNet linear-attention layers alternate with
ordinary attention layers) and a built-in MTP (multi-token prediction) head that guesses several next tokens. Pilot
measurements showed 6–9 tokens per second, noticeably below a simple upper-bound estimate (Section 3.6). To find out
where the speed is lost (in the memory shortage, in the engine settings, in the architecture or in the operating
conditions), a series of experiments was designed, described in Section 3.3. During the pilot it turned out that the
Mac had been running on battery in Low Power Mode; after that, all main experiments were run only on mains power in
High Power mode, and the pilot data are analyzed separately (Section 6).

Once the limits of 27B had been established, a second model of the same family, Qwen3.5-9B, was added to the study. It
is {{r_size}}× smaller and fits into memory with headroom. The same set of scripts was run on it, so the comparison is
paired: the same prompts, questions and answer-length caps.

### 1.2 Literature review

The full review of 63 publications, each described in five blocks (question and hypotheses, design, technical
parameters, results, conclusions) and compared with the present work, is in a separate document
[`literature/review_en.md`](literature/review_en.md). Labels such as [A1] below refer to it. Here the foundations of
the study are summarized briefly.

**Inference performance.** Analytical models [A1–A3] show that when a single answer is generated (batch 1), the time
per token is determined by reading the weights from memory, while during prefill it is determined by the number of
operations. Measurements on phones [A5, A6], servers [A7] and Apple Silicon [A8–A12] confirm this; on the M4 Pro,
llama.cpp uses about 85% of memory bandwidth [A9]. Work [A4] shows that if the weights do not fit into memory and are
read from the SSD for every token, decode slows down by orders of magnitude. Hence hypotheses H1–H3.

**Decode acceleration and memory.** Speculative decoding [C1, C12] and its variants with additional model heads
[C2–C4] produce several tokens per read of the weights; the gain ranges from 1.1× to 3× depending on the share of
accepted tokens, but on Apple Silicon with small models speculation methods slowed things down [A12]. The prefix cache
[C6], a compact KV cache [C8] and flash attention [C7] save prefill time and memory but do not speed up decode. The
27B model under study is a hybrid of Gated DeltaNet and attention layers [C10, C11], for which bug reports described a
non-working prefix cache. Hence hypotheses H4–H10.

**Quantization and model size.** For a fixed memory budget, about 4 bits per weight is the optimal trade-off [B2]:
4-bit quantization barely reduces accuracy [B9, B14], and a large quantized model is usually more accurate than a
smaller one [B6, B7]. Losses are larger in non-English languages, in math, in long context and for small models
[B11–B13]. Hence hypotheses H15 and H16.

**Benchmarks.** The sets used are described in the original sources [E1–E6, E8–E10]. Simple sets are close to
saturation [E1], while differences between models show up in multi-turn tool calls [E9, E10], long context [E8] and
hard questions [E4]. Thinking mode raises accuracy at the cost of answer length [E11, E12], so a length cap can
understate the score (H13, H17).

**Methodology and energy.** For comparing models on the same questions, the exact McNemar test is recommended
[D1, D2]; sets of a few hundred questions cannot distinguish differences smaller than 5–10 percentage points
[D3, D4]; implementation details change the result [D6]; with a single request inference is deterministic, while batched
processing breaks determinism [D7, D8]. Energy per token grows with model size and answer length [D9–D12].

### 1.3 Scientific novelty and relevance

**Relevance.** Running language models on laptops with unified memory is spreading quickly because it keeps data on
the user's computer. Hybrid architectures with linear attention and built-in MTP appeared in 2025–2026 [C10, C11], and
there are practically no independent measurements of their performance on consumer hardware. Russian-language
evaluations of quantized models are few [B13, E7]. Finally, most performance studies report only mean values without
statistical testing [A5–A12, C1–C12], so practical recommendations based on them are hard to verify.

**Novelty.** The scientific contribution, with each result set against specific publications, is given at the start
of the document (the section "Scientific contribution"); it is discussed in detail in Section 7.2.

**Place of the study in the research programme.** This study is the first stage: mechanisms and method on two models
of one family. The second stage is a practical comparison of models of different families and architectures with the
same test suite on the same computer; the third is the behaviour of fundamentally different models inside an agent
environment (harness). The programme is described in Section 10.

The practical value of the work is that it provides verifiable rules for choosing a model and settings for a common
configuration (24 GB of unified memory) and explains the mechanisms through which these rules can be transferred to
other models and computers.

## 2. Research questions and hypotheses

**Questions.**

- **Q1.** What limits decode and prefill speed on this laptop?
- **Q2.** Which model loading settings actually affect speed and the usable context length?
- **Q3.** How accurate are both models on standard tasks (math, knowledge, code, instructions, tools), is there a
  difference between them, and is there a difference between English and Russian?
- **Q4.** How long does the user actually wait for an answer, including in the first turn of an agent with a long
  system prompt?
- **Q5.** How does the power mode affect all of this?

**Hypotheses.** Each hypothesis was formulated before the corresponding measurement. Some of them are based on
publications and on bug reports in llama.cpp and LM Studio (Section 1.2 and Appendix E). A hypothesis is considered
confirmed if the effect is statistically significant and in the predicted direction, and refuted if the effect is not
significant with adequate power or is in the opposite direction.

| No. | Hypothesis | How it is tested | Section |
|---|---|---|---|
| H1 | Decode speed is limited by memory bandwidth: all model weights are read for every token | comparison of measured speed with the ceiling $B/S$ | 5.1 |
| H2 | 27B does not have enough RAM: macOS evicts pages of the weights, and paging them back in from the SSD slows down decode | page-ins during a request; regression; weights via mmap versus a copy in RAM | 5.2 |
| H3 | Prefill is compute-bound: its speed does not depend on length, and time to first token grows linearly | prompts from 0.5 to 16k tokens | 5.4 |
| H4 | MTP speeds up 27B decode | the same requests with and without MTP | 5.5 |
| H5 | MTP slows down prefill | the same, prefill | 5.5 |
| H6 | MTP draft length affects speed | draft of 1, 2, 3, 4 tokens and a 0.75 threshold | 5.5 |
| H7 | The prompt cache does not work with the hybrid architecture (the DeltaNet state cannot be rolled back) | repeat of the same prompt and a new question about the same document | 5.6 |
| H8 | A q8 KV cache slows prefill by about 12% | f16 versus q8 at a 16k context | 5.7 |
| H9 | Batch size affects prefill speed | batch 256 versus 1024 | 5.7 |
| H10 | Flash attention can be turned off without loss | with and without it | 5.7 |
| H11 | The order of measurements (warm-up, swap growth) distorts the comparison of variants | ABBA order and a "round" factor in the analysis of variance | 5.7 |
| H12 | Under sustained load the Mac overheats and lowers its clock frequencies | 20 long answers in a row | 5.3 |
| H13 | Thinking mode multiplies response time | the same questions with and without thinking | 5.10 |
| H14 | Both models make simple tool calls reliably | 20 scenarios, 3 repeats each | 5.11 |
| H15 | 27B is more accurate than 9B | the same questions, paired test | 5.10 |
| H16 | The models solve tasks worse in Russian than in English | the same MGSM tasks in two languages | 5.10 |
| H17 | The original answer-length cap underestimates accuracy | rerun of truncated answers with a higher cap | 5.12 |
| H18 | Low Power Mode strongly reduces speed | the same task in different power modes | 6 |

In addition, the largest working context on 24 GB was measured (Section 5.8): this is not a hypothesis but a quantity
that matters for choosing a model.

**What was not tested and why.**
- A raised GPU memory limit (`sysctl iogpu.wired_limit_mb`): changing a system parameter requires administrator rights
  and goes beyond the "default settings" available to an ordinary user.
- The MLX engine instead of llama.cpp: the MLX version of 27B takes about 16 GB and, together with the context, does
  not fit into the memory available to the GPU.
- Other quantization formats and a 4B control model of the same architecture: these require separate model downloads
  and are left for further work (Section 10).
- Two hypotheses were dropped after checking the configuration. The image encoder (mmproj) is not loaded because it is
  not present in the model folder. The GPU is not the cut-down 16-core version: `system_profiler` shows 20 cores.

## 3. Materials and methods

### 3.1 Hardware and software

| Component | Value |
|---|---|
| Computer | MacBook Pro 14", Apple M4 Pro: 14 CPU cores, 20 GPU cores |
| Memory | 24 GB of unified memory, memory bandwidth $B = 273$ GB/s |
| OS | macOS (version and full configuration: Appendix D) |
| Engine | LM Studio 0.4.29, llama.cpp Metal runtime 2.84.0 |
| Model loading | `lms load <model> -c 32768 --gpu max --parallel 1`, plus `--speculative-draft-mtp` for 27B |
| Power measurement | macmon (sampled every 0.5 s): chip, GPU, memory and whole-Mac power, temperature, fan |
| Analysis | Python: pandas, SciPy, statsmodels, matplotlib |

Unified memory means that the CPU and the GPU use the same physical memory. This makes it possible to run models that
would not fit into the memory of a discrete GPU of the same class, but it also means that the model weights compete
for memory with the operating system and programs.

### 3.2 Models

| | Qwen3.8-27B | Qwen3.5-9B |
|---|---|---|
| Parameters | 27 billion, dense | 9 billion, dense |
| Architecture | hybrid: Gated DeltaNet + attention | the same |
| GGUF file | unsloth UD-IQ4_XS, {{size27}} GB | unsloth Q4_K_M, {{size9}} GB |
| MTP (token guessing) | yes, built-in head | not in this build |
| Theoretical decode ceiling $B/S$ | {{ceil27}} tok/s | {{ceil9}} tok/s |

A "dense" model uses all of its parameters for every token, unlike mixture-of-experts (MoE) models. Quantization to 4
bits reduces the file size roughly fourfold compared with 16-bit weights; UD-IQ4_XS and Q4_K_M are two variants of
such quantization in the GGUF format used in llama.cpp.

**Sampling parameters.** At each step the model chooses the next token from a probability distribution. The
temperature $T$ controls the randomness of this choice: at $T = 0$ the most probable token is always taken, and the
answer to the same request should repeat exactly; the higher $T$, the more varied the answers. The top-p and top-k
limits cut off unlikely tokens, and the presence penalty penalizes repetition. All tests used the parameters
recommended by the Qwen authors: without thinking $T = 0.7$, top-p 0.8, top-k 20, presence penalty 1.5; with thinking
$T = 1.0$, top-p 0.95. Temperature 0 was used only to test determinism (Section 5.5).

### 3.3 Study design

The study was carried out in six stages. The main stages (1–4) ran consecutively on December 3, 2026; stage 5 took
December 3–5. Each stage answers its own question and builds on the conclusions of the previous one.

| Stage | Time | Scripts | Model | Purpose |
|---|---|---|---|---|
| 0. Pilot | Dec 3, {{lp_from}}–{{lp_to}} | `bench.py`, part of `bench2.py` | 27B | first speed estimate; Low Power Mode discovered, data used only for Section 6 |
| 1. Speed and settings | Dec 3, 04:50–11:00 | `bench.py`, `bench2.py`, `bench3.py`, `slots_test.py`, `ctx_boundary_cli.py` | 27B | Q1, Q2: what limits speed, which settings work, what context fits |
| 2. Quality | Dec 3, 06:46–09:35 | `bench4.py` | 27B | Q3: accuracy on standard sets, determinism, llama-bench |
| 3. Second model | Dec 3, 11:04–14:29 | `run_9b.py` (runs the scripts of stages 1 and 2) | 9B | the same measurements on 9B for a paired comparison |
| 4. Energy and language | Dec 3, 14:30–17:07 | `bench5.py` | both | power and energy per token; MGSM in English and Russian |
| 5. Cap check | Dec 3–5 | `bench6.py` | both | rerun of answers truncated by the length cap (H17) |

The sequence of stages was determined by the results of the previous ones. The pilot showed low speed and led to
hypotheses H1 and H2 about the role of memory. In stage 1 they were tested together with the engine settings (H3–H12).
Once it became clear that speed is determined mainly by model size, the next question was the cost of this speed in
accuracy (stage 2), since the choice of model is determined by the balance between speed and accuracy. To keep the
comparison from being abstract, the same set of tests was run on a smaller model (stage 3). Energy and the language
comparison were added in stage 4: the Russian and English MMLU questions turned out to be different and did not allow
a paired comparison, so the MGSM set, in which the same problem exists in both languages, was needed. Finally, the
analysis of stages 2–4 showed that some answers had been truncated by the length cap; this could have distorted the
model comparison, so such answers were rechecked (stage 5).

Each script consists of **tests** (called blocks in the code): a test is a series of requests with a fixed prompt, cap
and number of repeats. In the results tables, tests are referred to by the descriptive names in the second column; in
the raw data they correspond to the `block` field.

| Test code | Name in tables | Script | What it measures | Repeats per model |
|---|---|---|---|---|
| `decode_repeat` | one task, 10 repeats | bench2 | decode on one and the same task (a lesson plan, ~300 tokens) | 10 |
| `decode_length` | different answer lengths | bench2 | decode with an answer cap of 128, 512, 1024 tokens | 9–10 |
| `prefill_sizes` | prompt length 0.5–16k | bench2 | prefill of a 0.5–16k-token prompt, 1-token answer | 16–32 |
| `llamabench` | llama-bench method | bench4 | the standard llama.cpp method: pp512, pp2048 (prefill of 512 and 2048 tokens), tg128, tg512 (decode of 128 and 512 tokens) | 36 |
| `memory` | weight loading: mmap / RAM | bench2 | weights via mmap versus a copy in RAM, 8–32k context, KV q8 | 40 |
| `mtp_prefill`, `mtp_tune` | MTP on / off; MTP draft length | bench3 | MTP on and off; draft length 1–4 | 24 and 40 (27B) |
| `prefix_reuse` | prompt cache | bench3 | first request, exact repeat, new question about the same document | 18 |
| `kv_quant`, `batch`, `engine`, `engine_fa_off`, `offload` | KV cache f16 / q8; batch size; flash attention; CPU offload | bench2/3 | loading settings (Section 5.7) | 20 each |
| `load_path` | loading: CLI / SDK | slots_test | loading from the command line (1 slot) versus the SDK (4 slots) | 24–40 |
| `ctx_boundary_cli` | context ceiling | ctx_boundary_cli | a document filling 85% of the window, window 36–128k | 20–22 |
| `sustained` | sustained load | bench3 | long answers in a row without pauses | 11–20 |
| `determinism` | determinism | bench4 | one request 5 times at $T = 0$, with and without MTP | 10 |
| `power` | energy | bench5 | power and energy per token | 6–12 |
| quality | set names | bench2, bench4, bench5 | the sets of Section 3.5 | Section 3.5 |

### 3.4 Measurement conditions

The speed of a local model depends not only on the model itself but also on the state of the computer. The conditions
that were controlled are listed below, together with the reasons why they matter for interpreting the results.

**Power mode.** In Low Power Mode macOS lowers GPU and memory frequencies, and these are what determine decode speed
(Section 5.1). Therefore the power state (`pmset -g batt`, `pmset -g custom`) is recorded in every data row, and the
main analysis (Sections 4–5) uses only requests made on mains power in High Power mode: {{n_main}} of {{n_total}}. The
pilot ({{lp_rows}} 27B requests, December 3, {{lp_from}}–{{lp_to}}) ran in other power modes, all of its tests were
repeated on mains power, and the pilot itself is used only in Section 6.

**No extraneous load during speed measurements.** Programs running alongside the model use the same memory and the
same bandwidth, so any background work lowers speed. Such load was present in two situations: from 04:42 to 04:55 the
9B model was being downloaded in parallel, and in several intervals data analysis was running during measurements.
These intervals are recorded in logs (`results/interference_log.jsonl`, `results/download_log.jsonl`), the requests
that fell into them are excluded from the speed analysis, and the corresponding tests were repeated. Background load
does not affect answer correctness, so such requests are kept for the quality analysis. For the reader this means that
the reported speeds refer to a computer without heavy background tasks; with a browser, a code build or video running
at the same time, speed will be lower.

**Checking the actual context.** If the GPU does not have enough memory for the requested context window, LM Studio
silently restarts the model with an 8192-token window, and the user receives no error message. Such a load distorts
measurements (a short window is faster) and is misleading in practice. The script `audit_loads.py` checks each load
against the LM Studio log; requests with a mismatched context and two known failures (`results/exclusions.jsonl`) are
excluded: {{n_excl}} requests. The practical conclusion for the user is to check the actual window with the `lms ps`
command.

**Excluding the prompt cache.** The engine stores prompts it has already read and does not read them again on a
repeat. If this were not taken into account, repeated requests would look almost instantaneous and would inflate
prefill speed. Therefore a random prefix `[run xxxx]` is added to each request, and the cache itself is studied
separately in the `prefix_reuse` test (Section 5.6).

**Order of variants.** If setting variants are measured one after another only once, the difference between them may
be caused not by the setting but by a change in the state of the computer over time (warm-up, swap growth). Therefore
variants were run in two rounds in the order A B C … C B A (the ABBA scheme): the mean time of measurement is the same
for all variants, and drift over time is separated from the effect of the variant (H11, Section 5.7).

### 3.5 Quality benchmarks

For each set a fixed random subsample was taken (seed 42). Both models answered the same questions with identical
prompts and answer-length caps, which allows paired statistical tests.

| Set | Source | What it tests | Questions | How an answer is scored | Answer cap, tokens |
|---|---|---|---|---|---|
| GSM8K | Cobbe et al., 2021 (`openai/gsm8k`) | multi-step grade-school math | 150; the first 30 also with thinking | final number matches | 700; 3500 |
| MGSM | Shi et al., 2022 (`juletxara/mgsm`) | the same GSM8K problems in professional translation; the English and Russian versions of the same problem are used | 150 × 2 languages | number matches | 700 |
| MMLU | Hendrycks et al., 2021 (`cais/mmlu`) | knowledge, 4-option multiple choice: macro- and microeconomics, math, computer science, history | 250 | answer letter | 5 |
| MMLU-ru | Global-MMLU, Singh et al., 2024 (`CohereLabs/Global-MMLU`, ru) | the same in Russian: economics and math | 150 | answer letter (Latin or Cyrillic) | 5 |
| MMLU-Pro | Wang et al., 2024 (`TIGER-Lab/MMLU-Pro`) | hard questions, 10 options: economics, math, computer science | 150; the first 30 also with thinking | answer letter | 8; 4000 |
| HumanEval | Chen et al., 2021 (`openai/openai_humaneval`) | writing a Python function from a description | 60 | the function passes the official tests (pass@1) | 800 |
| IFEval-ru | custom set modeled on IFEval (Zhou et al., 2023) | following verifiable instructions in Russian ("exactly 3 items", "no commas", etc.) | 20 × 2 repeats | programmatic check of each condition | 500 |
| NIAH ("needle in a haystack") | modeled on Kamradt, 2023 | find a fact (a code) hidden in a 2–24k-token document at a depth of 10/50/90% | 13 | exact code match | 20 |
| Tools, single call | BFCL-style scenarios (Patil et al.) | choose a tool, build valid JSON, fill in the arguments | 20 × 3 | name, valid JSON and required argument | 400 |
| Tools, second turn | custom | use the tool result or fix the arguments after an error | 18 | programmatic check | 400 |
| JSON from a transcript | custom | extract fields from a conversation transcript, with a JSON schema and in free text | 16 | all fields correct | 700 |
| Real tasks (auto-checked) | custom | four typical tasks of an economics teacher with an unambiguous answer: equilibrium price, percentage, elasticity, a list of action items from a meeting transcript in JSON | 4 × 2 repeats | regular expression on the final answer or JSON check | 900 |
| Reasoning tasks | custom | two economics problems requiring several steps: profit maximization by a firm and tax incidence | 2 × 5 (3 without thinking, 2 with thinking) | final number | 900; 2500 |

The sets were chosen to cover the main use cases of a local assistant: calculations (GSM8K, MGSM), factual knowledge
(MMLU, MMLU-ru), hard questions that require reasoning (MMLU-Pro), programming (HumanEval), precise instruction
following (IFEval-ru), work with a long document (NIAH) and agent work (tools, JSON). Custom sets are needed where no
public sets exist in Russian or in the required format.

**Answer modes.** "Without thinking" means that the model writes the answer immediately. "With thinking" means that
the model first writes hidden step-by-step reasoning and only then the answer; this usually raises accuracy at the
cost of time. In the original run, an answer that hit the length cap was scored as an error. Stage 5 checks how much
this underestimates accuracy (Section 5.12).

### 3.6 Metrics

**Decode speed** (generation) is the number of answer tokens $N_{out}$ divided by the generation time excluding prompt
reading (the `tokens_per_second` value from the LM Studio response):

$$v_{dec} = \frac{N_{out}}{t_{total} - t_{TTFT}}.$$

A token is a word fragment several characters long on average; as a reference point, 20 tok/s is a speed at which text
appears faster than a person reads it.

**Prefill speed** (prompt reading) and **time to first token** $t_{TTFT}$. Before writing the first word of the
answer, the model must read the entire prompt of $N_{in}$ tokens; this takes $t_{TTFT}$, so

$$v_{pre} = \frac{N_{in}}{t_{TTFT}}.$$

If the prefill speed is constant (H3), time to first token is linear in prompt length: $t_{TTFT}(n) = a + n / v$. The
parameters $a$ (constant delay) and $v$ (speed) are estimated by least squares and make it possible to predict the
wait for any prompt, for example for the system prompt of the OpenClaw agent (about 14k tokens).

**Bandwidth ceiling.** To produce one token without MTP, the model reads all weights from memory, that is, a file of
size $S$. With memory bandwidth $B$, decode speed cannot exceed

$$v_{max} = \frac{B}{S}, \qquad B_{eff} = v_{dec} \cdot S, \qquad \eta = \frac{B_{eff}}{B},$$

where $B_{eff}$ is the bandwidth actually achieved and $\eta$ is the share of the ceiling. For 27B $v_{max} = 273 /
{{size27}} \approx {{ceil27}}$ tok/s, for 9B ${{ceil9}}$ tok/s. In simple terms: memory can deliver no more than 273
GB per second, and every token requires reading the whole model file, so a smaller file gives more tokens per second.
MTP produces several tokens per read of the weights and can exceed this ceiling, so $\eta$ is computed only from
requests without MTP.

**MTP draft acceptance rate:** $\alpha = N_{accepted} / N_{draft}$, the share of guessed tokens that matched what the
model itself would have chosen.

**Page-ins from disk** are how many megabytes of pages macOS read from the SSD during a request: the difference in the
`pageins` counter from `vm_stat` before and after the request, multiplied by the 16 KB page size and divided by the
request time. Swap traffic (`swapins + swapouts`) is computed the same way. Heavy page-ins mean that parts of the
model weights were not in RAM and had to be read from disk.

**Energy per token** is the mean power $\bar P$ (macmon) over the request time $t$, divided by the number of tokens:
$E = \bar P \cdot t / N$. Two quantities are computed: from chip power and from whole-Mac power. For decode the energy
is divided by answer tokens, for prefill by prompt tokens.

**Accuracy** is the share of correct answers $\hat p = k / n$.

**Coefficient of variation** (spread between repeats) is $CV = s / \bar x$: the standard deviation as a percentage of
the mean.

### 3.7 Statistical methods

**Confidence interval for a mean** (95%) from the t-distribution: $\bar x \pm t_{0.975,\,n-1}\, s / \sqrt n$. The
interval shows the range in which the true mean lies with high confidence; the more repeats, the narrower it is.

**Confidence interval for a proportion** is the Wilson interval. Unlike the simple $\hat p \pm 1.96\sqrt{\hat p(1-\hat
p)/n}$, it is correct for proportions near 0 and 1 and for small $n$:

$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \quad z = 1.96.$$

**Comparison of two independent groups** (for example, two loading settings) uses Welch's t-test, which does not
require equal variances:

$$t = \frac{\bar x_A - \bar x_B}{\sqrt{s_A^2/n_A + s_B^2/n_B}}.$$

In addition, the tables report a bootstrap interval for the difference in means (10,000 resamples), Cohen's effect
size $d$, $d = (\bar x_A - \bar x_B) / s_{pooled}$ (the difference in units of standard deviation: 0.2 is a small
effect, 0.8 a large one) and, where appropriate, the nonparametric Mann–Whitney test.

**Comparison of two models on the same questions** uses the exact McNemar test. Only the questions on which the models
disagreed matter: $b$ is the number where only 27B answered correctly, $c$ where only 9B did. If the models are
equally accurate, each disagreement favors either one with probability 1/2, so

$$p = \min\Big(1,\; 2\sum_{i=0}^{\min(b,c)} \binom{b+c}{i}\, 2^{-(b+c)}\Big).$$

A paired test is more powerful than a comparison of two independent proportions: questions that both models solved or
both failed carry no information about the difference and add no noise. The same test is used to compare English and
Russian in MGSM and answers with and without thinking. The English and Russian MMLU contain different questions, so
they are compared with Fisher's exact test.

**Multiple comparisons.** When many sets are tested at once, some of them will give $p < 0.05$ by chance: with 15
independent tests the probability of at least one false finding exceeds 50%. The Holm correction orders the $m$ values
$p_{(1)} \le \dots \le p_{(m)}$ and replaces them with $\tilde p_{(i)} = \max_{j \le i} \min\big(1, (m-j+1)\,
p_{(j)}\big)$. The tables report both the raw $p$ and the $p$ after correction.

**Regression for hypothesis H2.** To separate the effect of page-ins from differences between tests (different tests
have different prompt and answer lengths), a model with test fixed effects $\gamma_j$ is estimated:

$$v_{ij} = \beta_0 + \beta_1\,\text{pagein}_{ij} + \beta_2\,\text{swap}_{ij} + \beta_3\,\text{free}_{ij} + \beta_4 \ln N^{out}_{ij} + \beta_5 \ln N^{in}_{ij} + \beta_6\,\text{MTP}_{ij} + \gamma_j + \varepsilon_{ij},$$

where $i$ is the request and $j$ is the test. The fixed effect $\gamma_j$ absorbs everything that is constant within a
test, so page-ins are compared only between requests of the same test. Standard errors are heteroskedasticity-robust
(HC3).

**Trends.** Spearman's rank correlation $\rho$ (association of answer length or page-ins with speed) and Kendall's
$\tau$ (speed trend under sustained load). Rank measures do not require a linear relationship and are robust to
outliers.

**Power.** The minimum detectable effect at $\alpha = 0.05$ and 80% power: $MDE = (z_{0.975} + z_{0.8})\, s\,
\sqrt{2/n}$ (Appendix B). If the true difference is smaller than the MDE, the data will most likely not show it, and a
non-significant result cannot be interpreted as proof that there is no difference.

**Rechecking truncated answers (stage 5).** The model answers stochastically, and the answer length is random too. An
answer truncated by the cap tells only one thing: on this question the model *sometimes* writes a long answer. If the
question is simply asked again, a short answer may come out, and the estimate will be biased toward short, that is,
easier cases. Therefore rejection sampling is used: the question is asked again with a higher cap (8192 tokens without
thinking, 16,384 with thinking), and the answer is accepted only if it is also longer than the old cap. If no long
answer came out in 3 attempts, the question remains unresolved. For a set of $n$ questions, where $k$ are solved
correctly and $u$ are unresolved, accuracy lies between

$$\hat p_{low} = \frac{k}{n} \quad \text{and} \quad \hat p_{up} = \frac{k + u}{n}.$$

The tables report the lower bound. The conclusion about which model is more accurate is computed twice: with all
unresolved answers in favor of 27B and with all of them in favor of 9B. If the two conclusions agree, the conclusion
is robust; if not, the result is marked as unclear.

## 4. Data

The first cell loads all records, excludes substituted loads (Section 3.4) and selects the main dataset: mains power,
High Power mode. For the speed analysis, the intervals of background load are additionally excluded from it.

<!-- code: setup -->

Table 1 shows how many requests each stage produced, broken down by data file, model and power mode. The "start" and
"end" columns are the times of the first and last request. Stage 0 is the only one with power modes other than the
main one. The repeated requests of stage 5 are stored separately (`results/bench6_cap.jsonl`) and are used only in
Section 5.12.

**Table 1.** Requests by stage, data file, model and power mode.

<!-- code: design_counts -->

Figure 3 (Section 5.2) shows the course of the experiment over time: 9B runs from 11:00 to 15:25, and 27B before and
after that. The main experiment has no gaps without measurements longer than 10 minutes.

## 5. Results

### 5.1 What limits decode speed (Q1, H1)

Decode speed determines how quickly the user sees the answer, and it is the first parameter compared when choosing a
model. If the mechanism that limits it is known, the speed of any model on any Mac can be estimated in advance,
without measurements. Hypothesis H1 states that this mechanism is memory bandwidth. In that case decode speed without
MTP should be close to the ceiling $B/S$ and make up the same share of it for both models.

Two independent series were used for the test. The first is the standard llama-bench method: pure decode of 128 and
512 tokens after warm-up. The second is one and the same real task (a lesson plan, about 300 answer tokens), 10
repeats. If both series give the same speed, the result does not depend on the measurement method.

<!-- code: decode_ceiling -->

**Table 2.** Decode speed by configuration and test: number of requests, mean, 95% confidence interval and coefficient
of variation (CV, the spread between repeats as a percentage of the mean).

**Table 3.** Comparison with the theoretical ceiling: file size, ceiling $B/S$, measured speed without MTP, effective
bandwidth $B_{eff}$ (how many gigabytes of weights per second are actually read) and share of the ceiling $\eta$.

Without MTP, 27B generates {{dec27p}} tok/s, which corresponds to {{bw27}} GB/s, or {{share27}} of the ceiling. 9B
generates {{dec9}} tok/s: {{bw9}} GB/s, {{share9}} of the ceiling. Both models run at an equally high share of memory
bandwidth, and the ratio of their speeds without MTP ({{r_dec_plain}}) is close to the ratio of file sizes
({{r_size}}). Hypothesis H1 is confirmed. The mechanism is as follows: to generate each new token the GPU performs
relatively few computations but must read all model weights from memory, so the time per token is determined by the
volume of the weights rather than by the computing power of the GPU. The remaining 19–25% to the ceiling are ordinary
overheads: reading the context cache, synchronization and incomplete bus utilization.

Three practical conclusions follow. First, the decode speed of any dense model on this Mac can be estimated as
$0.75$–$0.8 \cdot 273 / S$ tok/s from the file size alone. Second, there is almost no reserve in the settings: decode
can be sped up only by shrinking the file (a smaller model or stronger quantization) or by producing several tokens
per read of the weights (MTP, Section 5.5). Third, with MTP 27B produces {{dec27}} tok/s, and this is the everyday
setting; 9B is still {{r_dec}}× faster.

### 5.2 Memory: do page-ins slow down decode (H2)

The 27B weights take {{size27}} GB out of 24 GB, and together with the system and the context cache the model works at
the limit of memory. A common belief is that in this situation the model "lags" because macOS is forced to read parts
of the weights from disk. If so, users of a 24 GB Mac should avoid models of this size. The weights are mapped via
mmap (memory-mapping of the file): macOS can evict their pages and later read them again from the SSD. If hypothesis
H2 is true, decode speed should fall as page-ins grow, **all else being equal**. This was tested in three ways:
correlation, regression within tests and a direct experiment with a copy of the weights in RAM.

<!-- code: memory_scatter -->

Figure 2 shows two clouds of points. They are separated by MTP, not by page-ins: with MTP the speed is about 20 tok/s,
without MTP about 14. The simple correlation across all requests is weak ($\rho$ = {{rho_pagein}}, {{p_rho_pagein}}, n
= {{n_rho}}), but it mixes different tests with different prompt and answer lengths. Therefore the analysis below uses
a regression that compares requests within a single test.

**Table 4.** Regression of 27B decode speed on memory indicators with test fixed effects (Section 3.7). A coefficient
shows by how many tokens per second the speed changes when the predictor grows by the unit given in the row name; a
confidence interval that contains zero means no significant association.

<!-- code: memory_regression -->

Within a single test, page-ins from disk are not associated with speed: {{fe_pagein}} tok/s per 100 MB/s,
{{fe_pagein_p}}. Only active swap traffic is significant: {{fe_swap}} tok/s per 100 MB/s ({{fe_swap_p}}), so even with
heavy swapping the loss is less than 1 tok/s. MTP adds {{fe_mtp}} tok/s. The model explains R² = {{fe_r2}} of the
variance in speed, that is, most of the differences between requests are explained by the test type and MTP rather
than by memory.

The direct experiment (the "weight loading: mmap / RAM" test) compares four loading variants with identical prompts:
A, weights via mmap, 32k context; B, weights as a copy in RAM, 32k; C, a copy in RAM, 16k and a q8 KV cache (less
memory); D, mmap, 8k. If page-ins slow down decode, variant B, in which the weights are guaranteed to be in memory,
should be faster than A.

**Table 5.** Weight loading variants: decode and prefill speed, process memory, amount mapped from disk, free memory
and page-ins (means over requests).

<!-- code: memory_variants -->

A copy of the weights in RAM is not faster than mmap: for 27B {{mmap27_a}} versus {{mmap27_b}} tok/s ({{mmap27_chg}},
{{mmap27_p}}), for 9B {{mmap9_chg}}. Hypothesis H2 is refuted. A likely explanation is that macOS evicts first the
pages that have not been used for a long time, while the model weights are read for every token during decode and
therefore stay in memory; page-ins mostly affect other programs and rarely used parts of the file. At the same time,
the memory of 27B is indeed at its limit, and this is visible over the course of the experiment (Figure 3).

<!-- code: memory_timeline -->

**Table 6.** Memory state over the entire run of each model: minimum and median share of free memory, maximum swap,
median page-ins and median memory of the LM Studio process.

While 27B was running, free memory went down to {{free_min27}}% (median {{free_med27}}%), and swap reached
{{swap_max27}} GB. With 9B at least {{free_min9}}% was free (median {{free_med9}}%). The memory shortage does not
affect decode speed, but it has two practical consequences: it limits the context length (Section 5.8) and makes
running heavy programs alongside 27B risky.

### 5.3 Speed stability and sustained load (H12)

For response time to be predictable, speed must be stable from request to request and must not depend on answer
length. This was tested with the "one task, 10 repeats" test and the "different answer lengths" test (caps of 128, 512
and 1024 tokens).

**Table 7.** Spread of decode speed between repeats of one task: mean, standard deviation, 95% interval and
coefficient of variation.

**Table 8.** Decode speed at different answer-length caps.

**Table 9.** Spearman rank correlation between answer length and decode speed: a value near zero means that long
answers are generated at the same speed as short ones.

<!-- code: stability -->

The coefficient of variation is {{cv27}}% for 27B and {{cv9}}% for 9B: speed is practically constant, and response
time is well predicted as the number of tokens divided by the speed.

The second question is whether speed drops during prolonged work. A laptop has limited cooling, and when it heats up
macOS can lower clock frequencies (throttling). For the user this would mean that the first answers are fast, but
after half an hour of work the model slows down. To test hypothesis H12, the "sustained load" test was run: long
answers (about 800 tokens) in a row without pauses, 20 for 27B and 11 for 9B. If the Mac throttles from heat, speed
should fall from answer to answer.

<!-- code: sustained -->

**Table 10.** Speed trend under sustained load: slope of the linear trend (tok/s per subsequent answer) with a 95%
interval, and Kendall's rank correlation between answer number and speed.

There is no trend: for 27B the speed goes {{heat_first27}} → {{heat_last27}} tok/s (Kendall's τ, {{heat_p27}}), for 9B
{{heat_first9}} → {{heat_last9}} ({{heat_p9}}). The macOS thermal flag (`pmset -g therm`) never triggered, although
the GPU heated up to {{tmax27}}–{{tmax9}} °C. Hypothesis H12 is refuted: the MacBook Pro cooling system handles
sustained decode without a drop in speed, although the laptop gets hot and the fans run at high speed.

### 5.4 Prefill and time to first token (H3)

Before it starts answering, the model reads the entire prompt: the question, the document, the dialogue history, the
agent's system instructions. In a short chat this is unnoticeable, but in work with documents and in agents the prompt
reaches tens of thousands of tokens, and the time to the first word of the answer becomes the main delay. Prefill
processes all tokens in parallel, so, unlike decode, it should be bound not by memory but by compute (H3). In that
case its speed does not depend on prompt length, and time to first token grows linearly. The "prompt length 0.5–16k"
test feeds prompts from 512 to 16,384 tokens and asks for a one-token answer, so that only prefill is measured.

<!-- code: prefill -->

**Table 11.** Linear model of time to first token $t_{TTFT}(n) = a + n/v$: constant delay $a$, prefill speed $v$,
goodness of fit R² and the predicted wait for a 14,000-token prompt.

Prefill speed barely changes with length: {{pp_min27}}–{{pp_max27}} tok/s for 27B and {{pp_min9}}–{{pp_max9}} for 9B.
The linear model of time to first token describes the data almost perfectly (R² = {{tt_r227}} and {{tt_r29}}): 27B
spends {{tt1k27}} s per thousand prompt tokens, 9B {{tt1k9}} s. Hypothesis H3 is confirmed. 9B reads {{r_pp}}× faster,
roughly in proportion to the number of parameters (27 / 9 = 3) rather than to the file size: this is a sign of a
compute bound. During prefill the weights are read once for a large batch of tokens, so memory stops being the
bottleneck, and the time is determined by the number of operations, which grows with the number of parameters.

The practical consequence: the first turn of the OpenClaw agent with a system prompt of about 14k tokens will take
{{tt14k27}} s ({{tt14k27_min}} min) on 27B and {{tt14k9}} s on 9B before the first word of the answer. For agents this
is the main delay; how much the prompt cache reduces it on subsequent turns is shown in Section 5.6.

### 5.5 MTP: guessing several tokens (H4, H5, H6)

Section 5.1 showed that decode cannot be sped up by settings: every token requires reading all of the weights. The
only way around this ceiling without shrinking the model is to produce several tokens per read. This is what MTP
(multi-token prediction) does: an additional model head proposes several next tokens (a draft), and the main model
verifies the entire draft in a single read of the weights and accepts the matching part. This is a special case of
speculative decoding. For the user the question is whether to turn MTP on and with which parameters. The "MTP on /
off" test compares the same requests with and without MTP (H4, H5).

**Table 12.** MTP on (A) versus off (B) for Qwen3.8-27B, for decode and prefill: means, their ratio A / B, bootstrap
interval of the difference, Welch's test and Cohen's effect size $d$.

<!-- code: mtp_effect -->

With MTP, 27B decode speed changes by {{mtp_chg}} ({{mtp_off}} → {{mtp_on}} tok/s, {{mtp_p}}): hypothesis H4 is
confirmed. Prefill speed changes by {{mtp_pp_chg}} ({{mtp_pp_off}} → {{mtp_pp_on}} tok/s, {{mtp_pp_p}}): H5 is
confirmed, but the effect is small, because the MTP head adds a little computation to every prompt token. With long
answers, the gain in decode outweighs this loss many times over.

The "MTP draft length" test checks how many tokens it pays to guess at once (H6) on two types of text: ordinary text
and code. The longer the draft, the larger the potential gain, but the lower the probability that all guessed tokens
match.

<!-- code: mtp_tune -->

**Table 13.** Two-way analysis of variance of decode speed: contribution of draft length, text type and their
interaction. Columns: sum of squares (the share of variance explained by the factor), degrees of freedom, the F
statistic and the p value.

The longer the draft, the smaller the share of it that is accepted (from {{d1_acc}} with one token to {{d4_acc}} with
four), but the gain from each accepted token outweighs this: speed rises from {{d1_tps}} to {{d4_tps}} tok/s. A
probability threshold of 0.75 raises the acceptance rate ({{d4p_acc}}) but not the speed ({{d4p_tps}} tok/s). Code is
guessed better than ordinary text because it is more predictable (repeated names, brackets, indentation). Hypothesis
H6 is confirmed: a draft length of 3–4 gives about 20% more speed than a length of 1–2.

The speedup makes sense only if MTP does not change the content of the answer. In theory, speculative decoding
preserves the model's answer distribution, but a specific implementation may contain bugs. This was checked with the
"determinism" test: the same request is sent 5 times at temperature $T = 0$ with MTP and 5 times without it. At $T =
0$ the model always chooses the most probable token, so a correctly working system should give a byte-for-byte
identical answer in all 10 runs. If MTP changes the choice of a token even once, the answers with and without MTP will
diverge.

**Table 14.** Determinism at $T = 0$: number of runs and number of distinct answers (1 means that all answers matched
byte for byte); the line above states whether the answers with and without MTP match.

<!-- code: determinism -->

At temperature 0 each request gives the same answer, and the answers with and without MTP match byte for byte. Two
conclusions follow. First, MTP is a speedup that does not change the result, and it can be turned on without fear of
losing quality. Second, at $T = 0$ answers are reproducible, which matters for testing and automation (the same input
gives the same output). This is not guaranteed in advance: in server systems with batched request processing, answers
at $T = 0$ can differ (see Section 7).

### 5.6 Prompt cache (H7)

In chat and in agents, every new turn sends the model the entire previous context: system instructions, document,
dialogue history. Without a cache the model would read it anew every time, and with a 14k-token system prompt every
27B turn would start with a two-minute wait (Section 5.4). The prompt cache stores the already-read beginning, and the
model reads only the new part. The hybrid architecture has a known problem: llama.cpp cannot roll the state of the
DeltaNet layers back to the middle of the prompt unless it has saved an intermediate copy, so bug reports stated that
the cache does not work (H7). If so, 27B is unsuitable for agents with a long context. The "prompt cache" test feeds a
document of 1.5, 6 and 11k tokens three times: a first ("cold") request, an exact repeat and a new question about the
same document.

<!-- code: prefix_cache -->

**Table 15.** Mean time to first token, s, by document length and request type: first request, exact repeat, new
question about the same document.

27B reads a {{pfx_tok}}-token document the first time in {{pfx_cold27}} s. An exact repeat takes {{pfx_id27}} s, and a
new question about the same document {{pfx_new27}} s, that is, {{pfx_x27}} times faster. For 9B: {{pfx_cold9}} s →
{{pfx_id9}} s → {{pfx_new9}} s. Hypothesis H7 is refuted: in LM Studio 0.4.29 the prefix cache works for the hybrid
architecture. For an agent this means that only the first turn is expensive: if the beginning of the system prompt is
not changed between turns (for example, the current time is not inserted there), the following turns start almost
instantly.

### 5.7 Model loading settings (H8–H11)

Guides and forums often advise changing model loading settings to speed the model up. Section 5.1 predicts that they
will barely affect decode, but this needs to be checked, because some settings affect memory and context length. Below
is a brief explanation of what each setting does.

- **KV cache** is the memory where the model stores the processed context. By default it is stored in 16-bit format
  (f16); the q8 format (8 bits) takes half the space but may require additional computation.
- **Batch size** is how many prompt tokens the GPU processes in one pass.
- **Flash attention** is an algorithm for computing attention that does not store a large intermediate matrix and
  therefore saves memory.
- **mmap or a copy in RAM**: reading the weights from the file as needed or copying them into memory in full (Section
  5.2).
- **CPU offload**: some layers or the KV cache are placed in CPU memory and processed by the CPU.
- **Loading path**: loading from the command line (`lms load`, one slot) or through the programming interface (SDK),
  which by default creates 4 slots for parallel requests.

In each pair, variant A is the original and variant B is the modified one; the other loading parameters are the same.
The $p$ values are Holm-corrected across all comparisons in the table.

**Table 16.** Effect of settings on speed: mean before (A) and after (B), relative change with a 95% bootstrap
interval, Welch's test and $p$ after Holm correction. Figure 8 shows the same changes graphically.

<!-- code: settings -->

- **A q8 KV cache instead of f16** does not change speed: decode {{kv_dec27}} for 27B and {{kv_dec9}} for 9B, prefill
  {{kv_pre27}} and {{kv_pre9}}. At the same time, the cache takes half the memory. Hypothesis H8 (−12% to prefill) is
  refuted; q8 is a free way to release memory for a longer context.
- **Batch 1024 instead of 256** changes prefill by {{batch_pre27}} for 27B and {{batch_pre9}} for 9B: the effect is
  under 2% and of no practical significance. H9 is refuted on this hardware.
- **Flash attention.** For 27B at a 32k context without flash attention the GPU runs out of memory, and decode fails
  with a Metal error (log in `results/logs/`). For 9B the difference is {{fa9}}. H10 is refuted for 27B: flash
  attention cannot be turned off, and for 9B there is no point in doing so.
- **A copy of the weights in RAM** does not speed up decode (Section 5.2).
- **CPU offload** always hurts. 15% of layers on the CPU: {{off15_27}} for 27B and {{off15_9}} for 9B. KV cache on the
  CPU: {{kvcpu27}} and {{kvcpu9}}. The reason is that the memory bandwidth available to the CPU is lower, and these
  layers become the bottleneck.
- **Loading path.** When the model is loaded through the SDK with 4 slots, 27B decode speed changes by
  {{load_path_dec27}} ({{load_path_dec27_p}}), and the context ceiling drops because memory is reserved for all slots;
  for 9B there is no difference ({{load_path_dec9}}). Therefore all main measurements were made through
  `lms load ... --parallel 1`.

All comparisons above follow the ABBA scheme (Section 3.4). To make sure that their results are not explained by drift
in the state of the computer over time (H11), an analysis-of-variance model with "variant" and "round" terms is
estimated for each test with two rounds.

**Table 17.** Analysis of variance "variant + round" for the tests with the ABBA scheme: the F statistic and $p$ value
for the "round" factor (drift over time) and the $p$ value for the "variant" factor (the effect of the setting).

<!-- code: abba -->

If the "round" factor were significant, speed would change over time regardless of the variant. This is not the case
in any of the {{abba_n}} tests (smallest p = {{abba_minp}}). Hypothesis H11 is refuted: there was no noticeable drift
during the measurements, and the conclusions of Table 16 do not depend on the order of measurement.

### 5.8 Context ceiling on 24 GB

Context length determines how large a document the model can read at once and how long an agent's dialogue can last. A
window that loads but cannot process a long document is useless, and LM Studio can silently shrink the window (Section
3.4). Therefore the script `ctx_boundary_cli.py` loads the model in the usual way, checks the actual window after each
request (`lms ps`) and feeds a document 85% of the window long.

<!-- code: ctx_ceiling -->

**Table 18.** Context ceiling: for each window, whether the document was read, its length in tokens, the prefill time
and the prefill speed.

27B reads a document of up to {{long27}}k tokens with a {{ctx27}}k window (in {{long27_min}} min); with a
{{ctxfail27}}k window the GPU runs out of memory. 9B holds a {{ctx9}}k window and reads a {{long9}}k-token document in
{{long9_min}} min. This is a direct consequence of Section 5.2: the 27B weights need {{r_size}}× more space, and
little is left for the context cache. For the user this means that 27B is suitable for documents of a few dozen pages,
while long reports, books and multi-hour agent sessions require 9B. Prefill time also matters: even 9B takes
{{long9_min}} min to read {{long9}} thousand tokens, so it pays to read a long document once and then ask questions
that rely on the cache.

### 5.9 Energy

Energy per token determines how long the laptop will run on battery with a local model and makes it possible to
compare models by efficiency. The "energy" test records power via macmon during decode of an answer (about 600
tokens), during prefill and at idle with the model loaded. 27B was measured with and without MTP to separate the
effect of MTP.

**Table 19.** Power (chip, GPU, whole Mac) and energy per token by configuration and operating mode, and the maximum
GPU temperature.

<!-- code: energy -->

Under load the chip draws almost the same power ({{w27}} W for 27B and {{w9}} W for 9B), and the whole Mac {{sw27}}
and {{sw9}} W. Since power barely depends on the model, energy per token is inversely proportional to speed: {{j27}} J
for 27B with MTP, {{j27p}} without MTP and {{j9}} J for 9B, that is, 9B is {{r_j}}× more economical. MTP reduces
energy per token for 27B for the same reason: more tokens in the same time. At idle with the model loaded, the Mac
draws about {{idle_w}} W. The measurements are short (3 answers per configuration), so the figures are suitable for
estimating orders of magnitude but not for a precise comparison of percentages.

### 5.10 Quality: 27B versus 9B on the same questions (H13, H15, H16)

The previous sections showed that 9B is faster, more economical and holds a longer context. The main question in
choosing a model is how much accuracy is lost by switching to the smaller model, and on which tasks. Both models
answered the same questions, so they are compared with the paired McNemar test (Section 3.7). For the sets rechecked
in stage 5 (Section 5.12), the accuracy with the higher answer-length cap is used, with unresolved answers counted as
errors; the "answer cap" column shows which cap was used.

**Table 20.** Accuracy on the same questions. Columns: number of question pairs, accuracy of each model, number of
questions where only one model answered correctly, $p$ of the exact McNemar test, $p$ after Holm correction,
answer-length cap and verdict. The "verdict" takes into account the unresolved answers of stage 5 in both directions:
if the direction of the difference depends on how the unresolved answers are counted, the verdict is marked as
unclear.

<!-- code: quality_main -->

27B is more accurate in {{lead27}} of {{q_nsets}} sets, 9B in {{lead9}}. In individual sets the difference is
noticeable (p < 0.05 without correction) in only two cases: code (HumanEval {{q_he_27}} versus {{q_he_9}}, {{q_he_p}})
and hard questions without thinking (MMLU-Pro {{q_pro_off_27}} versus {{q_pro_off_9}}, {{q_pro_off_p}}). After Holm
correction for {{q_nsets}} sets, no individual difference remains significant (smallest {{q_min_holm}}), because the
sets are small (13–250 questions) and a difference of 3–5 percentage points cannot be distinguished statistically on
them (Appendix B). However, the direction of the difference repeats from set to set: if all sets are pooled, excluding
the repeats with thinking, only 27B answered correctly in {{pool27}} pairs and only 9B in {{pool9}} ({{pool_p}}).
Hypothesis H15 is confirmed overall.

In substance, this means that the difference between the models depends on the type of task. Where the answer requires
retrieving a known fact or performing a short calculation following a pattern (grade-school math: GSM8K
{{q_gsm_off_27}} versus {{q_gsm_off_9}}, MGSM; instructions in Russian: {{q_ife_27}} versus {{q_ife_9}}; MMLU
knowledge), 9B is almost as good. Where many conditions must be held at once (writing working code, hard questions
with ten answer options without the possibility to reason, the second turn of tool use: {{q_mt_27}} versus
{{q_mt_9}}), the larger model is noticeably more reliable. This agrees with the general observation that the advantage
of a larger number of parameters shows up more strongly on multi-step tasks.

**Thinking (H13).** Thinking mode lets the model "think" before answering, and for the smaller model it could
compensate for the difference in size. To assess this possibility and its cost in time, GSM8K and MMLU-Pro were run
once more on the first 30 questions in thinking mode.

**Table 21.** Accuracy and median request time without and with thinking on the same questions, and the McNemar test
for the difference in accuracy.

<!-- code: thinking -->

Thinking multiplies the time: on MMLU-Pro the median for 27B rises from {{th_pro_toff27}} to {{th_pro_ton27}} s, for
9B from {{th_pro_toff9}} to {{th_pro_ton9}} s. H13 is confirmed. Accuracy rises at the same time (MMLU-Pro for 27B
{{th_pro_off27}} → {{th_pro_on27}}, for 9B {{th_pro_off9}} → {{th_pro_on9}}), but on 30 questions the difference is
not significant. An important observation: 9B reasons longer, so with thinking it answers more slowly than 27B, even
though it generates twice as fast (Section 5.13). Thus thinking narrows the accuracy gap but eats up the speed
advantage of 9B.

**English and Russian (H16).** Most models are trained predominantly on English texts, so for a Russian-speaking user
it matters how much accuracy drops in Russian. MGSM contains the same 150 problems in two languages, so the comparison
is paired and the difference is explained by the language alone. MMLU and Global-MMLU contain different questions and
serve only to confirm the direction.

**Table 22.** Accuracy in English and Russian: MGSM (the same problems, McNemar test) and MMLU (different questions,
Fisher's exact test); the difference in percentage points.

<!-- code: language -->

In Russian both models do worse: 27B {{ru_en27}} → {{ru_ru27}} ({{ru_p27}}), 9B {{ru_en9}} → {{ru_ru9}} ({{ru_p9}}).
For 9B the difference is significant; for 27B it is in the same direction but does not reach significance. MMLU shows
the same direction (27B {{mm_en27}} → {{mm_ru27}}, 9B {{mm_en9}} → {{mm_ru9}}). H16 is partially confirmed: Russian
lags by {{ru_gap27}}–{{ru_gap9}} percentage points, and the larger model does not close this gap. In practice, this
means that for tasks where every error matters, it makes sense to ask the question in English and translate the answer
if necessary.

### 5.11 Tools and structured output (H14)

An agent differs from a chatbot in that it calls external tools: it searches for files, sends requests, reads a
calendar. To do this, the model must choose the right tool, build syntactically valid JSON and fill in the arguments
correctly; one error in any of these steps derails the task. The "tools, single call" test checks a single call,
"tools, second turn" checks the use of a tool's result or the fixing of arguments after an error, and "JSON from a
transcript" checks the extraction of fields into JSON by schema and in free text.

**Table 23.** Share of fully correct calls and answers with a 95% Wilson interval, by task and model.

<!-- code: tools -->

Both models make single calls without errors: {{tl27}} and {{tl9}} (lower bound of the interval {{tl_lo}}). H14 is
confirmed. A difference appears in the second turn: 27B {{mt27}}, 9B {{mt9}}. In the second turn the model has to take
into account the tool's response or an error message, that is, hold more context and reason, and here, as in Section
5.10, the advantage of the larger model shows. The practical conclusion: for simple commands ("find a file", "set a
reminder") 9B is enough, while for multi-step agents 27B is more reliable.

### 5.12 Rechecking answers truncated by the length cap (H17)

In the original run, answers were capped at 700–800 tokens without thinking and 3500–4000 with thinking. A truncated
answer contains no final result and was scored as an error. If there are many truncated answers, accuracy is
underestimated, and unequally for the two models: 9B reasons longer and hits the cap more often. This could distort
the main comparison of Section 5.10. Therefore, in stage 5, all {{cap_cut}} truncated answers in the sets where the
answer is expected to be extended were rechecked following the rule in Section 3.7.

**Table 24.** Accuracy before and after lifting the cap: number of questions, truncated at the old cap, rechecked,
unresolved after 3 attempts; accuracy at the old cap, lower and upper bound at the higher cap; how many answers were
truncated even at the higher cap. Figure 12 shows the same bounds graphically.

<!-- code: cap_rerun -->

Of the {{cap_cut}} truncated answers, {{cap_res}} were resolved, {{cap_unres}} remained unresolved, and only
{{cap_again}} hit the new cap as well. The cap underestimated the accuracy of both models. The strongest effect was on
9B in MMLU-Pro with thinking: {{cap_old_pro_on_9}} with the old cap, from {{cap_lo_pro_on_9}} to {{cap_hi_pro_on_9}}
with the higher one. H17 is confirmed. The conclusion about which model is more accurate did not change in any set
(Table 20 already uses the new figures). The methodological conclusion extends beyond this study: when models with
thinking are evaluated, the answer-length cap must be large enough; otherwise the evaluation systematically
underestimates the accuracy of "verbose" models.

### 5.13 How long to wait for an answer in practice (Q4)

Speed in tokens per second is a technical quantity; what matters more to the user is how many seconds pass from the
question to the finished answer. This time is made up of prefill, answer length and decode speed, so it depends on the
task. Table 25 gives the median time of one request by set, for 27B with MTP.

**Table 25.** Median request time, s, by task and model, and the ratio of the 27B time to the 9B time.

<!-- code: waits -->

Without thinking, 9B answers 1.5–3 times faster: a tool call takes {{w_tools9}} s versus {{w_tools27}} s, a HumanEval
task {{w_he9}} versus {{w_he27}} s. With thinking it is the other way around: on MMLU-Pro the median for 9B is
{{w_pro_th9}} s versus {{w_pro_th27}} s for 27B, because 9B writes much longer reasoning. Two parallel requests
(`--parallel 2`) give a combined {{par27}} tok/s for 27B instead of {{par27s}}, and {{par9}} for 9B instead of
{{par9s}}: each answer is slightly slower, but together they are faster. This is useful if an agent runs independent
subtasks at the same time.

## 6. Effect of the power mode (pilot experiment, H18)

This section is separated from the main analysis because the data were obtained under different conditions. The first
{{lp_rows}} requests to 27B (December 3, {{lp_from}}–{{lp_to}}) were not run in the main power mode. At first the Mac
was running on battery, and the `pmset -g log` journal shows that Low Power Mode was on (`powermode 1`). This was
discovered from the unusually low speed. The same tests were then repeated in sequence in the modes "battery, High
Power", "mains, automatic" and "mains, High Power". All subsequent stages were run only in the last mode. The pilot
data were not discarded, because in them the same task was measured in different power modes, which is a direct test
of hypothesis H18. The question matters for the user: a laptop often runs on battery, and Low Power Mode turns on
automatically when the charge is low.

<!-- code: power_pilot -->

**Table 26.** 27B decode speed on the same task (about 300 answer tokens, MTP on) by power mode.

**Table 27.** Comparison of Low Power Mode (A) with "mains, High Power" (B): ratio of means, Welch's test, Holm
correction and Cohen's $d$.

**Table 28.** Prefill speed by power mode.

On the same task, 27B generates {{pw_lp}} tok/s in Low Power Mode (n = {{pw_lp_n}}) and {{pw_hp}} tok/s on mains power
in High Power mode (n = {{pw_hp_n}}), that is, {{pw_ratio}} times faster ({{pw_p}}). Prefill: {{pw_pp_lp}} versus
{{pw_pp_hp}} tok/s. Hypothesis H18 is confirmed, and this is the strongest effect in the entire study, stronger than
any engine setting. The mechanism is the same as in Section 5.1: in Low Power Mode macOS lowers GPU and memory
frequencies, and decode speed is determined by memory bandwidth. A practical rule: work with a local model on mains
power or with Low Power Mode off, and check the mode before any measurement (`pmset -g batt`, `pmset -g custom`).

## 7. Discussion

### 7.1 Overall picture

The results add up to a consistent picture in which the main resource is memory, and three of its characteristics
limit three different aspects of the model's operation.

**Memory bandwidth sets decode speed.** Both models reach {{share27}}–{{share9}} of the theoretical ceiling $B/S$.
Therefore speed is determined by file size, not by settings: the KV cache, batch size, mmap or a copy in RAM change it
by a few percent. The ceiling can be circumvented in two ways: shrink the file or produce several tokens per read of
the weights, as MTP does ({{mtp_chg}} for 27B).

**Compute sets prefill speed.** It is constant across prompt lengths and roughly proportional to the number of
parameters. For agents with a long system prompt, it is what determines the first-turn delay ({{tt14k27_min}} min for
27B), while the prefix cache makes the following turns almost instantaneous.

**Memory capacity sets the context ceiling.** 27B on 24 GB runs with {{free_min27}}–{{free_med27}}% of free memory;
this does not slow decode (H2 refuted), but it limits the context to {{ctx27}}k tokens.

**Energy per token**, at almost identical power, is inversely proportional to speed, so the smaller model is more
economical by the same factor by which it is faster.

**The power mode** changes GPU and memory frequencies and therefore affects everything at once; it is the strongest
factor.

**Quality** depends on model size where reasoning, writing code or a multi-step dialogue with tools is required, and
hardly depends on it for simple tasks. Thinking mode raises accuracy, but for 9B at the cost of such long reasoning
that its speed advantage disappears.

A simple selection rule follows from this picture: on a computer with limited memory, the smaller model wins on all
parameters except accuracy on complex tasks, and the accuracy difference shows up in code, hard questions and
multi-step agents. Therefore the choice of model is determined by the share of such tasks in the user's work.

### 7.2 Comparison with the literature

**Agreement.** The share of the bandwidth ceiling (75–81%) is close to the value published for the same processor
(about 85% [A9]); the difference may be explained by the IQ4_XS format, which requires more computation to unpack the
weights [A9], and by engine overheads [A11]. The compute-bound nature of prefill and the linear growth of time to
first token agree with analytical models [A1–A3] and measurements [C9]. The absence of an effect of the q8 KV cache
and of batch size on decode agrees with [C7, C8, A7]. The advantage of the larger model on multi-step tasks and its
small size on simple ones agree with [B6, B7, E9]. Energy per token is of the same order as on server GPUs [D9] and
grows with model size [D10, D11].

**Discrepancies.** Four results diverge from the literature, and each discrepancy can be explained. First, the prefix
cache works, whereas [A10] reports no prefix reuse in llama.cpp: this is probably a difference in versions and
wrappers (LM Studio 0.4.29 versus plain llama.cpp used by the authors). Second, MTP speeds up 27B by {{mtp_chg}}, whereas on
Apple Silicon with 4B models speculation slowed things down [A12]: according to the authors' own cost model, the gain
grows with the cost of a main-model step, and a 27B step is several times more expensive than a 4B step; in addition,
the MTP head is trained together with the model [C2, C3]. At the same time, the gain is lower than for DeepSeek-V3
(1.8× [C3]) and in the original MTP paper (2.7–3.0× [C2]), which may be explained by quantization of the head and by
the cost of verifying the draft on Metal. Third, the RAM shortage does not slow decode, unlike the scenario in [A4]:
there the weights are read from the SSD for every token, whereas here the actively used weights stay in memory and
rarely used pages are evicted. Fourth, the gap between English and Russian on MGSM (4–5 percentage points) is much
smaller than for the 2022 models [E2], which reflects progress in multilingual training; at the same time, as in
[B11], the gap is larger for the smaller model.

**What is missing.** The comparison also revealed limitations of the work that the literature makes it possible to
name precisely: there is no comparison with an unquantized version of the same models, so the effect of size cannot be
separated from the effect of quantization [B10, B11]; long context was tested only with the NIAH test, which
overestimates the useful context length [E8]; multi-turn tool calls were tested on 18 scenarios, whereas BFCL has 1000
[E9]; one answer was obtained per question, so reliability over repeats (pass^k) was not assessed [E10]. These items
are included in Section 10.

## 8. Limitations

- **One machine, one quant per model.** The results apply to the M4 Pro 24 GB and to the chosen GGUF files. Other
  quants, the MLX engine and a raised GPU memory limit were not tested. The mechanisms (Sections 5.1, 5.4) transfer to
  other Macs through memory bandwidth and computing power, but the specific numbers do not.
- **Benchmark subsamples.** The quality sets are subsamples of 13–250 questions. They cannot distinguish individual
  differences smaller than about 10 percentage points (Appendix B), so the conclusions about accuracy rely on the
  consistency of the direction rather than on individual tests.
- **Model order not randomized.** 27B always went first and 9B second, on the same day. The controls (ABBA within
  tests, the sustained-load test, the memory log) show that drift is small, but it is not entirely ruled out.
- **IFEval-ru, tools and JSON** are custom sets modeled on published ones, not the official ones. Sentence splitting
  in IFEval-ru is simplified.
- **Rechecking truncated answers** uses new random answers of the same "long" type, not the same answers. The estimate
  is unbiased but contains its own randomness; unresolved answers are accounted for by the bounds.
- **Energy** was measured in short series: suitable for orders of magnitude, not for exact percentages.
- **macOS background activity** was not fully controlled. Therefore each request records page-ins, swap and GPU load,
  and known periods of background load are excluded.
- **The filler text** for long prompts (`bench2.py`, `FILLER`) is the author's working document and is not published.
  Prompt lengths in tokens are recorded in the data, and any Russian text of the same length will do for replication.
- **Official results** for the models were obtained at full precision, with thinking and without strict caps. Only
  MMLU-Pro for 9B is directly comparable (Appendix C).

## 9. Conclusions

1. **Decode speed is determined by the size of the model file.** On the M4 Pro both models use {{share27}}–{{share9}}
   of memory bandwidth, and 9B is {{r_dec}}× faster than 27B even with MTP.
2. **The memory shortage of 27B does not slow decode but limits the context** to {{ctx27}}k tokens (at least {{ctx9}}k
   for 9B).
3. **The default settings are close to optimal.** After correction for multiple comparisons, only CPU offload does
   significant harm; 4 SDK slots slow 27B by about 10% (significant without correction). KV q8, batch size and a copy
   of the weights in RAM do not affect speed. MTP speeds up 27B by {{mtp_chg}} without changing the answer.
4. **The prompt cache works for the hybrid architecture,** so a long agent system prompt costs time only on the first
   turn.
5. **27B is more accurate overall, but noticeably so only in code, hard questions and multi-step tool use.** In
   grade-school math, instructions and MMLU knowledge the difference is small.
6. **Thinking mode erases the speed advantage of 9B.**
7. **Russian lags behind English by {{ru_gap27}}–{{ru_gap9}} percentage points for both models.**
8. **Low Power Mode reduces speed by a factor of {{pw_ratio}}.**

**Model choice by task.**

| Task | Model | Rationale |
|---|---|---|
| Chat, explanations, letters in Russian | 9B | accuracy without a significant difference (MMLU-ru {{q_mmlu_ru_27}} / {{q_mmlu_ru_9}}, instructions {{q_ife_27}} / {{q_ife_9}}), {{r_dec}}× faster |
| Grade-school math, short solution | 9B | GSM8K {{q_gsm_off_27}} / {{q_gsm_off_9}}, MGSM in Russian {{q_mgsm_ru_27}} / {{q_mgsm_ru_9}} |
| Hard questions without thinking | 27B | MMLU-Pro {{q_pro_off_27}} / {{q_pro_off_9}} ({{q_pro_off_p}}) |
| Hard tasks with thinking | 27B | comparable accuracy, but 27B answers faster (median {{w_pro_th27}} s versus {{w_pro_th9}} s) |
| Code | 27B | HumanEval {{q_he_27}} / {{q_he_9}} ({{q_he_p}}) |
| Agent with tools, several steps | 27B | second turn {{mt27}} versus {{mt9}}; but the first turn with a 14k-token prompt takes {{tt14k27}} s versus {{tt14k9}} s |
| Long documents (over 40k tokens) | 9B | 27B is limited to {{ctx27}}k, 9B works up to {{ctx9}}k |
| Working on battery | 9B | {{r_j}}× less energy per token |

**Recommended settings.**
- Loading: `lms load <model> -c 32768 --gpu max --parallel 1`, plus `--speculative-draft-mtp` for 27B.
- 27B: MTP on, draft length 3–4; context no more than {{ctx27}}k.
- All layers on the GPU, flash attention on; a q8 KV cache if a long context is needed.
- For agents: do not change the beginning of the system prompt between turns; then the cache works.
- For reproducible answers: temperature 0.
- Work on mains power or with Low Power Mode off; check the actual context window with the `lms ps` command.

## 10. Directions for further work

### 10.1 Research programme

This study is the first of three stages. Its task is to establish the mechanisms that set the speed, memory and
accuracy of a local model on a computer with 24 GB of unified memory, and to work out the measurement and statistical
method.

**Second stage: models of different families.** The same test suite on the same computer compares models of other
families and architectures: dense, mixture-of-experts (MoE) and hybrid. The aim of the stage is practical: how well the
models themselves work and which one to choose for a given task. For this the test suite and the analysis have been
extended to any number of models: a model is added with one entry in `bench/models.toml`, and every model with data is
compared in the model table `analysis_models_en.ipynb`, with a correction for multiple comparisons and bootstrap
intervals of the ranks. Since tokenizers of different families split text into different tokens, speed is also
normalised to text characters.

**Third stage: models inside an agent environment.** Fundamentally different models run in one agent environment
(harness) on the same computer and solve multi-step tasks with tools, a long changing context and repeated turns. The
measures are the share of solved tasks, time and energy per solved task, stability across repeats and typical failures.
The stage is motivated by two observations. Differences between models show most clearly in multi-turn tool tasks
(Patil et al., 2025 [E9]; Yao et al., 2025 [E10]); in this study the first turn of tool use did not separate
the models, while in the second the 9B failed more often ({{mt9}} against {{mt27}}), although with this number of tasks
the difference is not statistically confirmed ({{q_mt_p}}) and needs a larger sample. In addition, in an agent setting most of the time goes into reading
a long prompt ({{tt14k27}} s for the 27B on the first turn), while the prompt cache cuts later turns to a fraction of a
second; a one-shot benchmark does not capture this dynamic.

### 10.2 Next measurements

The comparison with the literature (Section 7.2 and [`literature/review_en.md`](literature/review_en.md), Section 2.4)
indicates which measurements would add the most information. In order of priority:

1. **Speed as a function of context fill.** This would show whether the hybrid model slows down with growing context
   less than a full-attention model [A1, A3, C10].
2. **A quantization ladder for one model** (27B: ~3 bits, UD-IQ4_XS, Q4_K_M; 9B: Q4, Q6, Q8) with KL divergence and
   the share of "flipped" answers relative to Q8. This would separate the effect of model size from the effect of
   quantization [A9, B2, B5, B10, B13].
3. **Other engines on the same models** (llama-bench, MLX): what part of the gap to the ceiling is due to the engine
   [A10–A12].
4. **A q8/q4 KV cache and the context ceiling:** whether it raises the 27B limit above 48k and how it affects accuracy
   [C8, B12].
5. **Long context with the RULER method** in Russian and English instead of NIAH alone [E8].
6. **Multi-turn tool calls modeled on BFCL** with repeats and the pass^k metric [E9, E10].
7. **More answers per question and power calculated in advance:** pass@k for HumanEval, clustered errors for MGSM,
   equivalence tests for "ties" [D3, D4, B15, E5].
8. **Russian MERA tasks and GSM1k** as a control for test-data leakage [E7].
9. **Energy per answer and per correct answer,** energy in Low Power Mode, cross-check with a second instrument
   [D9–D12].
10. **Determinism over many requests and with parallel slots** [D7, D8].

## Appendix A. Summary of hypotheses

| No. | Hypothesis | Result | Conclusion |
|---|---|---|---|
| H1 | Decode is limited by memory bandwidth | {{share27}} and {{share9}} of the ceiling; speed ratio ≈ size ratio | confirmed |
| H2 | Paging in weights slows down decode | regression: {{fe_pagein_p}}; RAM versus mmap {{mmap27_chg}} ({{mmap27_p}}) | refuted |
| H3 | Prefill is compute-bound | speed {{pp_min27}}–{{pp_max27}} tok/s at 0.5–16k; R² = {{tt_r227}} | confirmed |
| H4 | MTP speeds up decode | {{mtp_chg}}, {{mtp_p}} | confirmed |
| H5 | MTP slows down prefill | {{mtp_pp_chg}}, {{mtp_pp_p}} | confirmed, weak effect |
| H6 | Draft length matters | {{d1_tps}} → {{d4_tps}} tok/s | confirmed |
| H7 | The prompt cache does not work | {{pfx_cold27}} s → {{pfx_new27}} s | refuted |
| H8 | KV q8 slows down prefill | {{kv_pre27}} (27B), {{kv_pre9}} (9B) | refuted |
| H9 | Batch size affects prefill | {{batch_pre27}} and {{batch_pre9}} | refuted |
| H10 | Flash attention can be turned off | 27B: out of memory at 32k | refuted |
| H11 | Measurement order distorts the comparison | "round" factor not significant in any of the {{abba_n}} tests (p ≥ {{abba_minp}}) | refuted |
| H12 | Overheating under sustained load | trend {{heat_p27}} (27B), {{heat_p9}} (9B) | refuted |
| H13 | Thinking multiplies response time | MMLU-Pro: {{th_pro_toff27}} → {{th_pro_ton27}} s (27B) | confirmed |
| H14 | Simple tool calls are reliable | {{tl27}} and {{tl9}} | confirmed |
| H15 | 27B is more accurate than 9B | pooled {{pool27}} versus {{pool9}} pairs, {{pool_p}}; per set not significant after Holm | confirmed overall |
| H16 | Russian is worse than English | 9B: {{ru_p9}}; 27B: {{ru_p27}} | partially confirmed |
| H17 | The length cap underestimates accuracy | 9B MMLU-Pro with thinking {{cap_old_pro_on_9}} → {{cap_lo_pro_on_9}} | confirmed |
| H18 | Low Power Mode reduces speed | by a factor of {{pw_ratio}}, {{pw_p}} | confirmed |

## Appendix B. Statistical power

Power shows what difference the study is able to detect in principle. For each test, the table gives the number of
observations, the mean, the standard deviation, the half-width of the 95% interval and the minimum detectable effect
(MDE) for a comparison of two groups of the same size (Section 3.7). For accuracy, the MDE is given as a proportion:
0.10 means 10 percentage points. If the observed difference is smaller than the MDE, a non-significant result means
"no difference detected", not "no difference".

**Table 29.** Minimum detectable effect by test and set.

<!-- code: mde -->

## Appendix C. Comparison with official results

The comparison with the developers' results checks whether the estimates obtained here are distorted by the
methodology (quantization, subsampling, caps). The official figures are taken from the model cards on Hugging Face.
They were obtained at full precision, with thinking and with almost no limit on answer length. The 27B card contains
none of the sets used here. For 9B, only MMLU-Pro with thinking is directly comparable.

**Table 30.** The result obtained here and the official one for a comparable set, with a 95% Wilson interval.

**Table 31.** All official results from the model cards used for the comparison.

<!-- code: official -->

The 9B result on MMLU-Pro with thinking obtained here is below the official one, but on 30 questions the interval is
wide, and the official figure falls within it. Possible reasons for the difference: 4-bit quantization, a subsample of
three categories, the 16,384-token cap and unresolved answers counted as errors.

## Appendix D. Computer configuration

<!-- code: environment -->

## Appendix E. Reproduction, files and sources

**Repository structure.**

| Path | Contents |
|---|---|
| `analysis_en.ipynb`, `analysis_ru.ipynb` | this document in English and Russian |
| `analysis_models_en.ipynb`, `analysis_models_ru.ipynb` | the table of every model with data |
| `literature/` | literature review in English and Russian |
| `bench/` | measurement scripts (stages 0–5) and load verification |
| `analysis/` | the model list from the registry (`models.py`), data loading and statistics (`nb_helpers.py`, `nb_summary.py`, `leaderboard.py`), numbers for the text (`values.py`), cells (`cells.py`, `cells_models.py`), texts (`paper_*.md`, `models_*.md`) and the build (`build_paper.py`) |
| `data/` | benchmark subsamples (seed 42) and official results |
| `results/` | raw data: one JSON line per model request |

**How to reproduce.**

```bash
python3 bench/fetch_data.py                       # benchmark subsamples
uv run --with lmstudio python bench/bench2.py     # and the other stage 1–2 scripts (see bench/run_all.sh)
uv run --with lmstudio python bench/run_9b.py --model qwen3.5-9b
python3 bench/audit_loads.py                      # check loads against the LM Studio log
python3 analysis/build_paper.py                   # builds both notebooks
```

**New models.** The test suite is model-agnostic: a model is described by one entry in `bench/models.toml` (file,
size, quantization, load flags, how thinking is switched) and goes through the same measurements with
`uv run -q --with lmstudio python bench/suite.py <model key>`; the `--dry-run` flag checks it without LM Studio.
Results are written to `results/<model key>/` in the same format as this study's data. This document remains a
comparison of two models; every model with data is compared in a separate notebook, `analysis_models_en.ipynb`. There
the same method is extended for many models: Cochran's Q test (whether the models differ at all), Holm and
Benjamini–Hochberg corrections over all pairs, bootstrap intervals of the ranks, the minimum detectable difference of
each set, and speed in characters per second, comparable across families with different tokenizers.

**Safety of long runs.** Before each request the scripts check free memory (at least 3%), swap, disk space and battery
charge, and stop if any of them goes out of bounds. In stage 5, additionally: a pause until the GPU cools down to 65
°C whenever its temperature exceeds 85 °C, and an emergency model unload at 102 °C lasting longer than 30 s
(`blackbox.py`). The emergency unload never triggered. These measures do not affect the results and matter only to
those who will repeat multi-hour runs.

**Sources.** The full annotated list is in the literature review
([`literature/review_en.md`](literature/review_en.md)). Below are the sources of the datasets and statistical methods.
- Cobbe K. et al. Training Verifiers to Solve Math Word Problems (GSM8K). arXiv:2110.14168, 2021.
- Shi F. et al. Language Models are Multilingual Chain-of-Thought Reasoners (MGSM). arXiv:2210.03057, 2022.
- Hendrycks D. et al. Measuring Massive Multitask Language Understanding (MMLU). ICLR 2021.
- Singh S. et al. Global MMLU: Understanding and Addressing Cultural and Linguistic Biases. arXiv:2412.03304, 2024.
- Wang Y. et al. MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark. NeurIPS 2024.
- Chen M. et al. Evaluating Large Language Models Trained on Code (HumanEval). arXiv:2107.03374, 2021.
- Zhou J. et al. Instruction-Following Evaluation for Large Language Models (IFEval). arXiv:2311.07911, 2023.
- Patil S. et al. Berkeley Function Calling Leaderboard (BFCL), 2024.
- Kamradt G. Needle In A Haystack — Pressure Testing LLMs. GitHub, 2023.
- McNemar Q. Note on the sampling error of the difference between correlated proportions. Psychometrika, 1947.
- Holm S. A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 1979.
- Wilson E. B. Probable inference, the law of succession, and statistical inference. JASA, 1927.
- Welch B. L. The generalization of Student's problem when several different population variances are involved.
  Biometrika, 1947.
- MacKinnon J., White H. Some heteroskedasticity-consistent covariance matrix estimators (HC3). Journal of
  Econometrics, 1985.
- Model cards of Qwen3.8-27B and Qwen3.5-9B on Hugging Face; unsloth documentation on Qwen3.8 quants.
- llama.cpp issue #22384 and LM Studio issue #1818 (prompt cache in hybrid models), the basis for hypothesis H7.
