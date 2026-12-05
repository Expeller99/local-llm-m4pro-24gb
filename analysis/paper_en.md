# Two local language models on a MacBook Pro M4 Pro with 24 GB of memory: speed, limits, and quality

**Qwen3.8-27B versus Qwen3.5-9B in LM Studio (llama.cpp, Metal)**

Andrey Ustamchuk · December 2026 · data, code, and this notebook: <https://github.com/Expeller99/local-llm-m4pro-24gb>

Русская версия: [`analysis_ru.ipynb`](analysis_ru.ipynb)

## Abstract

I wanted to find out which local language model is worth keeping on a laptop with 24 GB of unified memory as a working
assistant and agent, and what its speed actually depends on. To do this, I compared two models from the same family:
Qwen3.8-27B (a {{size27}} GB file) and Qwen3.5-9B (a {{size9}} GB file), both in 4-bit quantization, on the same
MacBook Pro M4 Pro, with the same scripts, on the same questions. In total there were {{n_total}} requests to the models
and another {{n_bench6}} repeated requests when rechecking truncated answers.

Main results:
1. The decode (generation) speed of both models is limited by memory bandwidth, not by compute. Without MTP the models
   use {{share27}} and {{share9}} of the theoretical ceiling. As a result, 9B generates {{r_dec}} times faster
   ({{dec9}} versus {{dec27}} tok/s for 27B with MTP). 9B reads the prompt {{r_pp}} times faster ({{pp9}} versus {{pp27}} tok/s).
   Per answer token, 9B uses {{r_j}} times less energy.
2. The shortage of RAM for 27B does not slow down decode: page-ins of weights from disk are not significant in a
   within-test regression ({{fe_pagein_p}}). But 27B runs at the edge of memory: its context is limited to {{ctx27}}k tokens
   versus at least {{ctx9}}k for 9B.
3. On the same questions, 27B is more accurate in {{lead27}} of {{q_nsets}} sets. Pooled across all sets, the difference is significant:
   only 27B answered correctly in {{pool27}} pairs, only 9B in {{pool9}} ({{pool_p}}). In individual sets the difference
   is noticeable only in code (HumanEval {{q_he_27}} versus {{q_he_9}}, {{q_he_p}}) and in hard questions without thinking mode
   (MMLU-Pro {{q_pro_off_27}} versus {{q_pro_off_9}}, {{q_pro_off_p}}). After correction for multiple comparisons,
   the individual differences are not significant.
4. Low Power Mode on battery reduces decode speed by a factor of {{pw_ratio}}. These data come from a pilot
   run before the main experiment and are presented separately in Section 6. All other results were obtained on mains power
   in High Power mode.

## How this document is organized

Section 1 explains why I did this. Section 2 states the questions and hypotheses. Section 3 describes the study
design: stages, scripts, benchmarks, metrics, and statistical methods. Section 4 describes the collected data.
Section 5 contains the results in the order of the questions. Section 6 is devoted to the power mode. Then come the discussion
(Section 7), limitations (8), conclusions and recommendations (9), and the appendices.

Every table and every figure is computed from the raw data in the code cell directly above it. The numbers in the text are also
filled in from the data when the notebook is built (`analysis/values.py`), so the text and the tables do not diverge.

## 1. Introduction

A local model on a laptop is attractive because the data do not go to the cloud and no subscription is needed. There is one
constraint: memory. The MacBook Pro M4 Pro has 24 GB of memory shared by the processor and the graphics card, and it has to hold
the operating system, applications, the model weights, and the context cache. Hence the practical question: which is better, a large
model at the edge of memory or a smaller model with headroom?

I started with Qwen3.8-27B, a dense model with a hybrid architecture (Gated DeltaNet layers alternate with attention
layers) and a built-in MTP (multi-token prediction) head for guessing the next tokens. The first measurements
showed 6–9 tokens per second. This is below a simple upper-bound estimate (Section 3.6), and I needed to understand where
the speed was being lost: in the memory shortage, in the engine settings, in the architecture, or somewhere else. Along the way it turned out that
the first measurements had been taken on battery in Low Power Mode. From that point on I ran all the main experiments
only on mains power in High Power mode, and I analyze the pilot data separately (Section 6).

Once the main limitations of 27B were clear, I added a second model from the same family, Qwen3.5-9B. It is
{{r_size}} times smaller and fits in memory with headroom. I ran the same set of scripts on it so that the comparison
would be paired: the same prompts, the same questions, the same limits.

## 2. Research questions and hypotheses

**Questions.**

- **Q1.** What limits decode and prefill speed on this laptop?
- **Q2.** Which model loading settings actually affect speed and the usable context length?
- **Q3.** How accurate are both models on standard tasks (math, knowledge, code, instructions, tools),
  is there a difference between them, and is there a difference between English and Russian?
- **Q4.** How long does the user actually wait for an answer, including in the first turn of an agent with a long system prompt?
- **Q5.** How does the power mode affect all of this?

**Hypotheses.** I formulated each hypothesis before the corresponding measurement. Some of them came from studying
other people's measurements and bug reports in llama.cpp and LM Studio (sources are listed in Appendix E).

| No. | Hypothesis | How I test it | Section |
|---|---|---|---|
| H1 | Decode speed is limited by memory bandwidth: all model weights are read for every token | comparison of measured speed with the ceiling $B/S$ | 5.1 |
| H2 | 27B does not have enough RAM: macOS evicts pages of the weights, and their page-ins from the SSD slow down decode | page-ins during a request; regression; weights via mmap versus a copy in RAM | 5.2 |
| H3 | Prefill is compute-bound: its speed does not depend on length, and time to first token grows linearly | prompts from 0.5 to 16k tokens | 5.4 |
| H4 | MTP speeds up 27B decode | the same requests with and without MTP | 5.5 |
| H5 | MTP slows down prefill | the same, prefill | 5.5 |
| H6 | MTP draft length affects speed | draft of 1, 2, 3, 4 tokens and a 0.75 threshold | 5.5 |
| H7 | The prompt cache does not work with the hybrid architecture (the DeltaNet state cannot be rolled back) | repeat of the same prompt and a new question about the same document | 5.6 |
| H8 | A q8 KV cache slows prefill by about 12% | f16 versus q8 at a 16k context | 5.7 |
| H9 | Batch size affects prefill speed | batch 256 versus 1024 | 5.7 |
| H10 | Flash attention can be turned off without loss | with and without it | 5.7 |
| H11 | The order of measurements (warm-up, swap growth) distorts the comparison of variants | ABBA order and a "round" factor in the analysis of variance | 5.7 |
| H12 | Under sustained load the Mac overheats and throttles | 20 long answers in a row | 5.3 |
| H13 | Thinking mode multiplies response time | the same questions with and without thinking | 5.10 |
| H14 | Both models make simple tool calls reliably | 20 scenarios, 3 repeats each | 5.11 |
| H15 | 27B is more accurate than 9B | the same questions, paired test | 5.10 |
| H16 | The models solve tasks worse in Russian than in English | the same MGSM tasks in two languages | 5.10 |
| H17 | The original answer-length cap underestimates accuracy | rerun of truncated answers with a higher cap | 5.12 |
| H18 | Low Power Mode strongly reduces speed | the same task in different power modes | 6 |

Separately, I measured the largest working context on 24 GB (Section 5.8): this is a quantity, not a hypothesis.

**What I did not test and why.**
- A raised GPU memory limit (`sysctl iogpu.wired_limit_mb`): it requires an administrator password.
- The MLX engine instead of llama.cpp: the MLX version of 27B weighs about 16 GB and, together with the context, does not fit into the memory
  available to the GPU.
- Other quantization formats and a 4B control model of the same architecture: these require downloading additional models.
- I dropped two hypotheses after checking the configuration. The image encoder (mmproj) is not loaded because it is not present
  in the model folder. The GPU is not the cut-down 16-core version: `system_profiler` shows 20 cores.

## 3. Materials and methods

### 3.1 Hardware and software

| Component | Value |
|---|---|
| Computer | MacBook Pro 14", Apple M4 Pro: 14 CPU cores, 20 GPU cores |
| Memory | 24 GB of unified memory, memory bandwidth $B = 273$ GB/s |
| OS | macOS (version and full configuration: Appendix D) |
| Engine | LM Studio 0.4.29, llama.cpp Metal runtime 2.84.0 |
| Model loading | `lms load <model> -c 32768 --gpu max --parallel 1`, plus `--speculative-draft-mtp` for 27B |
| Power measurement | macmon (sampled every 0.5 s): chip, GPU, memory, and whole-Mac power, temperature, fan |
| Analysis | Python: pandas, SciPy, statsmodels, matplotlib |

### 3.2 Models

| | Qwen3.8-27B | Qwen3.5-9B |
|---|---|---|
| Parameters | 27 billion, dense | 9 billion, dense |
| Architecture | hybrid: Gated DeltaNet + attention | the same |
| GGUF file | unsloth UD-IQ4_XS, {{size27}} GB | unsloth Q4_K_M, {{size9}} GB |
| MTP (token guessing) | yes, built-in head | not in this build |
| Theoretical decode ceiling $B/S$ | {{ceil27}} tok/s | {{ceil9}} tok/s |

Sampling parameters everywhere are those recommended by the Qwen authors. Without thinking: $T = 0.7$, top-p 0.8, top-k 20,
presence penalty 1.5. With thinking: $T = 1.0$, top-p 0.95. Temperature 0 was used to test
determinism.

### 3.3 Study design

The study ran in six stages. All main stages (1–4) ran consecutively on December 3, 2026; stage 5 took
December 3–5. Each stage answers its own question and builds on the conclusions of the previous one.

| Stage | Time | Scripts | Model | Purpose |
|---|---|---|---|---|
| 0. Pilot | Dec 3, {{lp_from}}–{{lp_to}} | `bench.py`, part of `bench2.py` | 27B | first speed estimate; Low Power Mode discovered, data used only for Section 6 |
| 1. Speed and settings | Dec 3, 04:50–11:00 | `bench.py`, `bench2.py`, `bench3.py`, `slots_test.py`, `ctx_boundary_cli.py` | 27B | Q1, Q2: what limits speed, which settings work, what context fits |
| 2. Quality | Dec 3, 06:46–09:35 | `bench4.py` | 27B | Q3: accuracy on standard sets, determinism, llama-bench |
| 3. Second model | Dec 3, 11:04–14:29 | `run_9b.py` (runs the scripts of stages 1 and 2) | 9B | the same measurements on 9B for a paired comparison |
| 4. Energy and language | Dec 3, 14:30–17:07 | `bench5.py` | both | power and energy per token; MGSM in English and Russian |
| 5. Cap check | Dec 3–5 | `bench6.py` | both | rerun of answers truncated by the length cap (H17) |

The logic of the transitions is as follows. The pilot showed low speed and led to hypotheses H1 and H2 about memory. In stage 1 I
tested them together with the engine settings (H3–H12). Having established that speed is determined by model size, I
measured quality (stage 2), because the choice of model is determined by the trade-off between speed and accuracy. To keep
the comparison from being abstract, I repeated everything on a smaller model (stage 3). I added energy and the language difference
after it turned out that the Russian and English MMLU questions are different and do not allow a paired comparison (stage 4).
Finally, while analyzing stages 2–4, I found that some answers had been truncated by the length cap. This could distort
the model comparison, so I rechecked those answers (stage 5).

Each script is divided into **blocks**: a block is one test with a fixed prompt, cap, and number of repeats.
Block names (for example, `decode_repeat`) appear in the tables. They are listed below.

| Block | Script | What it measures | Repeats per model |
|---|---|---|---|
| `decode_repeat` | bench2 | decode on one and the same task (a lesson plan, ~300 tokens) | 10 |
| `decode_length` | bench2 | decode with an answer cap of 128, 512, 1024 tokens | 9–10 |
| `prefill_sizes` | bench2 | prefill of a 0.5–16k-token prompt, 1-token answer | 16–32 |
| `llamabench` | bench4 | llama-bench methodology: pp512, pp2048 (prefill), tg128, tg512 (decode) | 36 |
| `memory` | bench2 | weights via mmap versus a copy in RAM, 8–32k context, KV q8 | 40 |
| `mtp_prefill`, `mtp_tune` | bench3 | MTP on/off; draft length 1–4 | 24 and 40 (27B) |
| `prefix_reuse` | bench3 | prompt cache: first request, exact repeat, new question | 18 |
| `kv_quant`, `batch`, `engine_fa_off`, `offload` | bench2/3 | KV cache f16/q8, batch 256/1024, flash attention, CPU offload | 20 each |
| `load_path` | slots_test | loading from the command line (1 slot) versus the SDK (4 slots) | 24–40 |
| `ctx_boundary_cli` | ctx_boundary_cli | a document filling 85% of the window, window 36–128k | 20–22 |
| `sustained` | bench3 | long answers in a row without pauses | 11–20 |
| `determinism` | bench4 | one request 5 times at $T = 0$, with and without MTP | 10 |
| `power` | bench5 | power and energy per token | 6–12 |
| quality | bench4, bench5 | GSM8K, MGSM, MMLU, MMLU-ru, MMLU-Pro, HumanEval, IFEval-ru, NIAH, tools, JSON | Section 3.5 |

### 3.4 Measurement conditions and controls

**Power.** Every data row contains the power state (`pmset -g batt`, `pmset -g custom`). The main
analysis (Sections 4–5) uses only requests made on mains power in High Power mode: {{n_main}} of
{{n_total}}. The pilot ({{lp_rows}} 27B requests, December 3, {{lp_from}}–{{lp_to}}) ran in other power modes, was repeated
on mains power, and is used only in Section 6.

**Background load.** From 04:42 to 04:55 the 9B model was being downloaded in parallel, and in several intervals I
was analyzing data during measurements. These intervals are recorded in `results/interference_log.jsonl` and
`results/download_log.jsonl`. Requests that fell into them are excluded from the speed analysis, and the blocks were repeated
later. Background load does not affect accuracy, so such requests are kept for quality.

**Load verification.** If the GPU does not have enough memory, LM Studio silently reloads the model with a context of
8192 instead of the requested one. The script `audit_loads.py` checks each load against the LM Studio log. Requests where
the actual context differed from the requested one, and two known failures (`results/exclusions.jsonl`), are excluded:
{{n_excl}} requests.

**Prompt cache.** A random prefix `[run xxxx]` is added to each request so that the engine does not take the prompt from the cache.
The exception is the `prefix_reuse` block, where the cache itself is studied.

**Order.** Setting variants ran in two rounds in the order A B C … C B A (ABBA). This makes it possible to separate
the effect of a variant from drift over time (H11).

**Protecting the Mac.** Before each request the scripts check free memory (at least 3%), swap, free disk
space, and battery charge, and stop if something is wrong. In stage 5, additionally: if the GPU temperature
exceeds 85 °C, a pause until it drops to 65 °C; a rest after each answer; and an emergency model unload at 102 °C for longer than 30 s
(`blackbox.py`). The emergency unload never triggered.

### 3.5 Quality benchmarks

For each set I took a fixed random subsample (seed 42). Both models answered the same
questions with identical prompts and caps.

| Set | Source | What it tests | Questions | How an answer is scored | Answer cap |
|---|---|---|---|---|---|
| GSM8K | Cobbe et al., 2021 (`openai/gsm8k`) | multi-step grade-school math | 150; the first 30 also with thinking | final number matches | 700; 3500 |
| MGSM | Shi et al., 2022 (`juletxara/mgsm`) | the same GSM8K problems translated by humans; I use the English and Russian versions of the same problem | 150 × 2 languages | number matches | 700 |
| MMLU | Hendrycks et al., 2021 (`cais/mmlu`) | knowledge, 4-option multiple choice: macro- and microeconomics, math, computer science, history | 250 | answer letter | 5 |
| MMLU-ru | Global-MMLU, Singh et al., 2024 (`CohereLabs/Global-MMLU`, ru) | the same in Russian: economics and math | 150 | answer letter (Latin or Cyrillic) | 5 |
| MMLU-Pro | Wang et al., 2024 (`TIGER-Lab/MMLU-Pro`) | hard questions, 10 options: economics, math, computer science | 150; the first 30 also with thinking | answer letter | 8; 4000 |
| HumanEval | Chen et al., 2021 (`openai/openai_humaneval`) | writing a Python function | 60 | the function passes the official tests (pass@1) | 800 |
| IFEval-ru | my own set modeled on IFEval (Zhou et al., 2023) | following verifiable instructions in Russian | 20 × 2 repeats | programmatic check of each condition | 500 |
| NIAH | modeled on "needle in a haystack" | find a fact in a 2–24k-token document at a depth of 10/50/90% | 13 | exact code match | 20 |
| Tools | BFCL-style scenarios | choose a tool, build JSON, fill in arguments | 20 × 3 | name, valid JSON, and required argument | 400 |
| Tools, second turn | my own | use the tool result or fix the arguments after an error | 18 | programmatic check | 400 |
| JSON from a transcript | my own | extract fields from a conversation transcript, using a JSON schema and in free text | 16 | all fields correct | 700 |

**Modes.** "Without thinking" means that the model answers immediately. "With thinking" means that
the model first writes out its reasoning, then the answer. In the original run, an answer that hit the length cap was scored
as an error. Stage 5 checks how much this underestimates accuracy (Section 5.12).

### 3.6 Metrics

**Decode speed** is the number of answer tokens $N_{out}$ divided by the generation time excluding prefill
(the `tokens_per_second` value from the LM Studio response):

$$v_{dec} = \frac{N_{out}}{t_{total} - t_{TTFT}}.$$

**Prefill speed** (prompt processing) and **time to first token** $t_{TTFT}$ (TTFT): a prompt of
$N_{in}$ tokens is read in $t_{TTFT}$, so

$$v_{pre} = \frac{N_{in}}{t_{TTFT}}.$$

If the prefill speed is constant (H3), time to first token is linear in prompt length:
$t_{TTFT}(n) = a + n / v$. I estimate the parameters $a$ and $v$ by least squares and use them to predict
the wait for any prompt, for example for the system prompt of the OpenClaw agent (about 14k tokens).

**Bandwidth ceiling.** To produce one token without MTP, the model reads all weights from memory, that is,
a file of size $S$. With memory bandwidth $B$, decode speed cannot exceed

$$v_{max} = \frac{B}{S}, \qquad B_{eff} = v_{dec} \cdot S, \qquad \eta = \frac{B_{eff}}{B},$$

where $B_{eff}$ is the bandwidth actually achieved and $\eta$ is the fraction of the ceiling. For 27B
$v_{max} = 273 / {{size27}} \approx {{ceil27}}$ tok/s, for 9B ${{ceil9}}$ tok/s. MTP produces several tokens per
read of the weights and can exceed this ceiling, so I compute $\eta$ only from requests without MTP.

**MTP draft acceptance rate:** $\alpha = N_{accepted} / N_{draft}$.

**Page-ins from disk** is how many megabytes of pages macOS read from the SSD during a request: the difference in the
`pageins` counter from `vm_stat` before and after the request, multiplied by the 16 KB page size and divided by the request time.
Swap traffic (`swapins + swapouts`) is computed the same way.

**Energy per token** is the mean power $\bar P$ (macmon) over the request time $t$, divided by the number of tokens:
$E = \bar P \cdot t / N$. I compute two quantities: chip power and whole-Mac power. For decode I divide by answer
tokens, for prefill by prompt tokens.

**Accuracy** is the fraction of correct answers $\hat p = k / n$.

**Coefficient of variation** (spread between repeats) is $CV = s / \bar x$.

### 3.7 Statistical methods

**Confidence interval for a mean** (95%) from the t-distribution: $\bar x \pm t_{0.975,\,n-1}\, s / \sqrt n$.

**Confidence interval for a proportion** is the Wilson interval. Unlike the simple $\hat p \pm 1.96\sqrt{\hat p(1-\hat p)/n}$,
it is correct for proportions near 0 and 1 and for small $n$:

$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \quad z = 1.96.$$

**Comparison of two independent groups** (for example, two loading settings) uses Welch's t-test, which does not require
equal variances:

$$t = \frac{\bar x_A - \bar x_B}{\sqrt{s_A^2/n_A + s_B^2/n_B}}.$$

In addition, I report a bootstrap interval for the difference in means (10,000 resamples), the effect size Cohen's $d$
$d = (\bar x_A - \bar x_B) / s_{pooled}$, and, where appropriate, the Mann–Whitney test.

**Comparison of two models on the same questions** uses the exact McNemar test. Only the questions where the models
disagreed matter: $b$ is the number where only 27B answered correctly, $c$ where only 9B did. If the models are equally accurate, each disagreement
favors either one with probability 1/2, so

$$p = \min\Big(1,\; 2\sum_{i=0}^{\min(b,c)} \binom{b+c}{i}\, 2^{-(b+c)}\Big).$$

A paired test is more powerful than a comparison of two proportions: it does not spend information on questions that both models solved
or both failed. I use the same test to compare English and Russian in MGSM and answers with and without thinking.
The English and Russian MMLU contain different questions, so I compare them with Fisher's exact test.

**Multiple comparisons.** When many sets are tested at once, some of them will give $p < 0.05$ by chance.
The Holm correction orders the $m$ values $p_{(1)} \le \dots \le p_{(m)}$ and replaces them with
$\tilde p_{(i)} = \max_{j \le i} \min\big(1, (m-j+1)\, p_{(j)}\big)$. I report both the raw $p$ and the corrected $p$.

**Regression for hypothesis H2.** To separate the effect of page-ins from differences between tests (different blocks have different
prompt and answer lengths), I estimate a model with block fixed effects $\gamma_j$:

$$v_{ij} = \beta_0 + \beta_1\,\text{pagein}_{ij} + \beta_2\,\text{swap}_{ij} + \beta_3\,\text{free}_{ij} + \beta_4 \ln N^{out}_{ij} + \beta_5 \ln N^{in}_{ij} + \beta_6\,\text{MTP}_{ij} + \gamma_j + \varepsilon_{ij},$$

where $i$ is the request and $j$ is the block. This way page-ins are compared only between requests of the same test. Standard errors
are heteroskedasticity-robust (HC3).

**Trends.** Spearman's rank correlation $\rho$ (association of answer length or page-ins with speed) and Kendall's $\tau$
(speed trend under sustained load).

**Power.** The minimum detectable effect at $\alpha = 0.05$ and 80% power:
$MDE = (z_{0.975} + z_{0.8})\, s\, \sqrt{2/n}$ (Appendix B). If the true difference is smaller, the data will not show it,
and the conclusion "there is no difference" cannot be drawn.

**Rechecking truncated answers (stage 5).** The model answers stochastically, and the answer length is random too. An answer
truncated by the cap tells only one thing: on this question the model *sometimes* writes a long answer. If the
question is simply asked again, a short answer may come out, and the estimate will be biased toward short, that is, easier
cases. So I use rejection sampling: I ask the question again with a higher cap (8192 tokens without
thinking, 16,384 with thinking) and accept the answer only if it is also longer than the old cap. If no long answer came out in 3
attempts, the question remains unresolved. For a set of $n$ questions, where $k$ are solved correctly and $u$
are unresolved, the accuracy lies between

$$\hat p_{low} = \frac{k}{n} \quad \text{and} \quad \hat p_{up} = \frac{k + u}{n}.$$

In the tables I report the lower bound. I compute the conclusion "which model is more accurate" twice: with all unresolved answers in favor of 27B and
with all in favor of 9B. If the conclusions agree, it is robust; if not, I write "unclear".

## 4. Data

The first cell loads all records, excludes substituted loads, and selects the main dataset: on mains power, High Power
mode. For the speed analysis, the intervals of background load are additionally excluded from it.

<!-- code: setup -->

Table 1 shows how many requests each stage produced, by model and power condition. Stage 0 is the only one
with other power modes. The repeated requests of stage 5 are stored separately (`results/bench6_cap.jsonl`) and
are used only in Section 5.12.

**Table 1.** Requests by stage, data file, model, and power mode.

<!-- code: design_counts -->

Figure 3 in Section 5.2 shows the course of the experiment over time: between 11:00 and 15:25 9B is running, before and
after that, 27B. There are no gaps without measurements longer than 10 minutes in the main experiment.

## 5. Results

### 5.1 What limits decode speed (Q1, H1)

If hypothesis H1 is true, decode speed without MTP should be close to $B/S$ and make up the same fraction
of this ceiling for both models. To test this, I took two independent series. The first is the `llamabench` block:
the llama-bench methodology, pure decode of 128 and 512 tokens after warm-up. The second is the `decode_repeat` block:
one and the same real task (a lesson plan), 10 repeats.

<!-- code: decode_ceiling -->

**Interpretation.** Without MTP, 27B generates {{dec27p}} tok/s, which corresponds to {{bw27}} GB/s, or {{share27}}
of the ceiling. 9B generates {{dec9}} tok/s: {{bw9}} GB/s, {{share9}} of the ceiling. Both models run at an equally
high fraction of memory bandwidth, and the ratio of their speeds without MTP ({{r_dec_plain}}) is close to
the ratio of file sizes ({{r_size}}). Hypothesis H1 is confirmed: decode speed is determined by how many
bytes of weights must be read per token, and there is almost no headroom in the settings. Decode can be sped up only
by shrinking the file (a smaller model or stronger quantization) or by producing several tokens per read (MTP).
With MTP, 27B produces {{dec27}} tok/s, which is the everyday setting; 9B is still {{r_dec}} times faster.

### 5.2 Memory: do page-ins slow down decode (H2)

For 27B, the weights ({{size27}} GB) are mapped via mmap: macOS can evict their pages from memory and later read them
again from the SSD. If hypothesis H2 is true, decode speed should fall as page-ins grow, **all else being equal**.
I tested this in three ways: correlation, a regression with block fixed effects, and a direct experiment
with a copy of the weights in RAM.

<!-- code: memory_scatter -->

Figure 2 shows two clouds of points. They are separated by MTP, not by page-ins: with MTP the speed is about 20 tok/s, without MTP
about 14. The simple correlation across all requests is weak ($\rho$ = {{rho_pagein}}, {{p_rho_pagein}}, n = {{n_rho}}),
but it mixes different tests with different prompt and answer lengths. Hence the regression below, which compares
requests within a single block.

**Table 2.** Regression of 27B decode speed on memory indicators with block fixed effects (Section 3.7).
A coefficient shows by how many tokens per second the speed changes when the predictor increases by one unit.

<!-- code: memory_regression -->

**Interpretation.** Within a single test, page-ins from disk are not associated with speed: {{fe_pagein}} tok/s per
100 MB/s, {{fe_pagein_p}}. Only active swap traffic is significant: {{fe_swap}} tok/s per 100 MB/s ({{fe_swap_p}}),
so even with heavy swapping the loss is less than 1 tok/s. MTP adds {{fe_mtp}} tok/s. The model explains
R² = {{fe_r2}} of the variance in speed.

The direct experiment (the `memory` block) compares four loading variants with identical prompts: A, weights via
mmap, 32k context; B, weights as a copy in RAM, 32k; C, RAM, 16k, and a q8 KV cache (less memory); D, mmap,
8k.

**Table 3.** Weight loading variants: speed and memory state (means over requests).

<!-- code: memory_variants -->

**Interpretation.** A copy of the weights in RAM is not faster than mmap: for 27B {{mmap27_a}} versus {{mmap27_b}} tok/s
({{mmap27_chg}}, {{mmap27_p}}), for 9B {{mmap9_chg}}. Hypothesis H2 is refuted: the shortage of RAM does not
slow down decode. At the same time, 27B memory is indeed at the limit, and this is visible over the course of the experiment
(Figure 3).

<!-- code: memory_timeline -->

**Interpretation.** While 27B was running, free memory went down to {{free_min27}}% (median {{free_med27}}%),
and swap reached {{swap_max27}} GB. With 9B, free memory was at least {{free_min9}}% (median {{free_med9}}%). This does not
affect speed, but it limits context length (Section 5.8) and means that keeping heavy applications open alongside 27B
is risky.

### 5.3 Speed stability and sustained load (H12)

For the wait for an answer to be predictable, speed must be stable from request to request and must not
depend on answer length. I tested this on the `decode_repeat` blocks (10 identical requests) and `decode_length`
(answer cap of 128, 512, and 1024 tokens).

**Table 4.** Spread of speed between repeats of the same task, speed by answer length, and rank correlation
of answer length with speed.

<!-- code: stability -->

**Interpretation.** The coefficient of variation is {{cv27}}% for 27B and {{cv9}}% for 9B: speed is practically constant, and the
response time is well predicted as the number of tokens divided by the speed.

For hypothesis H12 about overheating, I ran the `sustained` block: long answers (~800 tokens) in a row without pauses, 20 for 27B
and 11 for 9B. If the Mac throttles from heat, speed should fall from answer to answer.

<!-- code: sustained -->

**Interpretation.** There is no trend: for 27B the speed goes {{heat_first27}} → {{heat_last27}} tok/s (Kendall's τ, {{heat_p27}}),
for 9B {{heat_first9}} → {{heat_last9}} ({{heat_p9}}). The macOS thermal flag (`pmset -g therm`) never triggered,
although the GPU heated up to {{tmax27}}–{{tmax9}} °C. Hypothesis H12 is refuted: during sustained work speed does not
drop, but the laptop gets hot and the fans are loud.

### 5.4 Prefill and time to first token (H3)

Prefill processes all tokens in parallel, so it should be bound not by memory but by compute
(H3). In that case its speed does not depend on prompt length, and time to first token grows linearly. The
`prefill_sizes` block feeds prompts from 512 to 16,384 tokens and asks for a one-token answer.

<!-- code: prefill -->

**Interpretation.** Prefill speed barely changes with length: {{pp_min27}}–{{pp_max27}} tok/s for 27B and
{{pp_min9}}–{{pp_max9}} for 9B. A linear model of time to first token describes the data almost perfectly
(R² = {{tt_r227}} and {{tt_r29}}): 27B spends {{tt1k27}} s per thousand prompt tokens, 9B {{tt1k9}} s.
Hypothesis H3 is confirmed. 9B reads {{r_pp}} times faster, roughly in proportion to the number of parameters rather than
to the file size: this is exactly the sign of a compute bound.

The practical consequence: the first turn of the OpenClaw agent with a system prompt of about 14k tokens will take
{{tt14k27}} s ({{tt14k27_min}} min) on 27B and {{tt14k9}} s on 9B before the first word of the answer. For agents this is the main
delay.

### 5.5 MTP: guessing several tokens (H4, H5, H6)

MTP (multi-token prediction) is an additional head of the model that proposes several next tokens
(a draft). The main model verifies the draft in a single read of the weights and accepts the matching part. This makes it possible to
get around the bandwidth ceiling from Section 5.1. The `mtp_prefill` block compares the same requests with MTP and
without it (H4, H5).

**Table 5.** MTP on versus off, Qwen3.8-27B: decode and prefill (A, with MTP; B, without).

<!-- code: mtp_effect -->

**Interpretation.** With MTP, 27B decode speed changes by {{mtp_chg}} ({{mtp_off}} → {{mtp_on}} tok/s, {{mtp_p}}):
hypothesis H4 is confirmed. Prefill speed changes by {{mtp_pp_chg}} ({{mtp_pp_off}} →
{{mtp_pp_on}} tok/s, {{mtp_pp_p}}): H5 is confirmed, but the effect is small.

The `mtp_tune` block tests the draft length (H6) on two types of text: ordinary text and code.

<!-- code: mtp_tune -->

**Interpretation.** The longer the draft, the smaller the fraction of it that is accepted (from {{d1_acc}} with one token to
{{d4_acc}} with four), but the gain from each accepted token outweighs this: speed rises from {{d1_tps}} to
{{d4_tps}} tok/s. A probability threshold of 0.75 raises the acceptance rate ({{d4p_acc}}) but not the speed ({{d4p_tps}} tok/s).
Hypothesis H6 is confirmed: a draft length of 3–4 gives about 20% more speed than a length of 1–2.

The speedup makes sense only if MTP does not change the answer. The `determinism` block sends the same request 5 times at
temperature 0 with MTP and 5 times without it.

**Table 6.** Determinism: the number of distinct answers to one request at $T = 0$.

<!-- code: determinism -->

**Interpretation.** At temperature 0 the answer repeats byte for byte, and for 27B the answers with and without MTP match. MTP is
a speedup that does not change the result.

### 5.6 Prompt cache (H7)

The hybrid architecture has a known problem: llama.cpp cannot roll the state of the DeltaNet layers back to the middle of
the prompt unless it has saved an intermediate copy, so the prompt cache may not work (H7). The `prefix_reuse` block
feeds a document of 1.5, 6, and 11k tokens three times: a first request, an exact repeat, and a new question about the same
document.

<!-- code: prefix_cache -->

**Interpretation.** 27B reads a {{pfx_tok}}-token document the first time in {{pfx_cold27}} s. An exact repeat takes
{{pfx_id27}} s, and a new question about the same document {{pfx_new27}} s, that is, {{pfx_x27}} times faster. For 9B:
{{pfx_cold9}} s → {{pfx_id9}} s → {{pfx_new9}} s. Hypothesis H7 is refuted: the prefix cache works. For an agent this
means that only the first turn is expensive; if the beginning of the system prompt is not changed between turns, the following turns
start almost instantly.

### 5.7 Model loading settings (H8–H11)

Here I tested the settings that people usually advise changing. In each pair, variant A is the original and variant B is
the modified one; the other loading parameters are the same. The $p$ values are Holm-corrected across all comparisons in the table.

**Table 7.** Effect of settings on speed: mean before and after, relative change with a 95% bootstrap interval,
Welch's test.

<!-- code: settings -->

**Interpretation.**
- **A q8 KV cache instead of f16** does not change speed: decode {{kv_dec27}} for 27B and {{kv_dec9}} for 9B, prefill
  {{kv_pre27}} and {{kv_pre9}}. At the same time, the cache takes half the memory. Hypothesis H8 (−12% to prefill)
  is refuted.
- **Batch 1024 instead of 256** changes prefill by {{batch_pre27}} for 27B and {{batch_pre9}} for 9B: the effect is under 2%,
  of no practical significance. H9 is refuted on this hardware.
- **Flash attention.** For 27B at a 32k context without flash attention the GPU runs out of memory, and decode
  fails with a Metal error (log in `results/logs/`). For 9B the difference is {{fa9}}. H10 is refuted for 27B: it cannot
  be turned off, and for 9B there is no point.
- **A copy of the weights in RAM** does not speed up decode (Section 5.2).
- **CPU offload** always hurts. 15% of layers on the CPU: {{off15_27}} for 27B and {{off15_9}} for 9B. KV cache on the CPU:
  {{kvcpu27}} and {{kvcpu9}}.
- **Loading path.** The LM Studio SDK creates 4 slots for parallel requests by default. With this path, 27B decode
  speed changes by {{load_path_dec27}} ({{load_path_dec27_p}}) and the context ceiling drops; for 9B there is no difference
  ({{load_path_dec9}}). Therefore all main measurements went through `lms load ... --parallel 1`.

For hypothesis H11 about drift over time, I compared the first and second ABBA rounds within each block.

**Table 8.** Analysis of variance "variant + round" by block with ABBA order.

<!-- code: abba -->

**Interpretation.** If the "round" factor were significant, speed would change over time regardless of the variant.
This is not the case in any of the {{abba_n}} blocks (smallest p = {{abba_minp}}). Hypothesis H11 is refuted: there was no noticeable drift
over the course of the measurements, and the conclusions of Table 7 do not depend on order.

### 5.8 Context ceiling on 24 GB

The context determines how long a document the model can read at once. A window that loads but cannot hold
a long document is useless, so `ctx_boundary_cli.py` loads the model in the usual way, checks the actual
context after each request (`lms ps`), and feeds a document that fills 85% of the window.

<!-- code: ctx_ceiling -->

**Interpretation.** 27B reads a document of up to {{long27}}k tokens with a {{ctx27}}k window (in {{long27_min}} min);
with a {{ctxfail27}}k window the GPU runs out of memory. 9B holds a {{ctx9}}k window and reads a {{long9}}k-token
document in {{long9_min}} min. This is a direct consequence of the memory situation from Section 5.2: the 27B weights need {{r_size}} times
more space, and little is left for the context cache.

### 5.9 Energy

The `power` block records power via macmon during decode of an answer (~600 tokens), during prefill, and at idle
with the model loaded. 27B was measured with and without MTP to separate the effect of MTP.

**Table 9.** Power and energy per token.

<!-- code: energy -->

**Interpretation.** Under load the chip draws almost the same power ({{w27}} W for 27B and {{w9}} W for 9B), the whole Mac
{{sw27}} and {{sw9}} W. Therefore energy per token is inversely proportional to speed: {{j27}} J for 27B with MTP, {{j27p}}
without MTP, and {{j9}} J for 9B, so 9B is {{r_j}} times more economical. At idle with the model loaded, the Mac draws about
{{idle_w}} W. The measurements are short (3 answers per configuration), so the figures are good for orders of magnitude.

### 5.10 Quality: 27B versus 9B on the same questions (H13, H15, H16)

The main question in choosing a model is how much accuracy is lost by switching to the smaller model. Both models answered
the same questions, so I compare them with the paired McNemar test (Section 3.7). For the sets that stage 5
closed (Section 5.12), the accuracy with the higher answer-length cap is used, with unresolved answers counted as
errors; the "answer cap" column shows which cap was used.

**Table 10.** Accuracy on the same questions, paired McNemar test, and Holm correction. "Conclusion" takes into account
the unresolved answers of stage 5 in both directions.

<!-- code: quality_main -->

**Interpretation.** 27B is more accurate in {{lead27}} of {{q_nsets}} sets, 9B in {{lead9}}. In individual sets the difference
is noticeable (p < 0.05 without correction) in only two places: code (HumanEval {{q_he_27}} versus {{q_he_9}}, {{q_he_p}}) and
hard questions without thinking (MMLU-Pro {{q_pro_off_27}} versus {{q_pro_off_9}}, {{q_pro_off_p}}). After
Holm correction for {{q_nsets}} sets, no individual difference remains significant (smallest {{q_min_holm}}),
because the sets are small (13–250 questions). But the direction repeats: if all sets are pooled, excluding the repeats
with thinking, only 27B answered correctly in {{pool27}} pairs and only 9B in {{pool9}} ({{pool_p}}). Hypothesis H15
is confirmed overall, but the size of the difference depends on the task. In grade-school math (GSM8K {{q_gsm_off_27}}
versus {{q_gsm_off_9}}, MGSM), instructions in Russian ({{q_ife_27}} versus {{q_ife_9}}), and MMLU knowledge, the difference is small.
27B gains most in code, in hard questions, and in the second turn of working with tools
({{q_mt_27}} versus {{q_mt_9}}).

**Thinking (H13).** I ran GSM8K and MMLU-Pro on the first 30 questions once more in thinking mode.

**Table 11.** Accuracy and median time with and without thinking on the same questions.

<!-- code: thinking -->

**Interpretation.** Thinking multiplies the time: on MMLU-Pro the median for 27B rises from {{th_pro_toff27}} to
{{th_pro_ton27}} s, for 9B from {{th_pro_toff9}} to {{th_pro_ton9}} s. H13 is confirmed. Accuracy rises at the same time
(MMLU-Pro for 27B {{th_pro_off27}} → {{th_pro_on27}}, for 9B {{th_pro_off9}} → {{th_pro_on9}}), but on 30 questions
the difference is not significant. An important observation: 9B thinks longer, so with thinking it answers more slowly than 27B,
even though it generates twice as fast (Section 5.13).

**English and Russian (H16).** MGSM provides the same 150 problems in two languages, so the comparison is paired.
MMLU and Global-MMLU contain different questions and serve only to confirm the direction.

**Table 12.** Accuracy in English and Russian.

<!-- code: language -->

**Interpretation.** In Russian both models do worse: 27B {{ru_en27}} → {{ru_ru27}} ({{ru_p27}}), 9B {{ru_en9}} →
{{ru_ru9}} ({{ru_p9}}). For 9B the difference is significant; for 27B it is in the same direction but does not reach significance. MMLU shows
the same direction (27B {{mm_en27}} → {{mm_ru27}}, 9B {{mm_en9}} → {{mm_ru9}}). H16 is partially confirmed: Russian
lags by {{ru_gap27}}–{{ru_gap9}} pp, and the larger model does not close this gap.

### 5.11 Tools and structured output (H14)

For an agent, it is important not only to answer but also to call tools: choose the right one, build valid JSON, and
fill in the arguments. The `tools` block tests a single call, `tools_multiturn` the second turn (using the tool
result or fixing the arguments after an error), and `structured` the extraction of fields into JSON by schema and in free
text.

**Table 13.** Fraction of fully correct calls and answers with a 95% Wilson interval.

<!-- code: tools -->

**Interpretation.** Both models make single calls without errors: {{tl27}} and {{tl9}} (lower bound of the interval
{{tl_lo}}). H14 is confirmed. A difference appears in the second turn: 27B {{mt27}}, 9B {{mt9}}. So for simple
commands 9B is enough, while for multi-step agents 27B is more reliable.

### 5.12 Rechecking answers truncated by the length cap (H17)

In the original run, the answer was capped at 700–800 tokens without thinking and 3500–4000 with thinking. A truncated
answer contains no final result and was scored as an error. If there is a lot of truncation, accuracy is underestimated, and unevenly so:
9B thinks longer and hits the cap more often. Stage 5 rechecked all {{cap_cut}} truncated answers in the sets
where the answer is expected to be extended, following the rule in Section 3.7.

**Table 14.** Accuracy before and after lifting the cap: truncated, rechecked, unresolved; lower and upper bound.

<!-- code: cap_rerun -->

**Interpretation.** Of the {{cap_cut}} truncated answers, {{cap_res}} were resolved, {{cap_unres}} remained unresolved, and only
{{cap_again}} hit the new cap as well. The cap underestimated the accuracy of both models. The strongest effect was on 9B in
MMLU-Pro with thinking: {{cap_old_pro_on_9}} with the old cap, from {{cap_lo_pro_on_9}} to {{cap_hi_pro_on_9}} with
the higher one. H17 is confirmed. The conclusion about which model is more accurate did not change in any set (Table 10 already
uses the new figures).

### 5.13 How long to wait for an answer in practice (Q4)

The last question is how long the user waits for an answer on typical tasks. Table 15 gives the median time of one
request by set, for 27B with MTP.

**Table 15.** Median request time, seconds.

<!-- code: waits -->

**Interpretation.** Without thinking, 9B answers 1.5–3 times faster: a tool call takes {{w_tools9}} s versus
{{w_tools27}} s, a HumanEval task {{w_he9}} versus {{w_he27}} s. With thinking it is the other way around: on MMLU-Pro the median for 9B is
{{w_pro_th9}} s versus {{w_pro_th27}} s for 27B, because 9B writes much longer reasoning. Two
parallel requests (`--parallel 2`) give a combined {{par27}} tok/s for 27B instead of {{par27s}} and {{par9}} for 9B instead of
{{par9s}}: each answer is slightly slower, but together they are faster.

## 6. Effect of the power mode (pilot experiment, H18)

This section is separated from the main analysis because the data were obtained under different conditions. The first {{lp_rows}}
requests to 27B (December 3, {{lp_from}}–{{lp_to}}) did not run in the main mode. At first the Mac was running on battery, and the
`pmset -g log` journal shows that Low Power Mode was on (`powermode 1`). I noticed this from the
unusually low speed and went step by step from battery in High Power mode and mains power in automatic mode
to mains power in High Power mode, repeating the same tests. All subsequent stages ran only in this mode. The pilot
was not discarded: in it the same task was recorded in different modes, and this is a direct measurement for hypothesis H18.

<!-- code: power_pilot -->

**Interpretation.** On the same task, 27B generates {{pw_lp}} tok/s in Low Power Mode
(n = {{pw_lp_n}}) and {{pw_hp}} tok/s on mains power in High Power mode (n = {{pw_hp_n}}), that is, {{pw_ratio}} times
faster ({{pw_p}}). Prefill: {{pw_pp_lp}} versus {{pw_pp_hp}} tok/s. Hypothesis H18 is confirmed, and this is
the strongest effect in the entire study, stronger than any engine setting. The mechanism is the same as in Section 5.1:
in Low Power Mode macOS lowers GPU and memory frequencies, and decode speed is determined precisely by memory
bandwidth. A practical rule: work with a local model on mains power or with Low Power Mode turned
off, and check this before any measurement (`pmset -g batt`, `pmset -g custom`).

## 7. Discussion

The results add up to a single picture in which the main resource is memory.

**Memory bandwidth sets decode speed.** Both models deliver {{share27}}–{{share9}} of the theoretical
ceiling $B/S$. Therefore speed is determined by file size, not by settings: the KV cache, batch size, mmap, or
a copy in RAM change it by a few percent. The ceiling can be circumvented in two ways: shrink the file or produce
several tokens per read of the weights, as MTP does ({{mtp_chg}} for 27B).

**Compute sets prefill speed.** It is constant across prompt length and roughly proportional to the number of
parameters. For agents with a long system prompt, this is what determines the first-turn delay
({{tt14k27_min}} min for 27B), while the prefix cache makes the following turns almost instantaneous.

**Memory capacity sets the context ceiling.** 27B on 24 GB runs with {{free_min27}}–{{free_med27}}% of free memory, and this
does not slow down decode (H2 refuted), but it limits the context to {{ctx27}}k tokens.

**Energy per token**, at almost identical power, is inversely proportional to speed.

**The power mode** changes GPU and memory frequencies and therefore affects everything at once; it is the strongest factor.

**Quality** depends on model size where reasoning, writing code, or a multi-step dialogue with
tools is required, and hardly depends on it for simple tasks. Thinking mode improves accuracy, but for 9B at the cost of
such long reasoning that its speed advantage disappears.

## 8. Limitations

- **One machine, one quant per model.** The results apply to the M4 Pro 24 GB and to the chosen GGUF files. Other
  quants, the MLX engine, and a raised GPU memory limit were not tested.
- **Benchmark subsamples.** The quality sets are subsamples of 13–250 questions. They cannot distinguish individual differences smaller than about
  10 pp (Appendix B), so the conclusions about accuracy rely on the consistency of the direction rather than
  on individual tests.
- **The order of models was not randomized.** 27B always went first and 9B second, on the same day. The safeguards (ABBA within
  blocks, the `sustained` block, the memory log) show that drift is small, but it is not entirely ruled out.
- **IFEval-ru, tools, and JSON** are my own sets modeled on published ones, not the official ones. Sentence splitting
  in IFEval-ru is simplified.
- **Rechecking truncated answers** uses new random answers of the same "long" type, not the same
  answers. The estimate is unbiased but has its own randomness; unresolved answers are accounted for by the bounds.
- **Energy** was measured in short series: good for orders of magnitude, not for exact percentages.
- **macOS background activity** was not fully controlled. Therefore each request records page-ins, swap, and GPU load, and
  known periods of background load are excluded.
- **The filler text** for long prompts (`bench2.py`, `FILLER`) is a working document of mine and is not published.
  Prompt lengths in tokens are recorded in the data, and any Russian text of the same length will do for replication.
- **Official results** for the models were obtained at full precision, with thinking, and without strict caps. Only
  MMLU-Pro for 9B is directly comparable (Appendix C).

## 9. Conclusions and recommendations

1. **Decode speed is determined by the model file size.** On the M4 Pro both models use
   {{share27}}–{{share9}} of memory bandwidth, and 9B is {{r_dec}} times faster than 27B even with MTP.
2. **The memory shortage of 27B does not slow down decode but limits the context** to {{ctx27}}k tokens
   (at least {{ctx9}}k for 9B).
3. **The default settings are close to optimal.** Only CPU offload and the 4 SDK slots do significant harm; KV q8,
   batch size, and a copy of the weights in RAM do not affect speed.
4. **27B is more accurate overall, but noticeably so only in code, hard questions, and multi-step tool use.** In grade-school
   math, instructions, and MMLU knowledge, the difference is small.
5. **Thinking mode erases the speed advantage of 9B.**
6. **Russian lags behind English by 4–5 pp for both models.**
7. **Low Power Mode halves the speed.**

**Which model for which task.**

| Task | Model | Rationale |
|---|---|---|
| Chat, explanations, letters in Russian | 9B | accuracy without a significant difference (MMLU-ru {{q_mmlu_ru_27}} / {{q_mmlu_ru_9}}, instructions {{q_ife_27}} / {{q_ife_9}}), {{r_dec}} times faster |
| Grade-school math, short solution | 9B | GSM8K {{q_gsm_off_27}} / {{q_gsm_off_9}}, MGSM in Russian {{q_mgsm_ru_27}} / {{q_mgsm_ru_9}} |
| Hard questions without thinking | 27B | MMLU-Pro {{q_pro_off_27}} / {{q_pro_off_9}} ({{q_pro_off_p}}) |
| Hard tasks with thinking | 27B | comparable accuracy, but 27B answers faster (median {{w_pro_th27}} s versus {{w_pro_th9}} s) |
| Code | 27B | HumanEval {{q_he_27}} / {{q_he_9}} ({{q_he_p}}) |
| Agent with tools, several steps | 27B | second turn {{mt27}} versus {{mt9}}; but the first turn with a 14k prompt takes {{tt14k27}} s versus {{tt14k9}} s |
| Long documents (over 40k tokens) | 9B | 27B is limited to {{ctx27}}k, 9B works up to {{ctx9}}k |
| Working on battery | 9B | {{r_j}} times less energy per token |

**Settings I recommend fixing.**
- Loading: `lms load <model> -c 32768 --gpu max --parallel 1`, plus `--speculative-draft-mtp` for 27B.
- 27B: MTP on, draft length 3–4; context no more than {{ctx27}}k.
- All layers on the GPU, flash attention on; a q8 KV cache if a long context is needed.
- For agents: do not change the beginning of the system prompt between turns, so that the cache works.
- For reproducible answers: temperature 0.
- Work on mains power or with Low Power Mode turned off.

## Appendix A. Summary of hypotheses

| No. | Hypothesis | Result | Conclusion |
|---|---|---|---|
| H1 | Decode is limited by memory bandwidth | {{share27}} and {{share9}} of the ceiling; speed ratio ≈ size ratio | confirmed |
| H2 | Page-ins of weights slow down decode | regression: {{fe_pagein_p}}; RAM versus mmap {{mmap27_chg}} ({{mmap27_p}}) | refuted |
| H3 | Prefill is compute-bound | speed {{pp_min27}}–{{pp_max27}} tok/s at 0.5–16k; R² = {{tt_r227}} | confirmed |
| H4 | MTP speeds up decode | {{mtp_chg}}, {{mtp_p}} | confirmed |
| H5 | MTP slows down prefill | {{mtp_pp_chg}}, {{mtp_pp_p}} | confirmed, weak effect |
| H6 | Draft length matters | {{d1_tps}} → {{d4_tps}} tok/s | confirmed |
| H7 | The prompt cache does not work | {{pfx_cold27}} s → {{pfx_new27}} s | refuted |
| H8 | KV q8 slows down prefill | {{kv_pre27}} (27B), {{kv_pre9}} (9B) | refuted |
| H9 | Batch size affects prefill | {{batch_pre27}} and {{batch_pre9}} | refuted |
| H10 | Flash attention can be turned off | 27B: out of memory at 32k | refuted |
| H11 | Measurement order distorts the comparison | "round" factor not significant in any of the {{abba_n}} blocks (p ≥ {{abba_minp}}) | refuted |
| H12 | Overheating under sustained load | trend {{heat_p27}} (27B), {{heat_p9}} (9B) | refuted |
| H13 | Thinking multiplies response time | MMLU-Pro: {{th_pro_toff27}} → {{th_pro_ton27}} s (27B) | confirmed |
| H14 | Simple tool calls are reliable | {{tl27}} and {{tl9}} | confirmed |
| H15 | 27B is more accurate than 9B | pooled {{pool27}} versus {{pool9}} pairs, {{pool_p}}; per set not significant after Holm | confirmed overall |
| H16 | Russian is worse than English | 9B: {{ru_p9}}; 27B: {{ru_p27}} | partially confirmed |
| H17 | The length cap underestimates accuracy | 9B MMLU-Pro with thinking {{cap_old_pro_on_9}} → {{cap_lo_pro_on_9}} | confirmed |
| H18 | Low Power Mode reduces speed | by a factor of {{pw_ratio}}, {{pw_p}} | confirmed |

## Appendix B. Statistical power

For each block: the number of observations, the half-width of the 95% interval, and the minimum detectable effect (MDE) when
comparing two groups of the same size (Section 3.7). For accuracy, the MDE is given as a proportion: 0.10 means 10 pp.

<!-- code: mde -->

## Appendix C. Comparison with official results

The official figures are taken from the model cards on Hugging Face. They were obtained at full precision, with thinking, and
with almost no limit on answer length. The 27B card contains none of my sets. For 9B, only
MMLU-Pro with thinking is directly comparable.

<!-- code: official -->

**Interpretation.** Our 9B result on MMLU-Pro with thinking is below the official one, but on 30 questions the interval
is wide, and the official figure falls within it. Possible reasons for the difference: the 4-bit quant, a subsample of three
categories, the 16,384-token cap, and unresolved answers counted as errors.

## Appendix D. Computer configuration

<!-- code: environment -->

## Appendix E. Reproduction, files, and sources

**Repository structure.**

| Path | Contents |
|---|---|
| `analysis_ru.ipynb`, `analysis_en.ipynb` | this document in Russian and English |
| `bench/` | measurement scripts (stages 0–5) and load verification |
| `analysis/` | data loading and statistics (`nb_helpers.py`, `nb_summary.py`), numbers for the text (`values.py`), cells (`cells.py`), texts (`paper_*.md`), and the build (`build_paper.py`) |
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

**Sources.**
- Cobbe K. et al. Training Verifiers to Solve Math Word Problems (GSM8K). arXiv:2110.14168, 2021.
- Shi F. et al. Language Models are Multilingual Chain-of-Thought Reasoners (MGSM). arXiv:2210.03057, 2022.
- Hendrycks D. et al. Measuring Massive Multitask Language Understanding (MMLU). ICLR 2021.
- Singh S. et al. Global MMLU: Understanding and Addressing Cultural and Linguistic Biases. arXiv:2412.03304, 2024.
- Wang Y. et al. MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark. NeurIPS 2024.
- Chen M. et al. Evaluating Large Language Models Trained on Code (HumanEval). arXiv:2107.03374, 2021.
- Zhou J. et al. Instruction-Following Evaluation for Large Language Models (IFEval). arXiv:2311.07911, 2023.
- Patil S. et al. Berkeley Function Calling Leaderboard (BFCL), 2024.
- McNemar Q. Note on the sampling error of the difference between correlated proportions. Psychometrika, 1947.
- Holm S. A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 1979.
- Wilson E. B. Probable inference, the law of succession, and statistical inference. JASA, 1927.
- Welch B. L. The generalization of Student's problem when several different population variances are involved. Biometrika, 1947.
- MacKinnon J., White H. Some heteroskedasticity-consistent covariance matrix estimators (HC3). Journal of Econometrics, 1985.
- Model cards for Qwen3.8-27B and Qwen3.5-9B on Hugging Face; unsloth documentation on Qwen3.8 quants.
- llama.cpp issue #22384 and LM Studio issue #1818 (prompt cache in hybrid models), the basis for hypothesis H7.
