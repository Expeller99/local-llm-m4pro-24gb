# Local models on a MacBook Pro M4 Pro with 24 GB of memory: the model table

## Purpose

The main study (`analysis_en.ipynb`) compares two models, Qwen3.8-27B and Qwen3.5-9B, and its text rests on the
specific numbers of that comparison. A reader choosing a model for the same class of computer also needs a more general
answer: how a new model relates to the ones already measured in speed, memory, energy and accuracy. This notebook gives
that answer for any number of models. It automatically includes every model of the registry `bench/models.toml` that
has data. No model is named in the code: names, sizes, chart colours and the acceleration method come from the registry.

The measurement method is that of the main study (Section 3 of the paper): the same tasks, the same conditions (mains
power, High Power mode, no background load) and the same rules for excluding failed loads. Each model contributes one
data set: the rows of its last finished `bench/suite.py` run, or, if there is none, the paper's rows.

**How to add a model.** Add an entry to `bench/models.toml`, check it with
`python3 bench/suite.py <key> --dry-run` (a dry run without LM Studio) and run the full suite:
`uv run -q --with lmstudio python bench/suite.py <key>`. Then rebuild this notebook with
`python analysis/build_paper.py --target models --execute`; the new model appears in every table and figure.

<!-- code: lb_setup -->

## 1. Summary for choosing a model

Choosing a model usually comes down to two quantities: how long the answer takes and how often it is wrong. The summary
therefore starts with them; the other measures (energy, context, file size) are given as constraints.

- **Time of a typical agent answer** is the time to first token on a 14k-token prompt (the size of an agent's first
  turn with a long system prompt) plus the time to generate a 500-token answer:
  $t = t_{\text{TTFT}}(14\,000) + 500 / v_{\text{decode}}$. Here $t_{\text{TTFT}}$ comes from the linear dependence of the
  time to first token on prompt length (Section 5.4 of the paper), and $v_{\text{decode}}$ is the decode speed in the
  everyday load. A repeated turn with the same prompt takes a fraction of a second thanks to the prompt cache
  (Section 5.6 of the paper), so this quantity describes the worst case, the first turn.
- **Mean accuracy** is the mean share of correct answers over the main sets shared by every model (each set has the
  same weight). The bracket gives the bootstrap 95% confidence interval (Section 3.4).
- **Energy per answer** is the energy of the whole computer for the same typical turn:
  $E = 14\,000 \cdot e_{\text{prefill}} + 500 \cdot e_{\text{decode}}$, where $e$ is joules per token from the power block.
- **The Pareto frontier** holds the models that cannot be replaced by another model that is both faster and at least as
  accurate. A model off the frontier loses to some model on both measures at once, so a sensible choice is made among
  frontier models, and the position on the frontier depends on what matters more in a given task: waiting time or the
  number of errors.

<!-- code: lb_choice -->

## 2. Speed, memory and energy

Decode speed on this computer is limited by memory bandwidth: for every token the model reads all its weights (a
mixture-of-experts, MoE, model only the active part). The theoretical ceiling is therefore
$v_{\max} = 273\ \text{GB/s} \,/\, S$, where $S$ is the gigabytes read per token. The share of the ceiling shows how
close the engine is to the hardware limit; speculative decoding (MTP or a draft model) can exceed it, because one read of
the weights checks several guessed tokens.

Speed in tokens per second is not comparable across model families: different tokenizers put different amounts of text
into one token. The table therefore also gives **characters per second**: $v_{\text{chars}} = v_{\text{decode}} \cdot \bar c$,
where $\bar c$ is the median number of answer characters per generated token in the speed tests (the same tasks for
every model, thinking off). Within one family both quantities behave alike; across families characters are the sounder
basis.

Each speed comes with a 95% confidence interval of the mean (t distribution); no p-values are given for speed, since with
this number of repeats the intervals are narrow and show directly whether the models can be told apart.

<!-- code: lb_speed -->

<!-- code: lb_speed_fig -->

## 3. Accuracy

### 3.1 Accuracy by set

Every model answers the same items with the same answer-length caps and the recommended sampling parameters (the sets
are described in Section 3.5 of the paper). Answers cut by the length cap are re-asked with a large cap (the `bench6`
block, Section 5.12 of the paper). An answer that could not be obtained in full counts as an error; this is a
conservative estimate. The sets fall into three families:

- **main**: thinking off; the mean accuracy and the ranks are computed on it;
- **with thinking**: the same tasks in thinking mode; there are fewer items (30), and the result depends on the main
  family, so the multiple-comparison correction is computed for it separately;
- **extra**: small sets or sets where both models are close to 100% (needle in a haystack, single tool calls, JSON,
  real tasks); they are shown but do not enter the ranks.

<!-- code: lb_quality -->

<!-- code: lb_sets_fig -->

### 3.2 Do the models differ at all

With more than two models, comparing every pair at once raises the risk of finding a chance "difference". So for each
set the overall hypothesis "all models are equally accurate" is tested first, with Cochran's Q test, the generalisation
of McNemar's test to $k$ models answering the same $n$ items:

$$Q = \frac{(k-1)\left[k \sum_j C_j^2 - N^2\right]}{kN - \sum_i R_i^2},$$

where $C_j$ is the number of correct answers of model $j$, $R_i$ the number of models that answered item $i$ correctly,
and $N$ the total number of correct answers. Under the hypothesis $Q$ follows $\chi^2$ with $k-1$ degrees of freedom.
The p-values are Holm-adjusted within each family of sets. With two models Cochran's test equals the asymptotic McNemar
test.

<!-- code: lb_cochran -->

### 3.3 Pairwise comparisons

For each pair of models and each set the exact McNemar test is applied to the items both models answered: only the
discordant items count ($b$ items solved only by model A, $c$ only by B), and with equal accuracy
$b \sim \text{Binomial}(b + c, 1/2)$. The multiple-comparison correction is made in two ways:

- **Holm** controls the probability of at least one false claim in the whole family; the claim "A is more accurate
  than B" is based on it;
- **Benjamini–Hochberg (BH)** controls the expected share of false claims among those made; it is milder and suits an
  exploratory look.

If a set still has answers cut by the cap and not re-run, the claim is checked on the two extreme bounds: every such
answer counted for A, and every one counted for B. "A is more accurate" is accepted only if it holds on the bound least
favourable to A (after the same Holm correction); otherwise the table says "unclear".

<!-- code: lb_pairs -->

### 3.4 Ranks with their uncertainty

A single "the model is first" ignores that the sets are finite. The rank is therefore estimated by the bootstrap: the
items of every set are redrawn with replacement (10,000 repeats, the same items for every model so that the comparison
stays paired), and for each draw the mean accuracy over the sets and the ranks of the models are computed. The table
gives the rank on the original data and its 95% interval. "1–3" means that the model's first place is not separated
from third, and calling it "the best" is not supported. The figure shows the pairwise differences of mean accuracy;
pairs whose 95% interval of the difference excludes zero are in bold.

The mean accuracy over several sets is more sensitive than a single set: a small difference of the same sign repeated in
several sets can be significant on average even when no single set reaches significance after the correction.

<!-- code: lb_ranks -->

### 3.5 What difference each set can detect

No significant difference does not mean the models are equal: the set may be too small. For each set the minimum
detectable difference of a paired comparison is given (5% level, 80% power):

$$\text{MDE} \approx (z_{0.975} + z_{0.8}) \sqrt{\psi / n},$$

where $n$ is the number of common items and $\psi$ the mean, over pairs of models, of the share of items the two models
answered differently (at least 0.05). A difference smaller than the MDE is not resolved by the set, and no "the models
are equal" claim is made on it.

<!-- code: lb_mde -->

## 4. Skipped tests

Not every test applies to every model: a model may lack speculative decoding, tool calling or a switchable thinking
mode, and the MLX engine does not support some llama.cpp settings. The suite skips such blocks and records the reason.
The table shows which data each model lacks; "✓" means the block was run.

<!-- code: lb_missing -->

## 5. Limitations

- All measurements come from one computer (M4 Pro, 24 GB, 273 GB/s); on machines with another memory bandwidth the
  absolute speeds differ, while the ratios between models hold as long as the models fit in memory.
- Models with different tokenizers are compared on speed in characters, not tokens; the answer-length caps are set in
  tokens, so a model with "short" tokens is cut earlier. The re-run of cut answers partly removes this difference.
- For MoE models the speed ceiling is estimated from the active parameters; the actual reads are larger (shared layers
  and the router are read for every token), so their share of the ceiling is overstated.
- The mean accuracy weighs the sets equally; the choice of sets defines what counts as the "best" model. For a specific
  task the corresponding set in Section 3.1 is the more reliable guide.
