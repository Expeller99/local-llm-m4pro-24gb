"""Code cells of the paper notebooks (analysis_ru.ipynb, analysis_en.ipynb).

The text files paper_ru.md / paper_en.md place a cell with a line `<!-- code: name -->`; build_paper.py inserts the
source below. The same code serves both languages: every label goes through L("русский", "English").
"""

CELLS: dict[str, str] = {}


def cell(name: str, src: str) -> None:
    CELLS[name] = src.strip("\n")


# ----------------------------------------------------------------------------------------------------------- setup
cell("setup", """
import sys; sys.path.insert(0, "analysis")
%matplotlib inline
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib, matplotlib.pyplot as plt, matplotlib.dates as mdates
from scipy import stats
import statsmodels.api as sm, statsmodels.formula.api as smf
from IPython.display import display
from nb_helpers import *
import nb_summary as S
import models as MD                               # model names, colours and sizes from bench/models.toml
LANG = "__LANG__"                                 # language of this notebook's tables and figures
set_lang(LANG); style()
pd.set_option("display.max_columns", 30); pd.set_option("display.width", 200)

RAW = load_all(with_9b=True)                     # every request to a model, both models, every power condition
ALL = RAW[RAW.load_valid.astype(bool)].copy()    # without loads that LM Studio silently respawned (Section 3.4)
MAIN = ALL[ALL.power_condition.eq("ac_highpower")].copy()   # main analysis: mains power, High Power mode
SPEED = MAIN[~MAIN.interfered].copy()            # speed: also without the windows of known background load
SPEED["mtp_on"] = SPEED.draft_total.fillna(0) > 0
SPEED["cfg"] = S.cfg_of(SPEED.model, SPEED.mtp_on)   # "27B · MTP", "27B · без MTP", "9B"
PAPER = MD.paper_keys()                          # the two models compared in this paper
M27, M9 = PAPER
MCOL = {m: MD.color(m) for m in PAPER}           # one colour per model in every figure
MN = {m: MD.name(m) for m in PAPER}
K = S.collect(RAW)                               # all numbers quoted in the text come from here
print(L(f"Запросов к моделям: {len(RAW)}; исключено (подменённая загрузка или известный сбой): {len(RAW) - len(ALL)}; "
        f"основной анализ (сеть, высокая мощность): {len(MAIN)}; из них для скорости (без фоновой нагрузки): {len(SPEED)}.",
        f"Requests to the models: {len(RAW)}; excluded (respawned load or known fault): {len(RAW) - len(ALL)}; "
        f"main analysis (mains, High Power): {len(MAIN)}; of these for speed (no background load): {len(SPEED)}."))
""")

cell("design_counts", """
STAGE = {"results/battery_lowpower/runs.jsonl": "0", "results/power_switch/bench2.jsonl": "0",
         "results/runs.jsonl": "1", "results/bench2.jsonl": "1", "results/bench4.jsonl": "2",
         "results/qwen3.5-9b/runs.jsonl": "3", "results/qwen3.5-9b/bench2.jsonl": "3", "results/qwen3.5-9b/bench4.jsonl": "3",
         "results/bench5.jsonl": "4", "results/qwen3.5-9b/bench5.jsonl": "4"}
# rows written before the switch to mains + High Power (until 04:49) belong to the pilot, whatever file they are in
t = RAW.assign(stage=np.where(RAW.power_condition.ne("ac_highpower"), "0", RAW.file.map(STAGE)), model=RAW.model.map(MN), cond=RAW.power_condition.map(cond_name))
t = (t.groupby(["stage", "file", "model", "cond"])
      .agg(n=("ts", "size"), start=("ts", "min"), end=("ts", "max")).reset_index())
t["start"], t["end"] = t.start.dt.strftime("%d.%m %H:%M"), t.end.dt.strftime("%H:%M")
t.columns = [L("этап", "stage"), L("файл данных", "data file"), L("модель", "model"), L("условие питания", "power condition"),
             L("запросов", "requests"), L("начало", "start"), L("конец", "end")]
display(t.set_index(t.columns[:4].tolist()))
""")

# ----------------------------------------------------------------------------------------------- 5.1 decode ceiling
cell("decode_ceiling", """
dec = SPEED[SPEED.block.isin(["decode_repeat", "llamabench"]) & SPEED.decode_tps.notna() & (SPEED.completion_tokens >= 100)
            & (SPEED.block.ne("llamabench") | SPEED.test.astype(str).str.startswith("tg"))]
lab = {"decode_repeat": L("ответ ~300 токенов", "~300-token answer"), "llamabench": "llama-bench tg128/tg512"}
groups, colors = [], []
for cfg in ["27B · без MTP", "27B · MTP", "9B"]:
    for blk in ("llamabench", "decode_repeat"):
        s = dec[(dec.cfg == cfg) & (dec.block == blk)].decode_tps
        if len(s):
            groups.append((f"{cfg_name(cfg)} · {lab[blk]}", s)); colors.append({"27B · MTP": PAL[0], "27B · без MTP": PAL[1], "9B": PAL[2]}[cfg])
fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(groups) + 1.7))
dots_ci(ax, groups, colors)
for size, name in ((S.SIZE_GB[m], S.NAME[m]) for m in PAPER):
    x = S.BW / size
    ax.axvline(x, color=BASE, linewidth=1, linestyle="--", zorder=1)
    ax.annotate(L(f"потолок {name}: {x:.0f}", f"{name} ceiling: {x:.0f}"), (x, 1), xycoords=("data", "axes fraction"),
                xytext=(3, -2), textcoords="offset points", fontsize=9, color=INK2, va="top")
ax.set_xlim(0, S.BW / S.SIZE_GB[M9] * 1.12); ax.set_xlabel(L("генерация, токенов в секунду", "decode, tokens per second"))
header(fig, L("Рисунок 1. Скорость генерации и потолок пропускной способности памяти",
              "Figure 1. Decode speed and the memory-bandwidth ceiling"),
       L("точка — запрос, черта — среднее, линия — 95% ДИ; пунктир — 273 ГБ/с ÷ размер файла модели",
         "dot = request, tick = mean, line = 95% CI; dashed = 273 GB/s ÷ model file size"))
show(fig)
t = describe(dec.assign(cfg=dec.cfg.map(cfg_name), block=dec.block.map(block_name)), ["cfg", "block"], "decode_tps")[["n", "mean", "ci95_lo", "ci95_hi", "cv_%"]]
plain = dec[dec.block.eq("llamabench") & ~dec.mtp_on].groupby("model").decode_tps.mean()
t2 = pd.DataFrame({L("размер файла, ГБ", "file size, GB"): [S.SIZE_GB[m] for m in plain.index],
                   L("потолок, ток/с", "ceiling, tok/s"): [S.BW / S.SIZE_GB[m] for m in plain.index],
                   L("измерено без MTP, ток/с", "measured without MTP, tok/s"): plain.values,
                   L("эффективная ПС, ГБ/с", "effective bandwidth, GB/s"): [plain[m] * S.SIZE_GB[m] for m in plain.index],
                   L("доля потолка", "share of ceiling"): [plain[m] * S.SIZE_GB[m] / S.BW for m in plain.index]},
                  index=[MN[m] for m in plain.index])
table(t); table(t2)
""")

# ----------------------------------------------------------------------------------------------- 5.2 memory
cell("memory_scatter", """
g = SPEED[SPEED.model.eq(M27) & (SPEED.completion_tokens >= 100) & SPEED.decode_tps.notna() & SPEED.pagein_mb_per_s.notna()].copy()
fig, ax = plt.subplots(figsize=(9, 4.8))
for on, col, name in ((False, PAL[1], L("MTP выключен", "MTP off")), (True, PAL[0], L("MTP включён", "MTP on"))):
    s = g[g.mtp_on == on]
    ax.scatter(s.pagein_mb_per_s, s.decode_tps, s=26, color=col, alpha=0.6, edgecolor=SURF, linewidth=0.8, zorder=3,
               label=f"{name} (n = {len(s)})")
ax.set_xlabel(L("подкачка с диска во время запроса, МБ/с", "page-ins from disk during the request, MB/s"))
ax.set_ylabel(L("генерация, токенов/с", "decode, tokens/s")); ax.set_xlim(left=0); ax.set_ylim(bottom=0)
r = stats.spearmanr(g.pagein_mb_per_s, g.decode_tps)
header(fig, L("Рисунок 2. Подкачка с диска и скорость генерации, Qwen3.8-27B", "Figure 2. Page-ins and decode speed, Qwen3.8-27B"),
       L(f"запросы с ответом ≥ 100 токенов; Спирмен ρ = {r.statistic:.2f} (p = {r.pvalue:.2g}) без поправок",
         f"requests with ≥ 100 answer tokens; Spearman ρ = {r.statistic:.2f} (p = {r.pvalue:.2g}), unadjusted"), legend=ax)
show(fig)
""")

cell("memory_regression", """
m = g.assign(mtp=g.mtp_on.astype(int))[["decode_tps", "pagein_mb_per_s", "swap_mb_per_s", "mem_free_pct",
                                        "completion_tokens", "prompt_tokens", "block", "mtp"]].dropna()
fe = smf.ols("decode_tps ~ pagein_mb_per_s + swap_mb_per_s + mem_free_pct + np.log(completion_tokens)"
             " + np.log(prompt_tokens) + mtp + C(block)", data=m).fit(cov_type="HC3")
names = {"pagein_mb_per_s": L("подкачка, на 1 МБ/с", "page-ins, per 1 MB/s"),
         "swap_mb_per_s": L("своп-трафик, на 1 МБ/с", "swap traffic, per 1 MB/s"),
         "mem_free_pct": L("свободная RAM, на 1 п.п.", "free RAM, per 1 pp"),
         "np.log(completion_tokens)": L("log(токенов ответа)", "log(answer tokens)"),
         "np.log(prompt_tokens)": L("log(токенов промпта)", "log(prompt tokens)"), "mtp": L("MTP включён", "MTP on")}
ci = fe.conf_int()
t = pd.DataFrame({"coef": fe.params[list(names)], "ci95_lo": ci.loc[list(names), 0], "ci95_hi": ci.loc[list(names), 1],
                  "p": fe.pvalues[list(names)]}).rename(index=names)
t.index.name = L("предиктор", "predictor")
table(t, 4)
print(L(f"n = {int(fe.nobs)}, R² = {fe.rsquared:.3f}; фиксированные эффекты блока ({m.block.nunique()} блоков) в таблице не показаны; "
        "стандартные ошибки HC3.",
        f"n = {int(fe.nobs)}, R² = {fe.rsquared:.3f}; block fixed effects ({m.block.nunique()} blocks) not shown; HC3 standard errors."))
""")

cell("memory_variants", """
mv = SPEED[SPEED.block.eq("memory") & SPEED.variant.notna() & SPEED.kind.isin(["decode", "prefill"])]
VN = {"A_mmap_ctx32k": L("A: веса через mmap, 32k", "A: weights via mmap, 32k"),
      "B_ram_ctx32k": L("B: веса копией в RAM, 32k", "B: weights copied to RAM, 32k"),
      "C_ram_ctx16k_kvq8": L("C: RAM, 16k, KV q8", "C: RAM, 16k, KV q8"),
      "D_mmap_ctx8k": L("D: mmap, 8k", "D: mmap, 8k")}
rows = []
for (m, v), s in mv.groupby(["model", "variant"]):
    d, p = s[s.kind.eq("decode")], s[s.kind.eq("prefill")]
    rows.append({L("модель", "model"): MN[m], L("вариант", "variant"): VN.get(v, v),
                 "decode_tps": d.decode_tps.mean(), "prefill_tps": p.prefill_tps.mean(),
                 "server_footprint_gb": s.server_footprint_gb.mean(), "server_mapped_file_gb": s.server_mapped_file_gb.mean(),
                 "mem_free_pct": s.mem_free_pct.mean(), "pagein_mb_per_s": d.pagein_mb_per_s.mean(), "n": len(d)})
table(pd.DataFrame(rows).set_index([L("модель", "model"), L("вариант", "variant")]))
""")

cell("memory_timeline", """
mm2 = MAIN[MAIN.mem_free_pct.notna()].sort_values("ts")
fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=True)
for mdl in PAPER:
    s = mm2[mm2.model.eq(mdl)]
    ts = s.ts.reset_index(drop=True)
    gap = np.flatnonzero(ts.diff() > pd.Timedelta("10min"))   # a pause between stages is left blank, not bridged
    for ax, col, k in ((axes[0], "mem_free_pct", 1), (axes[1], "swap_used_mb", 1024)):
        ax.plot(np.insert(ts.to_numpy(), gap, np.datetime64("NaT")), np.insert(s[col].to_numpy(float) / k, gap, np.nan),
                color=MCOL[mdl], linewidth=1.2, label=MN[mdl])
axes[0].axhline(3, color=INK2, linestyle="--", linewidth=1)
for ax in axes:
    ax.set_ylim(0, None)
panel(axes[0], L("свободная память, % (пунктир — защитный порог 3%)", "free memory, % (dashed = 3% safety threshold)")); panel(axes[1], L("занятый своп, ГБ", "swap in use, GB"))
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
axes[1].set_xlabel(L("время, 3 декабря 2026", "time, 3 December 2026"))
header(fig, L("Рисунок 3. Память Mac на протяжении основного эксперимента", "Figure 3. Mac memory over the main experiment"),
       L("сеть, высокая мощность; 27B: 04:50–11:00 и 15:25–17:07, 9B: 11:04–15:25 (этапы 1–4 по порядку)",
         "mains, High Power; 27B: 04:50–11:00 and 15:25–17:07, 9B: 11:04–15:25 (stages 1–4 in order)"), legend=axes[0])
show(fig)
mem = MAIN[MAIN.source.isin(["bench2", "bench4"]) & MAIN.kind.ne("error")]
t = mem.groupby("model").agg(n=("ts", "size"), free_min=("mem_free_pct", "min"), free_med=("mem_free_pct", "median"),
                             swap_max=("swap_used_mb", lambda x: x.max() / 1024), pagein_med=("pagein_mb_per_s", "median"),
                             foot=("server_footprint_gb", "median")).rename(index=MN)
t.columns = ["n", L("свободно RAM: мин., %", "free RAM: min, %"), L("свободно RAM: медиана, %", "free RAM: median, %"),
             L("своп: макс., ГБ", "swap: max, GB"), L("подкачка: медиана, МБ/с", "page-ins: median, MB/s"),
             L("память процесса: медиана, ГБ", "process memory: median, GB")]
table(t, 1)
""")

# ----------------------------------------------------------------------------------------------- 5.3 stability, heat
cell("stability", """
rep = SPEED[SPEED.block.eq("decode_repeat")]
dl = SPEED[SPEED.block.eq("decode_length") & SPEED.decode_tps.notna()]
t = describe(rep.assign(model=rep.model.map(MN)), "model", "decode_tps")[["n", "mean", "sd", "ci95_lo", "ci95_hi", "cv_%"]]
table(t)
t2 = describe(dl.assign(model=dl.model.map(MN)), ["model", "max_tokens"], "decode_tps")[["n", "mean", "ci95_lo", "ci95_hi"]]
table(t2)
rows = []
for mdl, s in dl.groupby("model"):
    r = stats.spearmanr(s.completion_tokens, s.decode_tps)
    rows.append({L("модель", "model"): MN[mdl], "n": len(s), L("ρ Спирмена (длина, скорость)", "Spearman ρ (length, speed)"): r.statistic, "p": r.pvalue})
table(pd.DataFrame(rows).set_index(L("модель", "model")), 3)
""")

cell("sustained", """
su = SPEED[SPEED.block.eq("sustained")].sort_values("ts")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
rows = []
for ax, mdl in zip(axes, PAPER):
    s = su[su.model.eq(mdl)].reset_index(drop=True)
    x = np.arange(1, len(s) + 1)
    lr = stats.linregress(x, s.decode_tps); kt = stats.kendalltau(x, s.decode_tps)
    rows.append({L("модель", "model"): MN[mdl], "n": len(s), L("наклон, ток/с на ответ", "slope, tok/s per answer"): lr.slope,
                 L("95% ДИ наклона ±", "slope 95% CI ±"): 1.96 * lr.stderr, L("τ Кендалла", "Kendall τ"): kt.statistic, "p": kt.pvalue})
    ax.plot(x, s.decode_tps, color=MCOL[mdl], marker="o", ms=6, mec=SURF, mew=1.5, lw=1.6, zorder=3)
    ax.plot(x, lr.intercept + lr.slope * x, color=INK2, ls="--", lw=1.1, zorder=2)
    ax.set_ylim(0, s.decode_tps.max() * 1.2); ax.set_xlabel(L("номер ответа подряд", "answer number in the series"))
    panel(ax, MN[mdl])
axes[0].set_ylabel(L("генерация, токенов/с", "decode, tokens/s"))
header(fig, L("Рисунок 4. Длительная нагрузка: длинные ответы подряд без пауз", "Figure 4. Sustained load: long answers back to back"),
       L("пунктир — линейный тренд; ~800 токенов на ответ", "dashed = linear trend; ~800 tokens per answer"))
show(fig)
table(pd.DataFrame(rows).set_index(L("модель", "model")), 3)
""")

# ----------------------------------------------------------------------------------------------- 5.4 prefill
cell("prefill", """
ps = SPEED[SPEED.block.eq("prefill_sizes") & (SPEED.completion_tokens <= 8) & SPEED.ttft_s.notna()]
fig, ax = plt.subplots(figsize=(9, 4.3))
rows = []
for mdl, s in ps.groupby("model"):
    t = s.groupby("target_tokens").prefill_tps.agg(["mean", lambda x: ci_mean(x)[1], lambda x: ci_mean(x)[2]])
    t.columns = ["mean", "lo", "hi"]
    ax.plot(t.index, t["mean"], color=MCOL[mdl], marker="o", ms=8, mec=SURF, mew=2, lw=2, label=MN[mdl], zorder=3)
    ax.fill_between(t.index, t.lo.fillna(t["mean"]), t.hi.fillna(t["mean"]), color=MCOL[mdl], alpha=0.15, linewidth=0)
    lr = stats.linregress(s.prompt_tokens, s.ttft_s)
    rows.append({L("модель", "model"): MN[mdl], "n": len(s), "a, " + L("с", "s"): lr.intercept, "v, " + L("ток/с", "tok/s"): 1 / lr.slope,
                 "R²": lr.rvalue ** 2, L("прогноз TTFT для 14 000 токенов, с", "predicted TTFT for 14,000 tokens, s"): lr.intercept + 14000 * lr.slope})
log_axis(ax, "x", ticks=[512, 1024, 2048, 4096, 8192, 16384], base=2); ax.set_ylim(bottom=0)
ax.set_xlabel(L("токенов в промпте (лог. шкала)", "prompt tokens (log scale)")); ax.set_ylabel(L("чтение промпта, токенов/с", "prefill, tokens/s"))
header(fig, L("Рисунок 5. Скорость чтения промпта в зависимости от его длины", "Figure 5. Prefill speed by prompt length"),
       L("среднее и 95% ДИ по запросам; ответ ≤ 8 токенов, кэш промпта отключён", "mean and 95% CI; answer ≤ 8 tokens, prompt cache defeated"),
       legend=ax)
show(fig)
table(pd.DataFrame(rows).set_index(L("модель", "model")), 3)
""")

# ----------------------------------------------------------------------------------------------- 5.5 MTP
cell("mtp_effect", """
mp = SPEED[SPEED.block.eq("mtp_prefill") & SPEED.model.eq(M27)]
d, p = mp[mp.kind.eq("decode")], mp[mp.kind.ne("decode")]
t = pd.DataFrame([compare(d[d.mtp.eq("on")].decode_tps, d[d.mtp.eq("off")].decode_tps, L("генерация: MTP вкл.", "decode: MTP on"), L("MTP выкл.", "MTP off")),
                  compare(p[p.mtp.eq("on")].prefill_tps, p[p.mtp.eq("off")].prefill_tps, L("чтение промпта: MTP вкл.", "prefill: MTP on"), L("MTP выкл.", "MTP off"))])
table(t[["A", "B", "n_A", "n_B", "mean_A", "mean_B", "ratio_A/B", "diff_ci95_lo", "diff_ci95_hi", "welch_p", "cohens_d"]].set_index("A"), 3)
""")

cell("mtp_tune", """
mt = SPEED[SPEED.block.eq("mtp_tune") & SPEED.model.eq(M27) & SPEED.config.notna()]
gq = mt.groupby(["config", "kind"]).agg(tps=("decode_tps", "mean"), acc=("mtp_accept", "mean"), n=("ts", "size")).unstack()
CN = {"draft1": "1", "draft2": "2", "draft3": "3", "draft4": "4", "draft4_p075": L("4, порог 0.75", "4, p ≥ 0.75")}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
x = np.arange(len(gq)); w = 0.36
for k, (kind, name) in enumerate((("prose", L("текст", "prose")), ("code", L("код", "code")))):
    axes[0].bar(x + (k - .5) * (w + .03), gq[("tps", kind)], w, color=PAL[k], label=name)
    axes[1].bar(x + (k - .5) * (w + .03), gq[("acc", kind)], w, color=PAL[k], label=name)
for ax in axes:
    ax.set_xticks(x, [CN.get(c, c) for c in gq.index]); ax.grid(axis="x", visible=False)
    ax.set_xlabel(L("длина черновика, токенов", "draft length, tokens"))
panel(axes[0], L("генерация, токенов/с", "decode, tokens/s")); panel(axes[1], L("доля принятых токенов черновика", "share of draft tokens accepted"))
axes[1].set_ylim(0, 1); pct_axis(axes[1], "y")
header(fig, L("Рисунок 6. MTP: длина черновика, скорость и доля принятых токенов", "Figure 6. MTP: draft length, speed and acceptance"),
       L("Qwen3.8-27B; средние по запросам; две отдельные шкалы", "Qwen3.8-27B; request means; two separate scales"), legend=axes[0])
show(fig)
fit = smf.ols("decode_tps ~ C(config) * C(kind)", data=mt).fit()
an = sm.stats.anova_lm(fit, typ=2).rename(index={"C(config)": L("длина черновика", "draft length"), "C(kind)": L("тип текста", "text type"),
                                                  "C(config):C(kind)": L("взаимодействие", "interaction"), "Residual": L("остаток", "residual")})
an.index.name = L("фактор (ANOVA, тип II)", "factor (ANOVA, type II)")
table(an, 4)
""")

cell("determinism", """
de = SPEED[SPEED.block.eq("determinism")]
rows = []
for mdl, s in de.groupby("model"):
    for mtp, x in s.groupby(s.mtp.fillna("—")):
        rows.append({L("модель", "model"): MN[mdl], "MTP": L({"on": "вкл.", "off": "выкл."}.get(mtp, mtp), mtp), L("запусков", "runs"): len(x),
                     L("разных ответов", "distinct answers"): x.output_md5.nunique()})
    on, off = set(s[s.mtp.eq("on")].output_md5), set(s[s.mtp.eq("off")].output_md5)
    print(L(f"{MN[mdl]}: ответ с MTP и без MTP {'совпадает побайтно' if on & off else 'различается'}",
            f"{MN[mdl]}: the answer with and without MTP {'is byte-identical' if on & off else 'differs'}"))
table(pd.DataFrame(rows).set_index([L("модель", "model"), "MTP"]))
""")

# ----------------------------------------------------------------------------------------------- 5.6 prefix cache
cell("prefix_cache", """
pr = SPEED[SPEED.block.eq("prefix_reuse") & SPEED.attempt.notna()]
AT = {"cold": L("холодный", "cold"), "identical": L("тот же запрос", "same request"), "new_question": L("новый вопрос", "new question")}
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, mdl in zip(axes, PAPER):
    t = pr[pr.model.eq(mdl)].groupby(["target_tokens", "attempt"]).ttft_s.mean().unstack()[list(AT)]
    for k, col in enumerate(AT):
        ax.plot(t.index, t[col], color=PAL[k], marker="o", ms=7, mec=SURF, mew=1.5, lw=2, label=AT[col], zorder=3)
    log_axis(ax, "y", ticks=[0.03, 0.1, 0.3, 1, 3, 10, 30, 100]); ax.set_ylim(0.02, 250)
    ax.set_xticks(t.index, [num(v) for v in t.index]); ax.set_xlabel(L("токенов в документе", "document tokens"))
    panel(ax, MN[mdl])
axes[0].set_ylabel(L("до первого токена, с (лог. шкала)", "time to first token, s (log scale)"))
header(fig, L("Рисунок 7. Кэш префикса промпта", "Figure 7. Prompt prefix cache"),
       L("среднее время до первого токена: первый запрос, точный повтор, новый вопрос к тому же документу",
         "mean time to first token: first request, exact repeat, new question about the same document"), legend=axes[0])
show(fig)
t = pr.groupby(["model", "target_tokens", "attempt"]).ttft_s.mean().unstack()[list(AT)].rename(columns=AT).rename(index=MN, level=0)
table(t)
""")

# ----------------------------------------------------------------------------------------------- 5.7 settings
cell("settings", """
SETTINGS = [  # (block A, variant A = reference, block B, variant B, Russian, English); same loading path within a pair
    ("kv_quant", "kv_f16_ctx16k", "kv_quant", "kv_q8_ctx16k", "KV-кэш q8 вместо f16 (16k)", "KV cache q8 instead of f16 (16k)"),
    ("batch", "batch256", "batch", "batch1024", "пакет 1024 вместо 256", "batch 1024 instead of 256"),
    ("engine_fa_off", "FA_on_batch512", "engine_fa_off", "FA_off_batch512", "flash attention выключен", "flash attention off"),
    ("memory", "A_mmap_ctx32k", "memory", "B_ram_ctx32k", "веса копией в RAM вместо mmap", "weights copied to RAM instead of mmap"),
    ("memory", "A_mmap_ctx32k", "offload", "gpu_ratio_0.85", "15% слоёв на CPU вместо всех на GPU", "15% of layers on CPU instead of all on GPU"),
    ("memory", "A_mmap_ctx32k", "offload", "kv_on_cpu", "KV-кэш на CPU вместо GPU", "KV cache on CPU instead of GPU"),
    ("load_path", "cli_ctx32k", "load_path", "sdk_ctx32k", "SDK, 4 слота вместо CLI, 1 слот", "SDK, 4 slots instead of CLI, 1 slot"),
]
def sel(block, variant, mdl, kind):
    return SPEED[SPEED.block.eq(block) & SPEED.variant.eq(variant) & SPEED.model.eq(mdl) & SPEED.kind.eq(kind)]
rows = []
for kind, col in (("decode", "decode_tps"), ("prefill", "prefill_tps")):
    for ba, a, bb, b, ru, en in SETTINGS:
        for mdl in PAPER:
            x, y = sel(ba, a, mdl, kind)[col].dropna(), sel(bb, b, mdl, kind)[col].dropna()
            if len(x) >= 2 and len(y) >= 2:
                d, lo, hi = bootstrap_diff(y, x)
                rows.append({"kind": kind, "setting": L(ru, en), "model": MN[mdl], "n": f"{len(x)} / {len(y)}",
                             "A": x.mean(), "B": y.mean(), "chg": y.mean() / x.mean() - 1, "lo": lo / x.mean(), "hi": hi / x.mean(),
                             "p": stats.ttest_ind(y, x, equal_var=False).pvalue})
st = pd.DataFrame(rows)
st["p_holm"] = holm(st.p).values
out = st.set_index(["kind", "setting", "model"]).rename(index={"decode": L("генерация", "decode"), "prefill": L("чтение промпта", "prefill")}, level=0)
out = out.rename(columns={"kind": L("что", "what"), "A": L("A: было, ток/с", "A: before, tok/s"), "B": L("B: стало, ток/с", "B: after, tok/s"),
                          "chg": L("изменение", "change"), "lo": L("ДИ изменения: от", "change CI: low"), "hi": L("ДИ изменения: до", "change CI: high")})
out.index.names = [L("что", "what"), L("настройка", "setting"), L("модель", "model")]
table(out, 3)
dd = st[st.kind.eq("decode")]
fig, ax = plt.subplots(figsize=(9.5, 0.36 * len(dd) + 1.9))
labels = list(dict.fromkeys(dd.setting)); y0 = {s: len(labels) - 1 - i for i, s in enumerate(labels)}
for mdl, dy in ((MN[M27], 0.14), (MN[M9], -0.14)):
    s = dd[dd.model.eq(mdl)]
    yy = [y0[v] + dy for v in s.setting]
    ax.errorbar(s.chg, yy, xerr=[s.chg - s.lo, s.hi - s.chg], fmt="o", color=PAL[0] if "27B" in mdl else PAL[2], ms=7,
                mec=SURF, mew=1.5, elinewidth=1.4, capsize=0, label=mdl, zorder=3)
ax.axvline(0, color=INK2, linewidth=1, zorder=1)
ax.set_yticks(range(len(labels)), labels[::-1]); ax.grid(axis="y", visible=False); pct_axis(ax)
ax.set_xlabel(L("изменение скорости генерации, B относительно A", "change in decode speed, B relative to A"))
header(fig, L("Рисунок 8. Влияние настроек загрузки на скорость генерации", "Figure 8. Effect of load settings on decode speed"),
       L("точка — изменение среднего, линия — 95% бутстреп-ДИ; 0% — нет эффекта", "dot = change in mean, line = 95% bootstrap CI; 0% = no effect"),
       legend=ax)
show(fig)
""")

cell("abba", """
ab = SPEED[SPEED["round"].notna() & SPEED.variant.notna() & SPEED.kind.eq("decode")]
rows = []
for (mdl, block), s in ab.groupby(["model", "block"]):
    if s["round"].nunique() == 2 and s.variant.nunique() > 1:
        a = sm.stats.anova_lm(smf.ols("decode_tps ~ C(variant) + C(round)", data=s).fit(), typ=2)
        rows.append({L("модель", "model"): MN[mdl], L("тест", "test"): block_name(block), "n": len(s),
                     L("F (раунд)", "F (round)"): a.loc["C(round)", "F"], L("p (раунд)", "p (round)"): a.loc["C(round)", "PR(>F)"],
                     L("p (вариант)", "p (variant)"): a.loc["C(variant)", "PR(>F)"]})
t = pd.DataFrame(rows).set_index([L("модель", "model"), L("тест", "test")])
table(t, 4)
""")

# ----------------------------------------------------------------------------------------------- 5.8 context
cell("ctx_ceiling", """
cb = SPEED[SPEED.block.eq("ctx_boundary_cli")].copy()
cb["ctx_k"] = cb.variant.astype(str).str.extract(r"ctx(\\d+)k")[0].astype(float)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
rows = []
for ax, mdl in zip(axes, PAPER):
    s = cb[cb.model.eq(mdl)]
    ks = sorted(s.ctx_k.dropna().unique())
    for y, k in enumerate(ks):
        lp = s[(s.ctx_k == k) & s.kind.eq("long_prefill")]
        if len(lp):
            r = lp.iloc[-1]
            ax.barh(y, r.wall_s / 60, color=MCOL[mdl], height=0.55, zorder=2)
            ax.annotate(f"{r.prompt_tokens / 1000:.0f}k · {r.wall_s / 60:.1f} {L('мин', 'min')}", (r.wall_s / 60, y), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK2)
        else:
            ax.annotate(L("✗ не помещается (Metal: нехватка памяти)", "✗ does not fit (Metal out of memory)"), (0, y), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
        rows.append({L("модель", "model"): MN[mdl], L("окно, тыс. токенов", "window, k tokens"): int(k),
                     L("документ прочитан", "document read"): L("да", "yes") if len(lp) else L("нет", "no"),
                     L("токенов в документе", "document tokens"): lp.prompt_tokens.max() if len(lp) else np.nan,
                     L("время чтения, мин", "read time, min"): lp.wall_s.max() / 60 if len(lp) else np.nan,
                     L("чтение, ток/с", "prefill, tok/s"): lp.prefill_tps.max() if len(lp) else np.nan})
    ax.set_yticks(range(len(ks)), [f"{int(k)}k" for k in ks]); ax.set_ylim(-0.6, len(ks) - 0.2); ax.grid(axis="y", visible=False)
    ax.set_xlabel(L("минут на чтение документа", "minutes to read the document")); panel(ax, MN[mdl])
axes[0].set_xlim(0, 14)
header(fig, L("Рисунок 9. Потолок контекста на 24 ГБ", "Figure 9. Context ceiling on 24 GB"),
       L("обычная загрузка (lms load, 1 слот), документ на 85% окна", "regular load (lms load, 1 slot), document at 85% of the window"))
show(fig)
table(pd.DataFrame(rows).set_index([L("модель", "model"), L("окно, тыс. токенов", "window, k tokens")]), 1)
""")

# ----------------------------------------------------------------------------------------------- 5.9 energy
cell("energy", """
pw = SPEED[SPEED.block.eq("power")].copy()
per = np.where(pw.kind.eq("prefill"), pw.prompt_tokens, np.where(pw.kind.eq("decode"), pw.completion_tokens, np.nan))
pw["chip_j"], pw["sys_j"] = pw.chip_w * pw.wall_s / per, pw.sys_w * pw.wall_s / per
pw["mtpcfg"] = S.cfg_of(pw.model, pw.mtp.eq("on"))
KN = {"decode": L("генерация", "decode"), "prefill": L("чтение промпта", "prefill"), "idle_loaded": L("простой, модель загружена", "idle, model loaded")}
t = pw.groupby(["mtpcfg", "kind"]).agg(n=("ts", "size"), chip_w=("chip_w", "mean"), gpu_w=("gpu_w", "mean"), sys_w=("sys_w", "mean"),
                                       chip_j=("chip_j", "mean"), sys_j=("sys_j", "mean"), tmax=("gpu_temp_max_c", "max"))
t = t.rename(index={c: cfg_name(c) for c in t.index.levels[0]}, level=0).rename(index=KN, level=1)
t.index.names = [L("конфигурация", "configuration"), L("режим", "mode")]
t.columns = ["n", L("чип, Вт", "chip, W"), "GPU, " + L("Вт", "W"), L("весь Mac, Вт", "whole Mac, W"), L("чип, Дж/токен", "chip, J/token"),
             L("весь Mac, Дж/токен", "whole Mac, J/token"), L("GPU, макс. °C", "GPU, max °C")]
table(t, 2)
dd = pw[pw.kind.eq("decode")]
order = ["27B · MTP", "27B · без MTP", "9B"]
fig, ax = plt.subplots(figsize=(9, 2.9))
dots_ci(ax, [(cfg_name(c), dd[dd.mtpcfg == c].sys_j) for c in order], colors=[PAL[0], PAL[1], PAL[2]], fmt="{:.2f}")
ax.set_xlim(left=0); ax.set_xlabel(L("джоулей на токен ответа, весь Mac", "joules per answer token, whole Mac"))
header(fig, L("Рисунок 10. Энергия на токен при генерации", "Figure 10. Energy per generated token"),
       L("ответ ~600 токенов; точка — запрос, черта — среднее, линия — 95% ДИ", "~600-token answer; dot = request, tick = mean, line = 95% CI"))
show(fig)
""")

# ----------------------------------------------------------------------------------------------- 5.10 quality
cell("quality_main", """
LAB = S.LABEL if LANG == "ru" else S.LABEL_EN
qv = S.quality_view(K)
qv = qv[[c for c in ["пар", "27B", "9B", "только 27B", "только 9B", "p", "p_holm", "лимит", "вывод"] if c in qv]].copy()
order = ["gsm8k · thinking off", "gsm8k · thinking on", "mgsm · en", "mgsm · ru", "mmlu", "mmlu_ru", "mmlu_pro · thinking off",
         "mmlu_pro · thinking on", "humaneval", "ifeval_ru", "tools_multiturn", "structured", "niah", "quality", "thinking"]
qv = qv.reindex([o for o in order if o in qv.index])
n = qv["пар"].astype(int)
for m in ("27B", "9B"):
    ci = [wilson(int(round(r * k)), k) for r, k in zip(qv[m], n)]
    qv[m + "_lo"], qv[m + "_hi"] = [c[0] for c in ci], [c[1] for c in ci]
VER = {"27B": "27B", "9B": "9B", "равно": L("разница не значима", "no significant difference"), "не ясно": L("не ясно", "unclear")}
show_t = pd.DataFrame({L("пар вопросов", "paired items"): n, "Qwen3.8-27B": qv["27B"], "Qwen3.5-9B": qv["9B"],
                       L("верно только 27B", "only 27B correct"): qv["только 27B"].astype(int),
                       L("верно только 9B", "only 9B correct"): qv["только 9B"].astype(int),
                       L("p (Макнемар)", "p (McNemar)"): qv["p"], L("p (Холм)", "p (Holm)"): qv["p_holm"],
                       L("лимит ответа", "answer cap"): qv["лимит"].map({"большой": L("большой", "large"), "исходный": L("исходный", "original")}),
                       L("вывод (p < 0.05)", "verdict (p < 0.05)"): qv["вывод"].map(VER)})
show_t.index = [LAB.get(i, i) for i in qv.index]; show_t.index.name = L("набор", "set")
table(show_t, 3)
fig, ax = plt.subplots(figsize=(9.5, 0.48 * len(qv) + 1.8))
y = np.arange(len(qv))[::-1]
for m, color, dy, name in (("27B", PAL[0], 0.13, "Qwen3.8-27B"), ("9B", PAL[2], -0.13, "Qwen3.5-9B")):
    r = qv[m]
    ax.errorbar(r, y + dy, xerr=[np.clip(r - qv[m + "_lo"], 0, None), np.clip(qv[m + "_hi"] - r, 0, None)], fmt="o", color=color,
                elinewidth=1.4, capsize=0, ms=7, mec=SURF, mew=1.5, label=name, zorder=3)
for yi, (_, r) in zip(y, qv.iterrows()):
    mark = "  p = " + (f"{r.p:.3f}" if r.p >= 0.001 else "< 0.001") if r.p < 0.05 else ""
    ax.annotate(f"{r['27B']:.0%} / {r['9B']:.0%}{mark}", xy=(1, yi), xycoords=("axes fraction", "data"), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK, fontweight="bold" if mark else "normal")
ax.set_yticks(y, [LAB.get(i, i) for i in qv.index]); ax.set_xlim(0, 1.02); pct_axis(ax); ax.grid(axis="y", visible=False)
header(fig, L("Рисунок 11. Точность Qwen3.8-27B и Qwen3.5-9B на одних и тех же вопросах",
              "Figure 11. Accuracy of Qwen3.8-27B and Qwen3.5-9B on the same items"),
       L("линии — 95% ДИ Уилсона; справа: 27B / 9B, жирным — p < 0.05 (Макнемар, без поправки)",
         "lines = 95% Wilson CI; right: 27B / 9B, bold = p < 0.05 (McNemar, unadjusted)"), legend=ax)
show(fig)
base = K["pairs"][~K["pairs"].index.str.contains("thinking on")]
qb = S.quality_view(K).loc[base.index]
b27, b9 = int(qb["только 27B"].sum()), int(qb["только 9B"].sum())
print(L(f"Все наборы вместе (без повторов с рассуждениями): верно только у 27B — {b27} пар, только у 9B — {b9}; "
        f"точный тест Макнемара p = {stats.binomtest(min(b27, b9), b27 + b9, 0.5).pvalue:.2g}.",
        f"All sets pooled (without the thinking repeats): only 27B correct in {b27} pairs, only 9B in {b9}; "
        f"exact McNemar p = {stats.binomtest(min(b27, b9), b27 + b9, 0.5).pvalue:.2g}."))
""")

cell("thinking", """
items = S.bound_items(K["items"], None)                     # large cap where re-run; unresolved = error
rows = []
for blk in ("gsm8k", "mmlu_pro"):
    for mdl in PAPER:
        on = items[(items.model == mdl) & (items.set == f"{blk} · thinking on")]
        off = items[(items.model == mdl) & (items.set == f"{blk} · thinking off") & items.q.isin(on.q)]
        p = pd.merge(off[["q", "ok_b", "wall_big"]], on[["q", "ok_b", "wall_big"]], on="q", suffixes=("_off", "_on"))
        a, b, pv = S.mcnemar(p.ok_b_off, p.ok_b_on)
        rows.append({L("набор", "set"): blk.upper().replace("_", "-"), L("модель", "model"): MN[mdl], L("пар", "pairs"): len(p),
                     L("точность без рассуждений", "accuracy, thinking off"): p.ok_b_off.mean(),
                     L("точность с рассуждениями", "accuracy, thinking on"): p.ok_b_on.mean(), L("p (Макнемар)", "p (McNemar)"): pv,
                     L("медиана времени без, с", "median time off, s"): p.wall_big_off.median(),
                     L("медиана времени с, с", "median time on, s"): p.wall_big_on.median()})
table(pd.DataFrame(rows).set_index([L("набор", "set"), L("модель", "model")]), 3)
""")

cell("language", """
items = S.bound_items(K["items"], None)
rows = []
for mdl in PAPER:
    g = items[(items.model == mdl) & items.set.isin(["mgsm · en", "mgsm · ru"])]
    p = g.pivot_table(index="q", columns="lang", values="ok_b", aggfunc="first").dropna()
    a, b, pv = S.mcnemar(p.en, p.ru)
    rows.append({L("модель", "model"): MN[mdl], L("тест", "test"): L("MGSM, те же задачи (парный)", "MGSM, same problems (paired)"),
                 "n": len(p), L("английский", "English"): p.en.mean(), L("русский", "Russian"): p.ru.mean(),
                 L("разница, п.п.", "gap, pp"): 100 * (p.en.mean() - p.ru.mean()), "p": pv,
                 L("метод", "method"): L("Макнемар", "McNemar")})
    q = K["q"][(K["q"].model == mdl)]
    common = set(q[q.set.eq("mmlu")].subject) & set(q[q.set.eq("mmlu_ru")].subject)
    s = q[q.set.isin(["mmlu", "mmlu_ru"]) & q.subject.isin(common)]
    ct = pd.crosstab(s.set, s.auto_ok.astype(bool))
    en_, ru_ = s[s.set.eq("mmlu")].auto_ok.mean(), s[s.set.eq("mmlu_ru")].auto_ok.mean()
    rows.append({L("модель", "model"): MN[mdl], L("тест", "test"): L("MMLU, общие предметы (вопросы разные)", "MMLU, shared subjects (different items)"),
                 "n": f"{(s.set == 'mmlu').sum()} / {(s.set == 'mmlu_ru').sum()}", L("английский", "English"): en_, L("русский", "Russian"): ru_,
                 L("разница, п.п.", "gap, pp"): 100 * (en_ - ru_), "p": stats.fisher_exact(ct).pvalue, L("метод", "method"): L("Фишер", "Fisher")})
table(pd.DataFrame(rows).set_index([L("модель", "model"), L("тест", "test")]), 3)
""")

# ----------------------------------------------------------------------------------------------- 5.11 tools
cell("tools", """
TQ = ALL[ALL.power_condition.eq("ac_highpower")]
rows = []
for mdl in PAPER:
    s = TQ[TQ.model.eq(mdl)]
    for name, x in ((L("один вызов инструмента (имя, JSON, аргументы)", "single tool call (name, JSON, arguments)"), s[s.block.eq("tools")].ok),
                    (L("второй ход: использовать результат / исправить ошибку", "second turn: use the result / recover from an error"), s[s.block.eq("tools_multiturn")].auto_ok),
                    (L("JSON по схеме (грамматика)", "JSON with a schema (grammar)"), s[s.block.eq("structured") & s["mode"].eq("json_schema")].auto_ok),
                    (L("JSON свободным текстом", "JSON as free text"), s[s.block.eq("structured") & s["mode"].eq("free_text")].auto_ok)):
        x = x.dropna().astype(bool); lo, hi = wilson(int(x.sum()), len(x))
        rows.append({L("задача", "task"): name, L("модель", "model"): MN[mdl], L("верно", "correct"): f"{int(x.sum())}/{len(x)}",
                     "rate": x.mean(), "wilson_lo": lo, "wilson_hi": hi})
table(pd.DataFrame(rows).set_index([L("задача", "task"), L("модель", "model")]))
""")

# ----------------------------------------------------------------------------------------------- 5.12 cap re-run
cell("cap_rerun", """
LAB = S.LABEL if LANG == "ru" else S.LABEL_EN
cap = K["cap"][K["cap"]["обрезано при старом лимите"] > 0].reset_index()
t = pd.DataFrame({L("модель", "model"): cap["модель"], L("набор", "set"): [LAB.get(s, s) for s in cap["набор"]], "n": cap["n"],
                  L("обрезано", "cut"): cap["обрезано при старом лимите"], L("перепроверено", "re-run"): cap["перепрогнано"],
                  L("не решено", "unresolved"): cap["не решено"], L("точность: старый лимит", "accuracy: old cap"): cap["старый лимит: точность"],
                  L("точность: большой лимит (нижняя граница)", "accuracy: large cap (lower bound)"): cap["нижняя граница"],
                  L("верхняя граница", "upper bound"): cap["верхняя граница"],
                  L("обрезано и при большом", "cut again at large cap"): cap["обрезано и при большом"]})
table(t.set_index([L("модель", "model"), L("набор", "set")]), 3)
fig, ax = plt.subplots(figsize=(9.5, 0.4 * len(cap) + 1.9))
y = np.arange(len(cap))[::-1]
for yi, (_, r) in zip(y, cap.iterrows()):
    col = PAL[0] if r["модель"] == "27B" else PAL[2]
    old, lo, hi = r["старый лимит: точность"], r["нижняя граница"], r["верхняя граница"]
    ax.plot([old, lo], [yi, yi], color=BASE, linewidth=2, zorder=2)
    if hi - lo > 1e-9:
        ax.plot([lo, hi], [yi, yi], color=col, linewidth=7, alpha=0.3, solid_capstyle="round", zorder=2)
    ax.scatter(old, yi, color=SURF, edgecolor=col, s=55, linewidth=2, zorder=3)
    ax.scatter(lo, yi, color=col, s=55, edgecolor=SURF, linewidth=1.5, zorder=4)
ax.set_yticks(y, [f"{r['модель']} · {LAB.get(r['набор'], r['набор'])}" for _, r in cap.iterrows()])
ax.set_xlim(0.4, 1.0); pct_axis(ax); ax.grid(axis="y", visible=False)
header(fig, L("Рисунок 12. Точность до и после снятия лимита длины ответа", "Figure 12. Accuracy before and after lifting the answer-length cap"),
       L("кольцо — исходный лимит (обрезанный ответ = ошибка); точка — большой лимит, нерешённые = ошибка;\\n"
         "полоса — до верхней границы, если все нерешённые ответы верны",
         "ring = original cap (a cut answer counts as wrong); dot = large cap, unresolved = wrong;\\n"
         "band = up to the upper bound, if every unresolved answer were correct"))
show(fig)
""")

# ----------------------------------------------------------------------------------------------- 5.13 waits
cell("waits", """
w = S.waits(K["d"])
names = {"gsm8k": L("GSM8K, математика", "GSM8K, math"), "gsm8k · thinking": L("GSM8K с рассуждениями", "GSM8K with thinking"),
         "humaneval": L("HumanEval, код", "HumanEval, code"), "ifeval_ru": L("инструкции на русском", "Russian instructions"),
         "mgsm": L("MGSM, математика (англ. и рус.)", "MGSM, math (EN and RU)"), "mmlu_pro": L("MMLU-Pro, одна буква", "MMLU-Pro, one letter"),
         "mmlu_pro · thinking": L("MMLU-Pro с рассуждениями", "MMLU-Pro with thinking"), "quality": L("реальные задачи", "real tasks"),
         "tools": L("вызов инструмента", "tool call"),
         "задачи на рассуждение · thinking off": L("задачи на рассуждение, без рассуждений", "reasoning tasks, thinking off"),
         "задачи на рассуждение · thinking on": L("задачи на рассуждение, с рассуждениями", "reasoning tasks, thinking on")}
w = w.rename(index=names)[["27B", "9B"]]
w[L("27B ÷ 9B", "27B ÷ 9B")] = w["27B"] / w["9B"]
w.index.name = L("задача (медиана времени запроса, с)", "task (median request time, s)")
table(w.sort_values("27B"), 1)
""")

# ----------------------------------------------------------------------------------------------- 6 power mode
cell("power_pilot", """
P = ALL[ALL.model.eq(M27) & ~ALL.interfered]                    # all power conditions, 27B only
dec = P[P.block.isin(["first_decode", "decode_repeat"]) & (P.variant.isna() | P.variant.eq("mtp_on"))]
order = [c for c in COND_ORDER if c in set(dec.power_condition)]
fig, ax = plt.subplots(figsize=(9, 0.75 * len(order) + 1.8))
dots_ci(ax, [(cond_name(c), dec[dec.power_condition == c].decode_tps) for c in order], [COND_COLOR[c] for c in order])
ax.set_xlim(left=0); ax.set_xlabel(L("генерация, токенов/с", "decode, tokens/s"))
header(fig, L("Рисунок 13. Скорость генерации Qwen3.8-27B в разных режимах питания", "Figure 13. Qwen3.8-27B decode speed by power condition"),
       L("одна и та же задача (~300 токенов ответа), MTP включён; точка — запрос, черта — среднее, линия — 95% ДИ",
         "the same task (~300 answer tokens), MTP on; dot = request, tick = mean, line = 95% CI"))
show(fig)
t = describe(dec.assign(power_condition=dec.power_condition.map(cond_name)), "power_condition", "decode_tps")
table(t.loc[[cond_name(c) for c in order], ["n", "mean", "sd", "ci95_lo", "ci95_hi"]])
pairs = [(a, b) for i, a in enumerate(order) for b in order[i + 1:]]
cmp_ = pd.DataFrame([compare(dec[dec.power_condition == b].decode_tps, dec[dec.power_condition == a].decode_tps, cond_name(b), cond_name(a))
                     for a, b in pairs])
cmp_["p_holm"] = holm(cmp_.welch_p).values
table(cmp_[["A", "B", "n_A", "n_B", "ratio_A/B", "welch_p", "p_holm", "cohens_d"]].set_index(["A", "B"]), 4)
pre = P[(P.prompt_tokens >= 1000) & P.prefill_tps.notna() & P.block.isin(["first_prefill", "prefill_sizes", "decode_length"])]
t = describe(pre.assign(power_condition=pre.power_condition.map(cond_name)), "power_condition", "prefill_tps")
table(t[["n", "mean", "ci95_lo", "ci95_hi"]])
""")

# ----------------------------------------------------------------------------------------------- appendices
cell("mde", """
from scipy.stats import norm
za, zb = norm.ppf(0.975), norm.ppf(0.8)
rows = []
for (mdl, block), s in SPEED[SPEED.decode_tps.notna() & (SPEED.completion_tokens >= 50)].groupby(["model", "block"]):
    if len(s) >= 3:
        sd = s.decode_tps.std(ddof=1)
        rows.append({L("модель", "model"): MN[mdl], L("тест", "test"): block_name(block), L("метрика", "metric"): L("генерация, ток/с", "decode, tok/s"),
                     "n": len(s), "mean": s.decode_tps.mean(), "sd": sd, L("полуширина 95% ДИ", "95% CI half-width"): ci_mean(s.decode_tps)[0] - ci_mean(s.decode_tps)[1],
                     "MDE": (za + zb) * sd * np.sqrt(2 / len(s))})
for (mdl, st), s in K["q"].groupby(["model", "set"]):
    k, n = int(s.auto_ok.astype(bool).sum()), len(s); p = k / n; lo, hi = wilson(k, n)
    rows.append({L("модель", "model"): MN[mdl], L("тест", "test"): block_name(st), L("метрика", "metric"): L("доля верных", "accuracy"), "n": n, "mean": p,
                 "sd": np.sqrt(p * (1 - p)), L("полуширина 95% ДИ", "95% CI half-width"): (hi - lo) / 2,
                 "MDE": (za + zb) * np.sqrt(2 * max(p * (1 - p), 0.05) / n)})
table(pd.DataFrame(rows).set_index([L("модель", "model"), L("тест", "test"), L("метрика", "metric")]), 3)
""")

cell("official", """
ref = pd.read_csv(HERE / "data" / "reference_scores.csv")
key = {"mmlu_pro · thinking on": "MMLU-Pro"}
rows = []
for st, bench in key.items():
    for mdl in PAPER:
        r = ref[ref.model.str.contains(S.NAME[mdl]) & ref.benchmark.eq(bench)]
        cap = K["cap"]
        c = cap.loc[(S.NAME[mdl], st)] if (S.NAME[mdl], st) in cap.index else None
        if c is not None:
            lo, hi = wilson(int(round(c["нижняя граница"] * c["n"])), int(c["n"]))
            rows.append({L("модель", "model"): MN[mdl], L("набор", "set"): L("MMLU-Pro с рассуждениями", "MMLU-Pro with thinking"),
                         "n": int(c["n"]), L("результат исследования", "this study"): c["нижняя граница"], L("95% ДИ Уилсона", "95% Wilson CI"): f"{lo:.2f}–{hi:.2f}",
                         L("официально", "official"): float(r.score.iloc[0]) / 100 if len(r) else np.nan})
table(pd.DataFrame(rows).set_index([L("модель", "model"), L("набор", "set")]), 3)
show_ref = ref[["model", "benchmark", "variant", "score", "mode"]].copy()
show_ref.columns = [L("модель", "model"), L("бенчмарк", "benchmark"), L("вариант", "variant"), L("результат", "score"), L("режим", "mode")]
display(show_ref)
""")

cell("environment", """
print((HERE / "results" / "environment.txt").read_text())
""")
