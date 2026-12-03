#!/usr/bin/env python3
"""Generates analysis.ipynb (stdlib only). Execute it with:
  uv run --with jupyter --with pandas --with matplotlib --with scipy --with statsmodels \
      jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
"""
import json
from pathlib import Path

CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


md("""
# Локальная LLM на MacBook Pro M4 Pro 24 ГБ: исследование производительности и качества

**Модель:** Qwen3.8-27B (плотная, гибрид Gated DeltaNet + attention), GGUF unsloth **UD-IQ4_XS**, 14.35 ГБ.
**Движок:** LM Studio 0.4.29, llama.cpp Metal runtime 2.84.0. **Железо:** M4 Pro (20 ядер GPU), 24 ГБ unified memory, 273 ГБ/с.

**Вопросы исследования**
1. Почему генерация идёт со скоростью X, а не с теоретическим потолком ~19 ток/с (273 ГБ/с ÷ 14.35 ГБ)?
   Что из этого — память, питание, движок, настройки?
2. Какие настройки загрузки реально ускоряют модель на 24 ГБ?
3. Насколько модель годится для повседневных задач (математика, знания, инструкции, код, инструменты, длинный контекст)?
4. Сколько реально ждать ответа на типичные задачи, включая первый ход агента OpenClaw с промптом ~14k токенов?

**Как читать:** каждое утверждение опирается на таблицу ниже него. Для средних — 95% доверительный интервал по t-распределению,
для долей — интервал Уилсона, для сравнений — тест Уэлча, Манна–Уитни, d Коэна и бутстреп-интервал разницы.
Множественные проверки поправлены по Холму. Сырые данные: `results/*.jsonl`, одна строка — один запрос к модели.
""")

md("""
## 0. Методика

| Что | Как |
|---|---|
| Скорость генерации (decode) | `tokens_per_second` из ответа LM Studio: токены ответа ÷ время генерации (без обработки промпта) |
| Скорость промпта (prefill) | токены промпта ÷ время до первого токена (TTFT) |
| Кэш промпта | отключён случайным префиксом `[run xxxx]` в каждом запросе, кроме блоков, где кэш и изучается |
| Подкачка, своп | разница счётчиков `vm_stat` до и после запроса ÷ время запроса (страницы по 16 КБ) |
| Загрузка GPU | `ioreg` IOAccelerator «Device Utilization %», опрос раз в 2 с во время запроса |
| Питание | `pmset -g batt` и `pmset -g custom` (powermode активного профиля) в каждой строке |
| Защита Mac | перед каждым запросом: свободной RAM ≥ 3%, своп ≤ 30 ГБ, диск ≥ 25 ГБ, батарея ≥ 15% |
| Сэмплинг | рекомендованный авторами Qwen: без thinking T=0.7, top_p=0.8, top_k=20, presence 1.5; с thinking T=1.0, top_p=0.95 |
| Наборы качества | фиксированные выборки (seed 42) из GSM8K, MMLU, Global-MMLU (ru), HumanEval; IFEval-подобные проверки на русском |

**Важная оговорка про условия.** Первые прогоны шли от батареи в режиме энергосбережения: это обнаружилось по ходу.
Эти данные не выброшены, а сохранены как отдельное условие (раздел 2). Девятимиллиардную модель Qwen3.5-9B качали
параллельно с 04:42 до 04:55; строки, попавшие в это окно, помечены `interfered` (как и запросы, во время которых шёл анализ данных — см. `results/interference_log.jsonl`), а блоки повторены позже.
""")

code("""
%matplotlib inline
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf
from nb_helpers import *
style()
pd.set_option("display.max_columns", 30); pd.set_option("display.width", 200)
df = load_all()
print(f"Всего запросов к модели: {len(df)}")
df.groupby(["source", "block", "power_condition"]).size().unstack(fill_value=0)
""")

md("## 1. Окружение")
code("""
print((RES / "environment.txt").read_text())
""")

md("""
## 2. Питание: главный фактор (гипотеза H19)

Mac работал от батареи с режимом энергосбережения (`powermode 1`) — это видно в журнале `pmset -g log`.
Сравниваем одинаковые короткие задачи (план урока, ~250–400 токенов ответа, MTP включён) в разных режимах.
""")
code("""
dec = df[df.block.isin(["first_decode", "decode_repeat"]) & ((df.get("variant", "mtp_on") == "mtp_on") | df.variant.isna())
         & ~df.interfered]
order = [c for c in COND_ORDER if c in set(dec.power_condition)]
display(describe(dec, "power_condition", "decode_tps").loc[order])
fig, ax = plt.subplots(figsize=(9, 1.1 * len(order) + 1.5))
dots_ci(ax, [(COND_RU[c], dec[dec.power_condition == c].decode_tps) for c in order], [COND_COLOR[c] for c in order])
ax.set_xlabel("генерация, токенов/с"); ax.set_title("Скорость генерации в разных режимах питания")
subtitle(ax, "точка — запрос, черта — среднее, линия — 95% CI"); plt.tight_layout(); plt.show()
""")
code("""
pairs = [(a, b) for i, a in enumerate(order) for b in order[i + 1:]]
cmp = pd.DataFrame([compare(dec[dec.power_condition == a].decode_tps, dec[dec.power_condition == b].decode_tps, a, b) for a, b in pairs])
if len(cmp):
    cmp["welch_p_holm"] = holm(cmp["welch_p"]).values
    groups = [dec[dec.power_condition == c].decode_tps for c in order]
    print("Kruskal–Wallis по всем режимам: p =", stats.kruskal(*groups).pvalue if len(groups) > 1 else None)
cmp
""")
code("""
# Prefill тоже зависит от режима? (все запросы с промптом >= 1000 токенов)
pre = df[(df.prompt_tokens >= 1000) & ~df.interfered & df.prefill_tps.notna()]
display(describe(pre, "power_condition", "prefill_tps"))
""")

md("""
## 3. Память (H1, H2): тормозит ли подкачка с диска?

Веса модели подключены через mmap: macOS может выкинуть их страницы из RAM и потом читать заново с SSD.
Если гипотеза верна, скорость генерации должна падать с ростом подкачки (pageins) **при прочих равных** —
поэтому ниже регрессия с поправкой на режим питания и длину ответа.
""")
code("""
g = df[(df.completion_tokens >= 100) & df.decode_tps.notna() & df.pagein_mb_per_s.notna()].copy()
for c in sorted(set(g.power_condition), key=COND_ORDER.index):
    s = g[g.power_condition == c]
    if len(s) > 4:
        r = stats.spearmanr(s.pagein_mb_per_s, s.decode_tps)
        print(f"{COND_RU[c]:32s} n={len(s):3d}  Spearman ρ={r.statistic:+.2f}  p={r.pvalue:.3g}")
fig, ax = plt.subplots(figsize=(9, 5))
for c in [c for c in COND_ORDER if c in set(g.power_condition)]:
    s = g[g.power_condition == c]
    ax.scatter(s.pagein_mb_per_s, s.decode_tps, s=36, color=COND_COLOR[c], alpha=0.7, edgecolor=SURF, linewidth=1.5,
               label=f"{COND_RU[c]} (n={len(s)})")
ax.set_xlabel("подкачка с диска во время запроса, МБ/с"); ax.set_ylabel("генерация, токенов/с")
ax.set_title("Подкачка с диска против скорости генерации"); subtitle(ax, "каждая точка — запрос с ответом ≥ 100 токенов")
ax.legend(); plt.tight_layout(); plt.show()
""")
code("""
cols = ["decode_tps", "pagein_mb_per_s", "swap_mb_per_s", "mem_free_pct", "completion_tokens", "power_condition", "block"]
m = g[cols].dropna()
if len(m) > 15 and m.power_condition.nunique() > 1:
    fit = smf.ols("decode_tps ~ pagein_mb_per_s + swap_mb_per_s + mem_free_pct + np.log(completion_tokens) + C(power_condition)",
                  data=m).fit(cov_type="HC3")
    print(fit.summary().tables[1]); print(f"R² = {fit.rsquared:.3f}, n = {int(fit.nobs)}")
""")
code("""
# Варианты загрузки (block memory): веса через mmap против копии в RAM, контекст, KV q8
mv = df[df.block.isin(["memory", "ctx", "offload"]) & df.variant.notna()]
for kind in ("decode", "prefill"):
    s = mv[mv.kind == kind]
    if len(s):
        col = "decode_tps" if kind == "decode" else "prefill_tps"
        print(kind); display(describe(s, ["block", "variant"], col)[["n", "mean", "ci95_lo", "ci95_hi", "cv_%"]])
mem_cols = [c for c in ["server_footprint_gb", "server_mapped_file_gb", "swap_used_mb", "mem_free_pct", "pagein_mb_per_s", "load_s"] if c in mv]
mv.groupby(["block", "variant"])[mem_cols].mean().round(2) if len(mv) else None
""")

md("""
**Потолок пропускной способности.** Без MTP каждый токен читает все веса один раз, поэтому
`эффективная ГБ/с = 14.35 ГБ × ток/с`. С MTP за один проход получается несколько токенов,
и эта величина может превышать 273 ГБ/с — для неё считаем только запросы без MTP.
""")
code("""
nomtp = df[df.draft_total.isna() | (df.draft_total == 0)]
nomtp = nomtp[(nomtp.completion_tokens >= 100) & ~nomtp.interfered]
if len(nomtp):
    e = nomtp.assign(bw=14.352911264 * nomtp.decode_tps)
    display(describe(e, "power_condition", "bw"))
    print("Доля потолка 273 ГБ/с:", (e.groupby("power_condition").bw.mean() / 273).round(2).to_dict())
""")

md("## 4. Генерация: длина ответа и стабильность")
code("""
dl = df[(df.block == "decode_length") & ~df.interfered]
if len(dl):
    display(describe(dl, ["power_condition", "max_tokens"], "decode_tps"))
rep = df[(df.block == "decode_repeat") & ~df.interfered]
print("Коэффициент вариации (decode_repeat), %:", describe(rep, "power_condition", "decode_tps")["cv_%"].to_dict())
""")

md("""
## 5. Обработка промпта (H7) и модель времени ожидания

Подбираем `TTFT = a + n / v` (n — токенов промпта, v — скорость): это даёт прогноз времени первого ответа
для любого промпта, в том числе для системного промпта OpenClaw (~14k токенов).
""")
code("""
ps = df[df.block.isin(["prefill_sizes", "llamabench"]) & (df.completion_tokens <= 8) & df.ttft_s.notna() & ~df.interfered]
ps = ps[ps.get("mtp", "on").fillna("on") == "on"] if "mtp" in ps else ps
fig, ax = plt.subplots(figsize=(9, 4.5))
fits = {}
for i, c in enumerate([c for c in COND_ORDER if c in set(ps.power_condition)]):
    s = ps[ps.power_condition == c]
    if s.prompt_tokens.nunique() < 3:
        continue
    lr = stats.linregress(s.prompt_tokens, s.ttft_s)
    fits[c] = lr
    ax.scatter(s.prompt_tokens, s.prefill_tps, s=36, color=COND_COLOR[c], edgecolor=SURF, linewidth=1.5, label=COND_RU[c])
    print(f"{COND_RU[c]}: TTFT ≈ {lr.intercept:.2f} + n / {1 / lr.slope:.1f} (R² = {lr.rvalue ** 2:.3f}); "
          f"прогноз для 14 000 токенов: {lr.intercept + 14000 * lr.slope:.0f} с")
ax.set_xscale("log", base=2); ax.set_ylim(bottom=0)
ax.set_xlabel("токенов в промпте"); ax.set_ylabel("prefill, токенов/с")
ax.set_title("Скорость обработки промпта от его длины"); ax.legend(); plt.tight_layout(); plt.show()
display(describe(ps, ["power_condition", "target_tokens"], "prefill_tps")) if "target_tokens" in ps else None
""")

md("## 6. MTP — встроенное угадывание токенов (H5, H12, H13)")
code("""
mp = df[df.block == "mtp_prefill"]
if len(mp):
    d = mp[mp.kind == "decode"]; p = mp[mp.kind != "decode"]
    display(describe(d, "mtp", "decode_tps")); display(describe(p, ["mtp", "target_tokens"], "prefill_tps"))
    display(pd.DataFrame([compare(d[d.mtp == "on"].decode_tps, d[d.mtp == "off"].decode_tps, "MTP on", "MTP off"),
                          compare(p[p.mtp == "on"].prefill_tps, p[p.mtp == "off"].prefill_tps, "MTP on (prefill)", "MTP off (prefill)")]))
lb = df[df.block == "llamabench"]
if len(lb):
    display(describe(lb.assign(metric=np.where(lb.test.str.startswith("pp"), lb.prefill_tps, lb.decode_tps)),
                     ["test", "mtp"], "metric"))
""")
code("""
mt = df[df.block == "mtp_tune"]
if len(mt):
    display(describe(mt, ["config", "kind"], "decode_tps")[["n", "mean", "ci95_lo", "ci95_hi"]])
    display(mt.groupby(["config", "kind"]).mtp_accept.mean().unstack().round(2))
    fit = smf.ols("decode_tps ~ C(config) * C(kind)", data=mt).fit()
    import statsmodels.api as sm
    print(sm.stats.anova_lm(fit, typ=2))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    cfgs = list(dict.fromkeys(mt.config)); w = 0.38
    for j, kind in enumerate(["prose", "code"]):
        st_ = [ci_mean(mt[(mt.config == c) & (mt.kind == kind)].decode_tps) for c in cfgs]
        ax.bar(np.arange(len(cfgs)) + (j - .5) * w, [s[0] for s in st_], w - .04, color=PAL[j],
               yerr=[[s[0] - s[1] for s in st_], [s[2] - s[0] for s in st_]], capsize=3, label={"prose": "текст", "code": "код"}[kind])
    ax.set_xticks(range(len(cfgs)), cfgs); ax.set_ylabel("генерация, токенов/с"); ax.grid(axis="x", visible=False)
    ax.set_title("Настройки MTP"); subtitle(ax, "среднее и 95% CI"); ax.legend(); plt.tight_layout(); plt.show()
""")
code("""
# Связь доли принятых черновиков и скорости
a = df[df.mtp_accept.notna() & (df.completion_tokens >= 100)]
if len(a) > 5:
    r = stats.spearmanr(a.mtp_accept, a.decode_tps); print(f"Spearman ρ(acceptance, decode) = {r.statistic:.2f}, p = {r.pvalue:.3g}, n = {len(a)}")
""")

md("## 7. Кэш длинного промпта (H14)")
code("""
pr = df[df.block.isin(["prefix_reuse", "prefix_cache"])]
if len(pr):
    pr = pr.assign(target=pr.target_tokens.fillna(8192))
    display(describe(pr, ["block", "target", "attempt"], "ttft_s")[["n", "mean", "ci95_lo", "ci95_hi", "median"]])
    piv = pr.groupby(["target", "attempt"]).ttft_s.mean().unstack()
    if "cold" in piv:
        print("Ускорение относительно холодного запроса, раз:"); display((piv.rdiv(piv["cold"], axis=0)).round(1))
""")

md("## 8. Настройки движка: KV-кэш, flash attention, размер пакета, контекст, выгрузка (H15, H17)")
code("""
eng = df[df.block.isin(["engine", "kv_quant", "batch", "ctx", "offload", "memory"]) & df.variant.notna()]
if len(eng):
    for kind, col in (("decode", "decode_tps"), ("prefill", "prefill_tps")):
        s = eng[eng.kind == kind]
        tab = describe(s, ["block", "variant"], col)[["n", "mean", "ci95_lo", "ci95_hi"]]
        display(tab)
        fig, ax = plt.subplots(figsize=(9, 0.45 * len(tab) + 1.6))
        dots_ci(ax, [(f"{b}: {v}", s[(s.block == b) & (s.variant == v)][col]) for b, v in tab.index], [PAL[0]] * len(tab))
        ax.set_xlabel(f"{kind}, токенов/с"); ax.set_title(f"Варианты загрузки: {kind}"); plt.tight_layout(); plt.show()
""")

md("## 9. Длительная нагрузка и нагрев (H9)")
code("""
su = df[df.block == "sustained"].sort_values("ts")
if len(su):
    lr = stats.linregress(su.i, su.decode_tps); kt = stats.kendalltau(su.i, su.decode_tps)
    print(f"Тренд: {lr.slope:+.3f} ток/с на ответ (95% CI ±{1.96 * lr.stderr:.3f}), Kendall τ={kt.statistic:.2f}, p={kt.pvalue:.3g}")
    print("Предупреждения о перегреве:", int(su.thermal_warning.fillna(False).sum()))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(su.i + 1, su.decode_tps, color=PAL[0], lw=2, marker="o", ms=7, mec=SURF, mew=2)
    ax.plot(su.i + 1, lr.intercept + lr.slope * su.i, color=INK2, ls="--", lw=1.5)
    ax.set_ylim(bottom=0); ax.set_xlabel("ответ подряд (~800 токенов)"); ax.set_ylabel("ток/с")
    ax.set_title("20 длинных ответов подряд"); plt.tight_layout(); plt.show()
""")

md("## 10. Вызов инструментов (tool calling, BFCL-подобные сценарии)")
code("""
tl = df[df.block == "tools"]
if len(tl):
    tl = tl.assign(category=np.select([tl.expected.str.len() == 0, tl.expected.str.len() > 1], ["без инструмента", "многошаговый"], "один инструмент"))
    display(rate_table(tl, "category", "ok")); display(rate_table(tl, "category", "ok_json"))
    fig, ax = plt.subplots(figsize=(9, 2.6)); rate_bars(ax, rate_table(tl, "category", "ok"))
    ax.set_title("Вызов инструментов: доля полностью верных"); subtitle(ax, "95% интервал Уилсона"); plt.tight_layout(); plt.show()
    display(tl.groupby("case").agg(prompt_expected=("expected", "first"), ok=("ok", "mean"),
                                   called=("names", lambda s: "; ".join(",".join(x) or "—" for x in s))))
""")

md("""
## 11. Стандартные бенчмарки качества

Фиксированные подвыборки (seed 42): цифры **не равны** официальным результатам на полных наборах,
но сопоставимы между моделями, которые мы прогоним тем же скриптом (`bench4.py --model ...`).
""")
code("""
q = df[df.block.isin(["gsm8k", "mmlu", "mmlu_ru", "ifeval_ru", "humaneval", "niah"])]
if len(q):
    q = q.assign(setting=np.where(q.block == "gsm8k", "thinking " + q.get("thinking", pd.Series(index=q.index)).fillna(""), ""))
    tab = rate_table(q, ["block", "setting"])
    display(tab)
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(tab) + 1.5)); rate_bars(ax, tab)
    ax.set_yticks(range(len(tab)), [f"{b} {s}".strip() for b, s in tab.index])
    ax.set_title("Точность на стандартных наборах"); subtitle(ax, "95% интервал Уилсона"); plt.tight_layout(); plt.show()
    display(describe(q, "block", "wall_s")[["n", "mean", "median", "max"]])
""")
code("""
# MMLU по предметам и языкам; одинаковые предметы — сравниваем английский и русский (разные вопросы → тест Фишера)
mm = df[df.block.isin(["mmlu", "mmlu_ru"])]
if len(mm):
    display(rate_table(mm, ["subject", "block"]))
    common = set(mm[mm.block == "mmlu"].subject) & set(mm[mm.block == "mmlu_ru"].subject)
    s = mm[mm.subject.isin(common)]
    t = pd.crosstab(s.block, s.auto_ok)
    if t.shape == (2, 2):
        print("EN против RU на общих предметах, тест Фишера: p =", stats.fisher_exact(t).pvalue)
""")
code("""
# GSM8K: thinking off против on на одних и тех же 20 задачах — парный тест Макнемара
gs = df[df.block == "gsm8k"]
if len(gs) and gs.thinking.nunique() == 2:
    p = gs.pivot_table(index="q", columns="thinking", values="auto_ok", aggfunc="first").dropna()
    b = int(((p["off"] == 1) & (p["on"] == 0)).sum()); c = int(((p["off"] == 0) & (p["on"] == 1)).sum())
    print(f"пар: {len(p)}; верно только без thinking: {b}; только с thinking: {c}")
    print("McNemar (точный биномиальный): p =", stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0)
    display(describe(gs[gs.q.isin(p.index)], "thinking", "wall_s"))
th = df[df.block == "thinking"]
if len(th):
    display(rate_table(th, ["task", "mode"])); display(describe(th, ["task", "mode"], "wall_s")[["n", "mean", "ci95_lo", "ci95_hi"]])
""")
code("""
# Иголка в стоге сена: точность по длине контекста и глубине
nh = df[df.block == "niah"]
if len(nh):
    piv = nh.pivot_table(index="target_tokens", columns="depth", values="auto_ok", aggfunc="mean")
    display(piv)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), [f"{d:.0%}" for d in piv.columns]); ax.set_yticks(range(piv.shape[0]), piv.index)
    for (i, j), v in np.ndenumerate(piv.values):
        if not np.isnan(v):
            ax.text(j, i, "✓" if v == 1 else ("✗" if v == 0 else f"{v:.0%}"), ha="center", va="center",
                    color="#ffffff" if v > 0.5 else INK)
    ax.grid(False); ax.set_xlabel("глубина иголки"); ax.set_ylabel("токенов контекста")
    ax.set_title("Needle in a haystack"); plt.tight_layout(); plt.show()
    display(describe(nh, "target_tokens", "ttft_s")[["n", "mean", "max"]])
""")
code("""
# Реальные задачи (bench2 quality) — автопроверка там, где ответ известен; тексты для ручной оценки ниже
qu = df[df.block == "quality"]
if len(qu):
    display(rate_table(qu[qu.auto_ok.notna()], "task"))
    display(describe(qu, "task", "wall_s")[["n", "mean", "median"]])
""")

md("## 12. Детерминизм: одинаковый ответ при температуре 0? И не меняет ли MTP результат?")
code("""
de = df[df.block == "determinism"]
if len(de):
    display(de.groupby("mtp").output_md5.agg(["count", "nunique"]))
    on, off = set(de[de.mtp == "on"].output_md5), set(de[de.mtp == "off"].output_md5)
    print("Совпадают ли ответы с MTP и без:", bool(on & off))
""")

md("## 13. Сколько реально ждать: типичные задачи")
code("""
tasks = df[df.block.isin(["quality", "gsm8k", "humaneval", "ifeval_ru", "tools"]) & ~df.interfered]
if len(tasks):
    t = tasks.groupby(["block", "power_condition"]).agg(n=("wall_s", "size"), median_s=("wall_s", "median"),
                                                        p90_s=("wall_s", lambda x: x.quantile(.9)),
                                                        tokens=("completion_tokens", "median")).round(1)
    display(t)
""")

md("""
## 14. Достаточно ли данных? Мощность исследования

Для каждого блока: сколько наблюдений, какая ширина 95% интервала и какую **минимальную разницу** можно обнаружить
с мощностью 80% (α = 0.05). Если реальная разница меньше — данные её не покажут, и вывод «разницы нет» делать нельзя.
""")
code("""
from scipy.stats import norm
za, zb = norm.ppf(0.975), norm.ppf(0.8)
rows = []
for (block, cond), s in df[df.decode_tps.notna() & (df.completion_tokens >= 50)].groupby(["block", "power_condition"]):
    if len(s) >= 3:
        sd = s.decode_tps.std(ddof=1)
        rows.append({"block": block, "condition": cond, "metric": "decode ток/с", "n": len(s), "mean": s.decode_tps.mean(),
                     "sd": sd, "ci95_half": ci_mean(s.decode_tps)[0] - ci_mean(s.decode_tps)[1],
                     "MDE_two_groups": (za + zb) * sd * np.sqrt(2 / len(s))})
for block, s in df[df.auto_ok.notna()].groupby("block"):
    k, n = int(s.auto_ok.astype(bool).sum()), len(s)
    lo, hi = wilson(k, n); p = k / n
    rows.append({"block": block, "condition": "", "metric": "доля верных", "n": n, "mean": p, "sd": np.sqrt(p * (1 - p)),
                 "ci95_half": (hi - lo) / 2, "MDE_two_groups": (za + zb) * np.sqrt(2 * max(p * (1 - p), 0.05) / n)})
power = pd.DataFrame(rows).round(3)
power
""")
md("""
**Как читать `MDE_two_groups`.** Для сравнения двух независимых групп (например, двух вариантов загрузки) это наименьшая
разница средних, которую мы надёжно увидим. Для сравнения двух моделей **на одних и тех же вопросах** (27B против 9B)
используется парный тест Макнемара: он мощнее, примерно 150 общих вопросов позволяют увидеть разницу ~10 п.п.
""")

md("""
## 15. Наши результаты против официальных

Официальные цифры — из карточек моделей (полная точность, часто с режимом thinking и другим форматом промпта).
У нас 4-битный квант, маленькие подвыборки и короткий zero-shot промпт без thinking, поэтому ожидаем
совпадение в пределах интервала или ниже. Если официальная цифра внутри нашего 95% интервала — расхождения нет.
""")
code("""
ref_path = HERE / "data" / "reference_scores.csv"
if ref_path.exists():
    ref = pd.read_csv(ref_path)
    display(ref)
    ours = rate_table(df[df.auto_ok.notna() & df.block.isin(["gsm8k", "mmlu", "mmlu_ru", "humaneval", "ifeval_ru"])
                         & ~((df.block == "gsm8k") & (df.get("thinking") == "on"))], "block")
    key = {"gsm8k": "gsm8k", "mmlu": "mmlu", "humaneval": "humaneval", "ifeval_ru": "ifeval", "mmlu_ru": "mmlu"}
    rows = []
    for b, r in ours.iterrows():
        m = ref[(ref.model.str.contains("27B", case=False)) & ref.benchmark.str.lower().str.replace("-", "").str.startswith(key[b])]
        for _, x in m.iterrows():
            off = float(x.score) / (100 if float(x.score) > 1 else 1)
            rows.append({"наш блок": b, "наш результат": r.rate, "95% CI": f"[{r.wilson_lo:.2f}; {r.wilson_hi:.2f}]",
                         "официально": off, "вариант": x.variant, "режим": x["mode"], "внутри CI": r.wilson_lo <= off <= r.wilson_hi})
    display(pd.DataFrame(rows))
else:
    print("data/reference_scores.csv не найден")
""")

md("## 16. Сводка проверки гипотез")
code("""
def verdict_row(h, claim, evidence, verdict):
    return {"#": h, "Гипотеза": claim, "Данные": evidence, "Вывод": verdict}

rows = []
def mean_of(mask, col="decode_tps"):
    s = df[mask][col].dropna(); return s.mean() if len(s) else float("nan")
lp = mean_of(df.block.isin(["first_decode", "decode_repeat"]) & (df.power_condition == "battery_lowpower"))
hp = mean_of(df.block.isin(["decode_repeat"]) & df.power_condition.isin(["ac_highpower", "ac_automatic"]) & ~df.interfered)
rows.append(verdict_row("H19", "Энергосбережение режет скорость", f"{lp:.1f} → {hp:.1f} ток/с", "подтверждена" if hp > 1.5 * lp else "не подтверждена"))
if "pagein_mb_per_s" in df:
    s = df[(df.completion_tokens >= 100) & df.pagein_mb_per_s.notna() & df.power_condition.isin(["ac_highpower", "ac_automatic"])]
    if len(s) > 10:
        r = stats.spearmanr(s.pagein_mb_per_s, s.decode_tps)
        rows.append(verdict_row("H1", "Подкачка с диска замедляет генерацию", f"ρ={r.statistic:.2f}, p={r.pvalue:.2g}, n={len(s)}",
                                "подтверждена" if r.pvalue < .05 and r.statistic < 0 else "не подтверждена при полной мощности"))
pd.DataFrame(rows)
""")
md("""
Остальные вердикты (MTP, кэш, KV, батч, контекст, качество) сформулированы в README по таблицам разделов 6–12.

## 17. Ограничения
- Одна машина, один квант на модель; выборки качества — подвыборки официальных наборов (интервалы в разделе 14).
- IFEval-ru — наши собственные проверяемые инструкции по образцу IFEval, а не официальный набор; разбиение на предложения упрощённое (сокращения вроде «т.е.» его ломают).
- Фон macOS (индексация, другие программы) не контролировался полностью; поэтому записаны подкачка, своп и загрузка GPU.
- Порядок блоков не рандомизирован: возможен дрейф (нагрев, фрагментация памяти). Блок `sustained` оценивает нагрев.
- Режимы питания переключались вручную; точное время переключения на батарее восстановлено по скачку скорости.
""")


def main() -> None:
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": src}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    out = Path(__file__).resolve().parent / "analysis.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print("wrote", out, len(CELLS), "cells")


if __name__ == "__main__":
    main()
