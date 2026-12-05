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
# Строки, где LM Studio после нехватки памяти молча перезагрузил модель с другим контекстом (audit_loads.py),
# измеряют не тот вариант, что в подписи: показываем и исключаем из всех расчётов.
bad = df[~df.load_valid.astype(bool)]
if len(bad):
    print("Исключены (подменённые загрузки и прогоны из results/exclusions.jsonl):", bad.groupby(["block", "variant", "served_ctx"]).size().to_dict())
df = df[df.load_valid.astype(bool)].copy()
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
fig, ax = plt.subplots(figsize=(9, 0.8 * len(order) + 1.9))
dots_ci(ax, [(COND_RU[c], dec[dec.power_condition == c].decode_tps) for c in order], [COND_COLOR[c] for c in order])
ax.set_xlabel("генерация, токенов/с")
header(fig, "Скорость генерации в разных режимах питания", "точка — запрос, черта — среднее, линия — 95% CI"); show(fig)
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
поэтому ниже регрессия с поправкой на режим питания, длину ответа и промпта, MTP и путь загрузки (SDK/CLI).
На точечном графике MTP не разделён: быстрые и медленные облака частично объясняются им, а не подкачкой.
""")
code("""
g = df[(df.completion_tokens >= 100) & df.decode_tps.notna() & df.pagein_mb_per_s.notna()].copy()
for c in sorted(set(g.power_condition), key=COND_ORDER.index):
    s = g[g.power_condition == c]
    if len(s) > 4:
        r = stats.spearmanr(s.pagein_mb_per_s, s.decode_tps)
        print(f"{COND_RU[c]:32s} n={len(s):3d}  Spearman ρ={r.statistic:+.2f}  p={r.pvalue:.3g}")
fig, ax = plt.subplots(figsize=(9, 5.2))
for c in [c for c in COND_ORDER if c in set(g.power_condition)]:
    s = g[g.power_condition == c]
    # the large mains/high-power group is drawn underneath so the small groups stay visible
    ax.scatter(s.pagein_mb_per_s, s.decode_tps, s=28, color=COND_COLOR[c], alpha=0.6, edgecolor=SURF, linewidth=0.8,
               label=f"{COND_RU[c]} (n={len(s)})", zorder=2 if c == "ac_highpower" else 3)
ax.set_xlabel("подкачка с диска во время запроса, МБ/с"); ax.set_ylabel("генерация, токенов/с")
ax.set_xlim(left=0); ax.set_ylim(bottom=0)
header(fig, "Подкачка с диска против скорости генерации", "каждая точка — запрос с ответом ≥ 100 токенов",
       legend=ax, ncol=2); show(fig)
""")
code("""
# Поправки: режим питания, длина ответа и промпта, MTP (черновики были или нет) и путь загрузки (SDK = 4 слота, −10%,
# находка 9). Без MTP и пути загрузки часть разброса скорости ошибочно приписалась бы подкачке.
SDK_BLOCKS = {"memory", "engine", "kv_quant", "batch", "ctx", "offload", "ctx_boundary"}
g["mtp_on"] = g.draft_total.fillna(0).gt(0).astype(int)
g["sdk_load"] = (g.block.isin(SDK_BLOCKS) | g.variant.astype(str).str.startswith("sdk")).astype(int)
cols = ["decode_tps", "pagein_mb_per_s", "swap_mb_per_s", "mem_free_pct", "completion_tokens", "prompt_tokens",
        "power_condition", "block", "mtp_on", "sdk_load"]
m = g[~g.interfered][cols].dropna()
if len(m) > 15 and m.power_condition.nunique() > 1:
    # Основная модель — с фиксированными эффектами блока: сравниваем запросы внутри одного теста (одинаковые промпты),
    # иначе разница между тестами (длина промпта, тип задачи) смешивается с подкачкой. sdk_load поглощается блоком.
    fe = smf.ols("decode_tps ~ pagein_mb_per_s + swap_mb_per_s + mem_free_pct + np.log(completion_tokens)"
                 " + np.log(prompt_tokens) + C(power_condition) + mtp_on + C(block)", data=m).fit(cov_type="HC3")
    keep = [k for k in fe.params.index if not k.startswith("C(block)")]
    print("Основная модель (фиксированные эффекты блока), HC3:")
    print(pd.DataFrame({"coef": fe.params[keep], "ci95_lo": fe.conf_int().loc[keep, 0], "ci95_hi": fe.conf_int().loc[keep, 1],
                        "p": fe.pvalues[keep]}).round(4))
    print(f"R² = {fe.rsquared:.3f}, n = {int(fe.nobs)}")
    pooled = smf.ols("decode_tps ~ pagein_mb_per_s + swap_mb_per_s + mem_free_pct + np.log(completion_tokens)"
                     " + np.log(prompt_tokens) + C(power_condition) + mtp_on + sdk_load", data=m).fit(cov_type="HC3")
    print(f"\\nДля сравнения без эффектов блока: pageins {pooled.params['pagein_mb_per_s']:+.4f} (p={pooled.pvalues['pagein_mb_per_s']:.3g}), "
          f"R² = {pooled.rsquared:.3f} — эффект подкачки там ложный: он исчезает, когда сравниваем внутри теста.")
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
fig, ax = plt.subplots(figsize=(9, 4.6))
fits = {}
for i, c in enumerate([c for c in COND_ORDER if c in set(ps.power_condition)]):
    s = ps[ps.power_condition == c]
    if s.prompt_tokens.nunique() < 3:
        continue
    lr = stats.linregress(s.prompt_tokens, s.ttft_s)
    fits[c] = lr
    ax.scatter(s.prompt_tokens, s.prefill_tps, s=34, color=COND_COLOR[c], alpha=0.8, edgecolor=SURF, linewidth=1,
               label=f"{COND_RU[c]} (n={len(s)})", zorder=3)
    print(f"{COND_RU[c]}: TTFT ≈ {lr.intercept:.2f} + n / {1 / lr.slope:.1f} (R² = {lr.rvalue ** 2:.3f}); "
          f"прогноз для 14 000 токенов: {lr.intercept + 14000 * lr.slope:.0f} с")
log_axis(ax, "x", ticks=[512, 1024, 2048, 4096, 8192, 16384], base=2); ax.set_ylim(bottom=0)
ax.set_xlabel("токенов в промпте (лог. шкала)"); ax.set_ylabel("prefill, токенов/с")
header(fig, "Скорость обработки промпта от его длины", "каждая точка — запрос с ответом ≤ 8 токенов", legend=ax)
show(fig)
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
    fig, ax = plt.subplots(figsize=(9, 4.4))
    cfgs = list(dict.fromkeys(mt.config)); w = 0.34
    for j, kind in enumerate(["prose", "code"]):
        st_ = [ci_mean(mt[(mt.config == c) & (mt.kind == kind)].decode_tps) for c in cfgs]
        ax.bar(np.arange(len(cfgs)) + (j - .5) * (w + .03), [s[0] for s in st_], w, color=PAL[j],
               yerr=[[s[0] - s[1] for s in st_], [s[2] - s[0] for s in st_]],
               error_kw=dict(ecolor=INK, elinewidth=1.2, capthick=1.2, capsize=3), label={"prose": "текст", "code": "код"}[kind])
    ax.set_xticks(range(len(cfgs)), cfgs); ax.set_ylabel("генерация, токенов/с"); ax.grid(axis="x", visible=False)
    ax.spines["bottom"].set_color(BASE)
    header(fig, "Настройки MTP", "среднее и 95% CI по запросам", legend=ax); show(fig)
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

md("""## 8. Настройки движка: KV-кэш, flash attention, размер пакета, контекст, выгрузка (H15, H17, H21)

**Flash attention выключить нельзя:** при контексте 32k вариант без FA уронил генерацию с ошибкой Metal `kIOGPUCommandBufferCallbackErrorOutOfMemory` (FINDINGS.md №2), поэтому в таблицах его нет.

**Про MTP.** Варианты в этом разделе загружались через SDK LM Studio, где нет отдельной настройки MTP; LM Studio
применил сохранённую для модели настройку, и, судя по полю `draft_total`, MTP был **включён** во всех вариантах
(проверка ниже). Длина черновика при этом — значение LM Studio по умолчанию, поэтому варианты сравниваются
между собой, а с блоками, загруженными через CLI, — с осторожностью.""")
code("""
sdkb = df[df.block.isin(["memory", "engine", "kv_quant", "batch", "ctx", "offload"]) & (df.kind == "decode")]
display(sdkb.groupby(["block", "variant"]).draft_total.apply(lambda s: f"{s.notna().sum()}/{len(s)} с MTP") if len(sdkb) else None)
""")
code("""
errs = df[df.kind == "error"]
display(errs[["ts", "block", "variant", "round", "error"]] if len(errs) else "Ошибок загрузки/генерации в вариантах нет")
""")
code("""
eng = df[df.block.isin(["engine", "kv_quant", "batch", "ctx", "offload", "memory"]) & df.variant.notna()]
if len(eng):
    for kind, col in (("decode", "decode_tps"), ("prefill", "prefill_tps")):
        s = eng[eng.kind == kind]
        tab = describe(s, ["block", "variant"], col)[["n", "mean", "ci95_lo", "ci95_hi"]]
        display(tab)
        fig, ax = plt.subplots(figsize=(9, 0.5 * len(tab) + 1.9))
        dots_ci(ax, [(f"{b} · {v}", s[(s.block == b) & (s.variant == v)][col]) for b, v in tab.index], [PAL[0]] * len(tab))
        blocks = [b for b, _ in tab.index]
        for i in range(1, len(blocks)):  # hairline between blocks (first row is on top)
            if blocks[i] != blocks[i - 1]:
                ax.axhline(len(blocks) - i - 0.5, color=GRID, linewidth=0.8, zorder=1)
        ru = {"decode": "генерация", "prefill": "обработка промпта"}[kind]
        ax.set_xlabel(f"{ru}, токенов/с")
        header(fig, f"Варианты загрузки: {ru}", "точка — запрос, черта — среднее, линия — 95% CI; блоки разделены линиями")
        show(fig)
""")

md("## 9. Длительная нагрузка и нагрев (H9)")
code("""
su = df[df.block == "sustained"].sort_values("ts")
if len(su):
    lr = stats.linregress(su.i, su.decode_tps); kt = stats.kendalltau(su.i, su.decode_tps)
    print(f"Тренд: {lr.slope:+.3f} ток/с на ответ (95% CI ±{1.96 * lr.stderr:.3f}), Kendall τ={kt.statistic:.2f}, p={kt.pvalue:.3g}")
    print("Предупреждения о перегреве:", int(su.thermal_warning.fillna(False).sum()))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(su.i + 1, su.decode_tps, color=PAL[0], lw=2, marker="o", ms=7, mec=SURF, mew=2, zorder=3)
    ax.plot(su.i + 1, lr.intercept + lr.slope * su.i, color=INK2, ls="--", lw=1.2, zorder=2)
    ax.annotate("линейный тренд", (su.i.iloc[-1] + 1, lr.intercept + lr.slope * su.i.iloc[-1]), xytext=(0, -14),
                textcoords="offset points", ha="right", va="top", fontsize=9, color=INK2)
    ax.set_ylim(0, su.decode_tps.max() * 1.15); ax.set_xlim(0.5, len(su) + 0.5)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1 if len(su) <= 20 else 5))
    ax.set_xlabel("номер ответа подряд (~800 токенов каждый)"); ax.set_ylabel("генерация, токенов/с")
    header(fig, f"{len(su)} длинных ответов подряд",
           f"наклон тренда {lr.slope:+.3f} ток/с на ответ; Kendall τ = {kt.statistic:.2f}, p = {kt.pvalue:.2g}".replace("-", "−")); show(fig)
""")

md("## 10. Вызов инструментов (tool calling, BFCL-подобные сценарии)")
code("""
tl = df[df.block == "tools"]
if len(tl):
    tl = tl.assign(category=np.select([tl.expected.str.len() == 0, tl.expected.str.len() > 1], ["без инструмента", "многошаговый"], "один инструмент"))
    display(rate_table(tl, "category", "ok")); display(rate_table(tl, "category", "ok_json"))
    fig, ax = plt.subplots(figsize=(9, 2.9)); rate_bars(ax, rate_table(tl, "category", "ok"))
    header(fig, "Вызов инструментов: доля полностью верных", "усы — 95% интервал Уилсона; справа — доля и верно/всего")
    show(fig)
    display(tl.groupby("case").agg(prompt_expected=("expected", "first"), ok=("ok", "mean"),
                                   called=("names", lambda s: "; ".join(",".join(x) or "—" for x in s))))
""")

md("""
## 11. Стандартные бенчмарки качества

Фиксированные подвыборки (seed 42): цифры **не равны** официальным результатам на полных наборах,
но сопоставимы между моделями, которые мы прогоним тем же скриптом (`bench4.py --model ...`).
""")
code("""
q = df[df.block.isin(["gsm8k", "mmlu", "mmlu_pro", "mmlu_ru", "ifeval_ru", "humaneval", "niah", "structured", "tools_multiturn"])]
if len(q):
    q = q.assign(setting=np.where(q.block.isin(["gsm8k", "mmlu_pro"]), "thinking " + q.thinking.fillna("off").astype(str),
                                  np.where(q.block == "structured", q["mode"].fillna("").astype(str), "")))
    tab = rate_table(q, ["block", "setting"])
    display(tab)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(tab) + 1.7))
    rate_bars(ax, tab, labels=[f"{b} · {s}" if s else b for b, s in tab.index])
    header(fig, "Точность на стандартных наборах", "усы — 95% интервал Уилсона; справа — доля и верно/всего"); show(fig)
    display(describe(q, "block", "wall_s")[["n", "mean", "median", "max"]])
    # Ответ, обрезанный лимитом max_tokens, засчитан как ошибка. Сколько таких и какая точность среди завершённых:
    # если цифры сильно расходятся, оценку занижает лимит, а не модель.
    qq = q.assign(truncated=q.finish.eq("length"))
    tr = qq.groupby(["model", "block", "setting"]).agg(n=("truncated", "size"), truncated=("truncated", "sum"),
                                                       acc_all=("auto_ok", lambda x: x.astype(float).mean()))
    tr["acc_finished"] = qq[~qq.truncated].groupby(["model", "block", "setting"]).auto_ok.apply(lambda x: x.astype(float).mean())
    display(tr[tr.truncated > 0].round(3))
""")
code("""
# MMLU по предметам и языкам; одинаковые предметы — сравниваем английский и русский (разные вопросы → тест Фишера)
mm = df[df.block.isin(["mmlu", "mmlu_ru"])]
if "cyrillic_letter" in mm and mm.cyrillic_letter.notna().any():
    print("Ответов кириллической буквой:", mm.groupby("block").cyrillic_letter.sum().to_dict(),
          "| сырые буквы:", mm[mm.cyrillic_letter == True].raw_letter.value_counts().to_dict())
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
# MMLU-Pro: thinking on ограничен 4000 токенов. Обрезанный ответ не содержит буквы и засчитан как ошибка,
# поэтому показываем три цифры: по всем, только по завершённым и долю обрезанных; плюс парный тест на тех же вопросах.
for model, mp in df[df.block == "mmlu_pro"].groupby("model"):
    on = mp[mp.thinking == "on"]
    if not len(on):
        continue
    done = on[on.finish != "length"]
    k_tr = int((on.finish == "length").sum())
    print(f"{model}: thinking on — все {int(on.auto_ok.sum())}/{len(on)} (Уилсон {np.round(wilson(int(on.auto_ok.sum()), len(on)), 3).tolist()}), "
          f"завершённые {int(done.auto_ok.sum())}/{len(done)}, обрезано {k_tr}/{len(on)} (Уилсон {np.round(wilson(k_tr, len(on)), 3).tolist()}), "
          f"медиана {on.wall_s.median():.0f} с на вопрос")
    p = mp.pivot_table(index="q", columns="thinking", values="auto_ok", aggfunc="first").dropna()
    if {"on", "off"} <= set(p):
        b = int(((p["off"] == 1) & (p["on"] == 0)).sum()); c = int(((p["off"] == 0) & (p["on"] == 1)).sum())
        print(f"  те же {len(p)} вопросов: off {int(p['off'].sum())}, on {int(p['on'].sum())}; "
              f"McNemar p = {stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0:.4f}")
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
    fig, ax = plt.subplots(figsize=(7, 0.5 * piv.shape[0] + 1.9))
    # one-hue ramp from near-surface (0%) to slot blue (100%); empty cells grey; 2 px surface gaps between cells
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("acc", ["#eef4fd", PAL[0]])
    ramp.set_bad("#f4f4f4")
    ax.pcolormesh(np.ma.masked_invalid(piv.values), cmap=ramp, vmin=0, vmax=1, edgecolors=SURF, linewidth=3)
    ax.set_xticks(np.arange(piv.shape[1]) + 0.5, [f"{d:.0%}" for d in piv.columns])
    ax.set_yticks(np.arange(piv.shape[0]) + 0.5, [num(v) for v in piv.index]); ax.invert_yaxis()
    for (i, j), v in np.ndenumerate(piv.values):
        txt = "нет данных" if np.isnan(v) else ("✓" if v == 1 else ("✗" if v == 0 else f"{v:.0%}"))
        ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=9 if np.isnan(v) else 12,
                color=INK2 if np.isnan(v) else ("#ffffff" if v > 0.5 else INK))
    ax.grid(False); ax.spines["bottom"].set_visible(False); ax.set_xlabel("глубина иголки в документе"); ax.set_ylabel("токенов контекста")
    n_cell = int(nh.groupby(["target_tokens", "depth"]).size().max())
    header(fig, "Иголка в стоге сена (NIAH)", "✓ — факт найден, ✗ — не найден; " +
           ("одна попытка на ячейку" if n_cell == 1 else f"иначе доля верных, до {n_cell} попыток на ячейку")); show(fig)
    display(describe(nh, "target_tokens", "ttft_s")[["n", "mean", "max"]])
""")
code("""
# Реальные задачи (bench2 quality) — автопроверка там, где ответ известен; тексты для ручной оценки ниже
qu = df[df.block == "quality"]
if len(qu):
    display(rate_table(qu[qu.auto_ok.notna()], "task"))
    display(describe(qu, "task", "wall_s")[["n", "mean", "median"]])
""")

code("""
# Многошаговые инструменты: использует ли модель результат, не зацикливается ли, чинит ли аргументы после ошибки
mt2 = df[df.block == "tools_multiturn"]
if len(mt2):
    display(rate_table(mt2, "kind"))
# Структурированный вывод: JSON-схема (грамматика) против свободного текста
stc = df[df.block == "structured"]
if len(stc):
    display(rate_table(stc, "mode")); display(rate_table(stc, "mode", "valid_json"))
    t = pd.crosstab(stc["mode"], stc.auto_ok.astype(bool))
    if t.shape == (2, 2):
        print("Fisher exact p =", stats.fisher_exact(t).pvalue)
""")
code("""
# Два параллельных запроса (--parallel 2): скорость каждого и суммарная пропускная способность
par = df[df.block == "parallel"]
if len(par):
    display(describe(par, "mode", "decode_tps"))
    pairs = par[par["mode"] == "pair"].drop_duplicates("i")
    if len(pairs):
        print("Пара запросов, суммарно токенов/с (среднее, 95% CI):", ci_mean(pairs.pair_throughput_tps))
        print("Один запрос, токенов/с:", ci_mean(par[par["mode"] == "single"].decode_tps))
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
## 13a. Обрезанные ответы и эффект порядка

Ответ, упёршийся в лимит `max_tokens` (`finish == "length"`), может быть засчитан как ошибка не из-за модели,
а из-за лимита, — показываем долю обрезанных по блокам. Варианты загрузки шли двумя раундами в порядке ABBA;
если раунд значим, есть дрейф (нагрев, своп), и варианты сравниваются с поправкой на раунд.
""")
code("""
import statsmodels.api as sm
fin = df[df.finish.notna()]
trunc = fin.assign(truncated=fin.finish.eq("length")).groupby("block").truncated.agg(["size", "sum", "mean"]).round(3)
display(trunc[trunc["sum"] > 0].sort_values("mean", ascending=False))
ab = df[df["round"].notna() & df.variant.notna() & (df.kind == "decode")]
for block, s_ in ab.groupby("block"):
    if s_["round"].nunique() == 2 and s_.variant.nunique() > 1:
        fit = smf.ols("decode_tps ~ C(variant) + C(round)", data=s_).fit()
        print(block); print(sm.stats.anova_lm(fit, typ=2).round(4))
""")

md("""
## 13b. Дополнительные графики

Каждый график — отдельный вопрос; данные те же, что в таблицах выше (без исключённых строк и интервалов помех).
""")
code("""
# Потолок контекста при обычной загрузке (lms load --parallel 1): сколько идёт документ на 85% окна
cb = df[df.block == "ctx_boundary_cli"]
if len(cb):
    order = sorted(cb.variant.unique(), key=lambda v: int(v.split("ctx")[1].rstrip("k")))
    lp = cb[cb.kind == "long_prefill"].set_index("variant")
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(order) + 1.9))
    for y, v in enumerate(order):  # the largest window on top: the ceiling is at the top
        if v in lp.index:
            r = lp.loc[v]
            ax.barh(y, r.wall_s / 60, color=PAL[0], height=0.5, zorder=2)
            ax.annotate(f"{r.prompt_tokens / 1000:.1f}k ток. · {r.wall_s / 60:.1f} мин · {r.prefill_tps:.0f} ток/с",
                        (r.wall_s / 60, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK2)
        else:
            ax.annotate("✗  не помещается: Metal OutOfMemory", (0, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(order)), [v.replace("cli_ctx", "окно ") for v in order]); ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(0, max(10, lp.wall_s.max() / 60 * 1.6) if len(lp) else 10)
    ax.set_xlabel("минут на чтение документа"); ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(True); ax.spines["bottom"].set_visible(False); ax.tick_params(axis="y", labelcolor=INK)
    header(fig, "Потолок контекста 27B на 24 ГБ", "обычная загрузка, 1 слот, документ на 85% окна; подпись — токенов, минут, скорость")
    show(fig)
""")
code("""
# Путь загрузки: командная строка (1 слот) против SDK (4 слота), 32k, все слои на GPU, ABBA; прогрев не считается
lpth = df[(df.block == "load_path") & df.kind.isin(["decode", "prefill"])]
if lpth.variant.nunique() == 2:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for ax, kind, col, unit in ((axes[0], "decode", "decode_tps", "генерация"), (axes[1], "prefill", "prefill_tps", "чтение промпта 2k")):
        s = lpth[lpth.kind == kind]
        dots_ci(ax, [(lab, s[s.variant == v][col]) for v, lab in (("cli_ctx32k", "CLI · 1 слот"), ("sdk_ctx32k", "SDK · 4 слота"))],
                colors=PAL[:2])
        panel(ax, unit); ax.set_xlabel("токенов/с"); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    axes[1].tick_params(axis="y", labelleft=False)
    header(fig, "Путь загрузки: командная строка против SDK", "32k, все слои на GPU, порядок ABBA; точка — запрос, черта — среднее, линия — 95% CI; шкалы разные")
    show(fig)
    display(compare(lpth[(lpth.kind == "decode") & (lpth.variant == "cli_ctx32k")].decode_tps,
                    lpth[(lpth.kind == "decode") & (lpth.variant == "sdk_ctx32k")].decode_tps, "CLI 1 слот", "SDK 4 слота"))
""")
code("""
# Кеш промпта: время до первого токена для холодного запроса, точного повтора и нового вопроса к тому же документу
pr = df[(df.block == "prefix_reuse") & df.attempt.notna()]
if len(pr):
    t = pr.groupby(["target_tokens", "attempt"]).ttft_s.mean().unstack()[["cold", "identical", "new_question"]]
    # Points and lines on a log axis (bars would start from an arbitrary log baseline and mislead about length)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for k, (col, lab) in enumerate((("cold", "холодный"), ("identical", "тот же запрос"), ("new_question", "новый вопрос"))):
        ax.plot(t.index, t[col], color=PAL[k], lw=2, marker="o", ms=8, mec=SURF, mew=2, label=lab, zorder=3)
        for xi, v in zip(t.index, t[col]):
            below = col == "identical"  # the two fast series sit close together: label one under its point
            ax.annotate(f"{v:.1f} с" if v >= 1 else f"{v:.2f} с", (xi, v), xytext=(0, -10 if below else 9),
                        textcoords="offset points", ha="center", va="top" if below else "bottom", fontsize=9, color=INK2)
    log_axis(ax, "y", ticks=[0.1, 0.3, 1, 3, 10, 30, 100]); ax.set_ylim(0.05, 250)
    ax.set_xticks(t.index, [num(v) for v in t.index]); ax.set_xlim(t.index.min() - 900, t.index.max() + 900)
    ax.set_xlabel("токенов в документе"); ax.set_ylabel("до первого токена, с (лог. шкала)")
    header(fig, "Кеш префикса", "среднее время до первого токена; повторный документ читается почти мгновенно", legend=ax)
    show(fig)
""")
code("""
# Скорость генерации и длина ответа (сеть, высокая мощность)
dl = df[(df.block == "decode_length") & (df.power_condition == "ac_highpower") & df.decode_tps.notna()]
if len(dl):
    fig, ax = plt.subplots(figsize=(9, 3.9))
    ax.scatter(dl.completion_tokens, dl.decode_tps, s=34, color=PAL[0], alpha=0.65, edgecolor=SURF, linewidth=1, zorder=3)
    m = dl.groupby("max_tokens")[["completion_tokens", "decode_tps"]].mean()
    ax.plot(m.completion_tokens, m.decode_tps, color=INK, linewidth=1.6, zorder=4)
    log_axis(ax, "x", ticks=[64, 128, 256, 512, 1024, 2048, 4096], base=2)
    lo_, hi_ = dl.completion_tokens.min(), dl.completion_tokens.max(); ax.set_xlim(lo_ / 1.25, hi_ * 1.25)
    ax.set_xlabel("токенов в ответе (лог. шкала)"); ax.set_ylabel("генерация, токенов/с")
    header(fig, "Генерация и длина ответа", "сеть, высокая мощность; точка — запрос, линия — средние по лимиту max_tokens"); show(fig)
""")
code("""
# MTP: длина черновика — скорость и доля принятых токенов (два отдельных графика, а не две оси)
mt2 = df[(df.block == "mtp_tune") & df.config.notna()]
if len(mt2):
    g = mt2.groupby(["config", "kind"]).agg(tps=("decode_tps", "mean"), acc=("mtp_accept", "mean")).unstack()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    x = np.arange(len(g)); w = 0.34
    for k, (kind, lab) in enumerate((("prose", "текст"), ("code", "код"))):
        axes[0].bar(x + (k - 0.5) * (w + 0.03), g[("tps", kind)], width=w, color=PAL[k], label=lab)
        axes[1].bar(x + (k - 0.5) * (w + 0.03), g[("acc", kind)], width=w, color=PAL[k], label=lab)
    for ax in axes:
        ax.set_xticks(x, g.index, fontsize=9); ax.grid(axis="x", visible=False)
    panel(axes[0], "скорость генерации, токенов/с"); panel(axes[1], "доля принятых токенов черновика")
    axes[1].set_ylim(0, 1); pct_axis(axes[1], "y")
    header(fig, "MTP: длина черновика", "средние по запросам; две отдельные шкалы, а не две оси на одном графике", legend=axes[0])
    show(fig)
""")
code("""
# Память по ходу всех прогонов от сети: свободная память и своп (две панели с общей осью времени)
mm2 = df[df.power_ac.eq(True) & df.mem_free_pct.notna()].sort_values("ts")
if len(mm2):
    import matplotlib.dates as mdates
    # Gaps over 10 minutes (no requests) are left blank instead of being bridged by a straight line
    ts = mm2.ts.reset_index(drop=True); gap = ts.diff() > pd.Timedelta("10min")
    def broken(col):
        v = mm2[col].reset_index(drop=True).astype(float)
        idx = np.flatnonzero(gap)
        return np.insert(ts.to_numpy(), idx, np.datetime64("NaT")), np.insert(v.to_numpy(), idx, np.nan)
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 4.9), sharex=True)
    axes[0].plot(*broken("mem_free_pct"), color=PAL[0], linewidth=1.2)
    axes[0].axhline(3, color=INK2, linestyle="--", linewidth=1)
    axes[0].annotate("порог защиты 3%", (0, 3), xycoords=("axes fraction", "data"), xytext=(4, 3), textcoords="offset points",
                     fontsize=9, color=INK2, va="bottom"); axes[0].set_ylim(0, None)
    t_, v_ = broken("swap_used_mb"); axes[1].plot(t_, v_ / 1024, color=PAL[0], linewidth=1.2); axes[1].set_ylim(0, None)
    panel(axes[0], "свободная память, %"); panel(axes[1], "своп, ГБ")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[1].set_xlabel("время, " + ", ".join(sorted(set(mm2.ts.dt.strftime("%d.%m")))))
    header(fig, "Память во время тестов", "все запросы от сети; разрывы — паузы больше 10 минут без запросов"); show(fig)
""")
code("""
# MMLU: английский против русского по предметам (только предметы, которые есть в обоих наборах)
mm3 = df[df.block.isin(["mmlu", "mmlu_ru"]) & df.auto_ok.notna()]
if mm3.block.nunique() == 2:
    acc = mm3.groupby(["subject", "block"]).auto_ok.agg(["mean", "size"]).unstack()
    acc = acc[(acc[("size", "mmlu")] >= 3) & (acc[("size", "mmlu_ru")] >= 3)].sort_values(("mean", "mmlu"))
    if len(acc):
        fig, ax = plt.subplots(figsize=(9, 0.42 * len(acc) + 1.9))
        y = np.arange(len(acc))
        ax.hlines(y, acc[("mean", "mmlu_ru")], acc[("mean", "mmlu")], color=BASE, linewidth=2, zorder=2)
        # Russian is a larger dot drawn underneath, so where the two values coincide it shows as a ring around English
        ax.scatter(acc[("mean", "mmlu_ru")], y, color=PAL[1], s=130, label="русский", zorder=3, edgecolor=SURF, linewidth=1.5)
        ax.scatter(acc[("mean", "mmlu")], y, color=PAL[0], s=40, label="английский", zorder=4, edgecolor=SURF, linewidth=1.5)
        lab = [f"{s.replace('_', ' ')}  (n={int(acc.loc[s, ('size', 'mmlu')])} / {int(acc.loc[s, ('size', 'mmlu_ru')])})" for s in acc.index]
        ax.set_yticks(y, lab, fontsize=9.5 if len(acc) <= 20 else 8); ax.tick_params(axis="y", labelcolor=INK)
        ax.set_ylim(-0.6, len(acc) - 0.4); ax.set_xlim(0, 1); pct_axis(ax); ax.grid(axis="y", visible=False)
        header(fig, "MMLU: английский и русский", "предметы с ≥ 3 вопросами в обоих наборах (n — англ. / рус.); вопросы разные; кольцо — значения совпали",
               legend=[(h, l) for h, l in zip(*ax.get_legend_handles_labels())][::-1]); show(fig)
""")
code("""
# Рассуждения (thinking) включены или нет — на одних и тех же вопросах
th2 = df[df.block.isin(["gsm8k", "mmlu_pro"]) & df.thinking.notna() & df.auto_ok.notna()]
if len(th2):
    rows = []
    for b, s in th2.groupby("block"):
        qs = set(s[s.thinking == "on"].q)
        for mode in ("off", "on"):
            x = s[(s.thinking == mode) & s.q.isin(qs)].auto_ok
            lo, hi = wilson(int(x.sum()), len(x))
            rows.append({"label": f"{b} · thinking {mode}", "rate": x.mean(), "wilson_lo": lo, "wilson_hi": hi, "n": len(x), "correct": x.sum()})
    tb = pd.DataFrame(rows).set_index("label")
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(tb) + 1.7)); rate_bars(ax, tb)
    header(fig, "Рассуждения: точность на тех же вопросах", "усы — 95% интервал Уилсона; обрезанные лимитом ответы засчитаны как ошибки")
    show(fig)
""")
code("""
# Время на один запрос по бенчмаркам: что ждёт пользователь
wt = df[df.block.isin(["gsm8k", "mmlu", "mmlu_ru", "mmlu_pro", "humaneval", "ifeval_ru", "structured", "tools_multiturn", "niah"]) & df.wall_s.notna()]
if len(wt):
    wt = wt.assign(label=np.where(wt.thinking.eq("on"), wt.block + " · thinking", wt.block))
    order = wt.groupby("label").wall_s.median().sort_values(ascending=False).index  # fastest on top
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(order) + 1.9))
    ax.boxplot([wt[wt.label == l].wall_s for l in order], vert=False, widths=0.45, patch_artist=True,
               boxprops=dict(facecolor="#cce3fd", edgecolor=PAL[0], linewidth=1), medianprops=dict(color=INK, linewidth=2),
               whiskerprops=dict(color=INK2, linewidth=1), capprops=dict(color=INK2, linewidth=1),
               flierprops=dict(marker="o", markersize=3, markerfacecolor="none", markeredgecolor=INK2, markeredgewidth=0.8))
    ax.set_yticks(range(1, len(order) + 1), order); ax.tick_params(axis="y", labelcolor=INK)
    log_axis(ax, "x", ticks=[1, 2, 5, 10, 20, 50, 100, 200, 500]); ax.set_xlabel("секунд на запрос (лог. шкала)")
    ax.grid(axis="y", visible=False)
    header(fig, "Сколько ждать ответа", "ящик — квартили, черта — медиана, усы — 1.5 IQR, кружки — выбросы"); show(fig)
""")
code("""
# Доля ответов, упёршихся в лимит токенов, по блокам
# Только блоки качества: в блоках скорости ответ обрезается лимитом намеренно (фиксированная длина генерации).
QUAL = ["gsm8k", "mmlu", "mmlu_ru", "mmlu_pro", "humaneval", "ifeval_ru", "niah", "structured", "tools", "tools_multiturn", "quality"]
tr2 = df[df.finish.notna() & df.block.isin(QUAL)].assign(truncated=lambda d: d.finish.eq("length"))
tr2 = tr2.assign(label=np.where(tr2.thinking.eq("on"), tr2.block + " · thinking", tr2.block))
tt = tr2.groupby("label").truncated.agg(["sum", "size"])
tt = tt[tt["sum"] > 0]
if len(tt):
    tt = tt.assign(rate=tt["sum"] / tt["size"], correct=tt["sum"], n=tt["size"])
    tt[["wilson_lo", "wilson_hi"]] = [wilson(int(k), int(n)) for k, n in zip(tt["sum"], tt["size"])]
    tt = tt.sort_values("rate", ascending=False)  # largest share on top
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(tt) + 1.7)); rate_bars(ax, tt, xmax=0.5 if tt.wilson_hi.max() <= 0.48 else 1)
    header(fig, "Обрезано лимитом токенов", "доля ответов с finish = length; усы — 95% интервал Уилсона; справа — доля и обрезано/всего")
    show(fig)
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
    # Our blocks that share a benchmark with a model card (our subset; IFEval-ru is IFEval-like, not the official set)
    key = {"mmlu_pro": "mmlu-pro", "ifeval_ru": "ifeval", "humaneval": "humaneval", "gsm8k": "gsm8k", "mmlu": "mmlu"}
    qq = df[df.auto_ok.notna() & df.block.isin(list(key))]
    ours = rate_table(qq.assign(thinking=qq.thinking.fillna("off")), ["model", "block", "thinking"])
    rows = []
    for (model, b, th), r in ours.iterrows():
        tag = "27B" if "27b" in str(model).lower() else ("9B" if "9b" in str(model).lower() else str(model))
        m = ref[ref.model.str.contains(tag, case=False) & (ref.benchmark.str.lower().str.replace(" ", "-") == key[b])]
        for _, x in m.iterrows():
            try:
                off = float(x.score) / 100
            except ValueError:
                continue
            rows.append({"модель": model, "блок": b, "thinking": th, "n": int(r.n), "наш результат": r.rate,
                         "95% CI": f"[{r.wilson_lo:.2f}; {r.wilson_hi:.2f}]", "официально": off,
                         "вариант": x.variant, "внутри CI": r.wilson_lo <= off <= r.wilson_hi})
    display(pd.DataFrame(rows) if rows else
            "Совпадающих бенчмарков нет: в карточке Qwen3.8-27B нет GSM8K, MMLU, MMLU-Pro, HumanEval и IFEval "
            "(есть GPQA Diamond, LiveCodeBench v6, IFBench — их мы не гоняем: GPQA закрыт соглашением, LCB тяжёлый)")
else:
    print("data/reference_scores.csv не найден")
""")

md("""
## 16. Qwen3.8-27B против Qwen3.5-9B: та же методика, вторая модель

Вторая модель — **Qwen3.5-9B**, GGUF unsloth `Q4_K_M`, 5.68 ГБ: та же семья, но в 2.5 раза меньше и целиком помещается
в память без подкачки. Прогон `run_9b.py` запускает **те же скрипты** (`bench.py`, `bench2.py`, `bench3.py`, `bench4.py`,
`slots_test.py`, `ctx_boundary_cli.py`) с теми же промптами, лимитами токенов и выборками (seed 42); меняются только
имя модели и папка `results/qwen3.5-9b/`. Отпечатки входных файлов: `results/qwen3.5-9b/input_fingerprint.txt`.

**Чем условия отличаются.** У этого GGUF нет MTP-головы (LM Studio: *requires a GGUF model with a bundled supported MTP
head*), поэтому 9B всегда работает без MTP. Честное сравнение «железа» — 9B против 27B **без** MTP; повседневная настройка
27B — **с** MTP, её тоже показываем. Прогон 9B: 3 декабря 11:04–14:29, от сети, высокая мощность.

Ниже: полнота данных → скорость → качество (парные тесты на одних и тех же вопросах) → длинный контекст → память →
энергия и MGSM EN/RU (`bench5.py`, если блок уже прогнан).
""")
code("""
dm = load_all(with_9b=True)
# Accuracy does not depend on background CPU load: quality rows keep requests from interference windows
# (those windows matter only for speed); invalid loads are still dropped.
dq = dm[dm.load_valid.astype(bool) & dm.power_condition.eq("ac_highpower")].copy()
dm = dm[dm.load_valid.astype(bool) & ~dm.interfered & dm.power_condition.eq("ac_highpower")].copy()
M27, M9 = "qwen3.8-27b", "qwen3.5-9b"
NAME = {M27: "27B", M9: "9B"}
# MTP по факту, а не по способу загрузки: черновые токены есть только при работающем MTP
dm["mtp_on"] = dm.draft_total.fillna(0) > 0
dm["config"] = np.where(dm.model.eq(M9), "9B", np.where(dm.mtp_on, "27B · MTP", "27B · без MTP"))
print("Строк (сеть, высокая мощность, без помех и подменённых загрузок):", dm.groupby("model").size().to_dict())
cnt = dm[dm.kind.ne("error")].groupby(["source", "block", "model"]).size().unstack(fill_value=0).rename(columns=NAME)
err = dm[dm.kind.eq("error")].groupby(["block", "model"]).size().unstack(fill_value=0).rename(columns=NAME)
display(cnt)
print("Строки-ошибки (не загрузилось / нехватка памяти):"); display(err if len(err) else "нет")
""")
md("""
### 16.1 Скорость

Потолок генерации задаёт пропускная способность памяти: каждый токен читает все веса.
273 ГБ/с ÷ 14.35 ГБ ≈ 19 ток/с для 27B и 273 ÷ 5.68 ≈ 48 ток/с для 9B. Обработка промпта упирается в вычисления,
поэтому зависит от числа параметров, а не от размера файла.
""")
code("""
dec = dm[dm.block.isin(["decode_repeat", "llamabench"]) & dm.decode_tps.notna() & (dm.completion_tokens >= 100)
         & (dm.block.ne("llamabench") | dm.test.astype(str).str.startswith("tg"))]
groups = []
for cfg in ["27B · MTP", "27B · без MTP", "9B"]:
    for blk, lab in (("decode_repeat", "ответ 300 токенов"), ("llamabench", "llama-bench tg")):
        s = dec[(dec.config == cfg) & (dec.block == blk)].decode_tps
        if len(s):
            groups.append((f"{cfg} · {lab}", s))
fig, ax = plt.subplots(figsize=(9, 0.55 * len(groups) + 1.6))
dots_ci(ax, groups, colors=[PAL[0] if g[0].startswith("27B · MTP") else PAL[1] if g[0].startswith("27B") else PAL[2] for g in groups])
ax.set_xlabel("токенов в секунду (генерация)"); ax.set_xlim(0, 273 / 5.68 * 1.1)
for x, lab in ((273 / 14.35, "потолок 27B"), (273 / 5.68, "потолок 9B")):
    ax.axvline(x, color=BASE, linewidth=1, linestyle="--", zorder=1)
    ax.annotate(lab, (x, 0), xycoords=("data", "axes fraction"), xytext=(3, 3), textcoords="offset points",
                fontsize=9, color=INK2, va="bottom")
header(fig, "Генерация: 9B вдвое быстрее 27B", "точка — запрос, черта — среднее, линия — 95% CI; пунктир — потолок памяти 273 ГБ/с ÷ размер файла"); show(fig)
display(describe(dec, ["config", "block"], "decode_tps")[["n", "mean", "ci95_lo", "ci95_hi", "cv_%"]])
a = dec[(dec.config == "9B") & (dec.block == "llamabench")].decode_tps
b = dec[(dec.config == "27B · без MTP") & (dec.block == "llamabench")].decode_tps
c = dec[(dec.config == "27B · MTP") & (dec.block == "decode_repeat")].decode_tps
d9 = dec[(dec.config == "9B") & (dec.block == "decode_repeat")].decode_tps
display(pd.DataFrame([compare(a, b, "9B llama-bench", "27B без MTP llama-bench"),
                      compare(d9, c, "9B ответ 300", "27B с MTP ответ 300")]))
print(f"Доля потолка памяти (llama-bench tg): 27B {b.mean() / (273 / 14.35):.0%}, 9B {a.mean() / (273 / 5.68):.0%}")
""")
code("""
# Обработка промпта: одна и та же серия длин (prefill_sizes) и длинные документы до 85% окна (ctx_boundary_cli)
pf = dm[(dm.block.isin(["prefill_sizes"]) | (dm.block.eq("ctx_boundary_cli") & dm.kind.isin(["prefill", "long_prefill"])))
        & dm.prefill_tps.notna() & (dm.prompt_tokens >= 400) & (dm.prefill_tps < 2000)]
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, (m, g) in enumerate(pf.groupby("model")):
    g = g.assign(bucket=(2 ** np.round(np.log2(g.prompt_tokens))).astype(int))
    t = g.groupby("bucket").prefill_tps.agg(["mean", "count", lambda x: ci_mean(x)[1], lambda x: ci_mean(x)[2]])
    t.columns = ["mean", "n", "lo", "hi"]
    col = PAL[0] if m == M27 else PAL[2]
    ax.plot(t.index, t["mean"], marker="o", color=col, linewidth=2, markersize=8, markeredgecolor=SURF, markeredgewidth=2, label=NAME[m])
    # CI band only over the fixed-size series (prefill_sizes, ≥ 2 requests of the same length); the long-document
    # points are single requests of different lengths, and pooling them into one bucket would draw a false band
    band = t[(t.n >= 2) & (t.index <= 16384)]
    ax.fill_between(band.index, band["lo"].fillna(band["mean"]), band["hi"].fillna(band["mean"]), color=col, alpha=0.15, linewidth=0)
    last = t.iloc[-1]
    ax.annotate(f"{last['mean']:.0f}", (t.index[-1], last["mean"]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
log_axis(ax, "x", ticks=[512, 2048, 8192, 32768, 131072], base=2)
ax.set_xlabel("токенов в промпте"); ax.set_ylabel("токенов в секунду"); ax.set_ylim(bottom=0)
header(fig, "Обработка промпта: 9B в 3–4 раза быстрее", "среднее и 95% CI по запросам; длинные точки — один документ на 85% окна", legend=ax); show(fig)
t = pf.assign(k=(pf.prompt_tokens / 1024).round()).pivot_table(index="k", columns="model", values=["prefill_tps", "ttft_s"], aggfunc="mean").round(1)
display(t.rename(columns=NAME))
""")
md("""
### 16.2 Качество: одни и те же вопросы, парные тесты

Обе модели отвечали на **одинаковые** вопросы с одинаковыми лимитами токенов, поэтому сравнение парное: тест Макнемара
(точный биномиальный) по вопросам, где модели разошлись, с поправкой Холма на число наборов. Ответ, обрезанный лимитом,
засчитан как ошибка; доля обрезанных показана отдельно, потому что 9B с thinking рассуждает дольше и чаще упирается в лимит.
Где перепрогон с большим лимитом закрыл все обрезанные ответы (раздел 16.7), здесь уже цифры с большим лимитом
(столбец «лимит»): нерешённые ответы засчитаны как ошибки.
""")
code("""
QB = ["gsm8k", "mmlu", "mmlu_ru", "mmlu_pro", "humaneval", "ifeval_ru", "niah", "structured", "tools_multiturn", "tools", "quality", "thinking", "mgsm"]
KEYS = ["q", "lang", "case", "round", "i", "turn", "kind", "depth", "target_tokens", "mode", "task", "test", "thinking", "expected"]
qq = dq[dq.block.isin(QB) & dq.auto_ok.notna()].copy()
qq = qq[~(qq.block.eq("mgsm") & qq.model.eq(M27) & qq.mtp.ne("on"))]  # 27B MGSM: the everyday load with MTP
qq["setting"] = np.where(qq.block.isin(["gsm8k", "mmlu_pro"]), "thinking " + qq.thinking.fillna("off").astype(str),
                         np.where(qq.block.eq("mgsm"), qq.lang.astype(str), ""))
qq["key"] = qq[[k for k in KEYS if k in qq]].astype(str).agg("|".join, axis=1)
rows = []
for (blk, st), g in qq.groupby(["block", "setting"]):
    p = g.pivot_table(index="key", columns="model", values="auto_ok", aggfunc="first").dropna()
    if not {M27, M9} <= set(p):
        continue
    b = int(((p[M27] == 1) & (p[M9] == 0)).sum()); c = int(((p[M27] == 0) & (p[M9] == 1)).sum())
    tr = g[g.key.isin(p.index)].groupby("model").finish.apply(lambda x: (x == "length").mean())
    lo27, hi27 = wilson(int(p[M27].sum()), len(p)); lo9, hi9 = wilson(int(p[M9].sum()), len(p))
    rows.append({"набор": blk + (f" · {st}" if st else ""), "пар": len(p),
                 "27B": p[M27].mean(), "27B_lo": lo27, "27B_hi": hi27, "9B": p[M9].mean(), "9B_lo": lo9, "9B_hi": hi9,
                 "только 27B": b, "только 9B": c,
                 "p_mcnemar": stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0,
                 "обрезано 27B": tr.get(M27, np.nan), "обрезано 9B": tr.get(M9, np.nan)})
cmp_q = pd.DataFrame(rows).set_index("набор")
# Sets closed by the token-cap re-run (section 16.7): large-cap numbers, unresolved answers counted as errors
qv = S.quality_view(K)
for st in qv.index[qv["лимит"].eq("большой")]:
    if st in cmp_q.index:
        n = int(cmp_q.loc[st, "пар"])
        for m in ("27B", "9B"):
            cmp_q.loc[st, m] = qv.loc[st, m]
            cmp_q.loc[st, [f"{m}_lo", f"{m}_hi"]] = wilson(int(round(qv.loc[st, m] * n)), n)
        cmp_q.loc[st, ["только 27B", "только 9B"]] = qv.loc[st, ["только 27B", "только 9B"]].values
        cmp_q.loc[st, "p_mcnemar"] = qv.loc[st, "p"]
cmp_q["лимит"] = qv["лимит"].reindex(cmp_q.index).fillna("исходный")
cmp_q["p_holm"] = holm(cmp_q.p_mcnemar)
display(cmp_q.round(3))

fig, ax = plt.subplots(figsize=(9.5, 0.5 * len(cmp_q) + 1.8))
y = np.arange(len(cmp_q))[::-1]
for col, color, dy, lab in ((("27B", "27B_lo", "27B_hi"), PAL[0], 0.13, "Qwen3.8-27B"), (("9B", "9B_lo", "9B_hi"), PAL[2], -0.13, "Qwen3.5-9B")):
    r, lo, hi = cmp_q[col[0]], cmp_q[col[1]], cmp_q[col[2]]
    ax.errorbar(r, y + dy, xerr=[np.clip(r - lo, 0, None), np.clip(hi - r, 0, None)], fmt="o", color=color, ecolor=color, elinewidth=1.4, capsize=0,
                markersize=8, markeredgecolor=SURF, markeredgewidth=2, label=lab, zorder=3)
for yi, (_, row) in zip(y, cmp_q.iterrows()):
    mark = "значимо" if row.p_holm < 0.05 else ""
    ax.annotate(f"{row['27B']:.0%} / {row['9B']:.0%}  {mark}", xy=(1, yi), xycoords=("axes fraction", "data"),
                xytext=(10, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
ax.set_yticks(y, cmp_q.index); ax.set_xlim(0, 1.03); ax.set_xticks(np.linspace(0, 1, 6)); pct_axis(ax); ax.grid(axis="y", visible=False)
header(fig, "Точность 27B против 9B на одних и тех же вопросах",
       "линии — 95% интервал Уилсона; «значимо» — парный тест Макнемара, p < 0.05 после поправки Холма", legend=ax); show(fig)
""")
md("""
### 16.3 Длинный контекст и память

`ctx_boundary_cli.py` загружает модель обычным путём (`lms load -c N --parallel 1`), сверяет фактический контекст
через `lms ps` после каждого запроса и подаёт документ на 85% окна: окно, которое загружается, но не держит длинный
документ, бесполезно. 27B на 24 ГБ упирается в 48k; 9B проверена до 128k.
""")
code("""
cb = dm[dm.block.eq("ctx_boundary_cli")]
if len(cb):
    cb = cb.assign(ctx_k=cb.variant.str.extract(r"ctx(\\d+)k")[0].astype(float))
    t = cb.groupby(["model", "ctx_k"]).apply(lambda g: pd.Series({
        "загрузилось и ответило": bool((g.kind == "long_prefill").any()),
        "ошибок": int((g.kind == "error").sum()),
        "токенов в длинном промпте": g.loc[g.kind == "long_prefill", "prompt_tokens"].max(),
        "минут на длинный промпт": g.loc[g.kind == "long_prefill", "wall_s"].max() / 60,
        "промпт, ток/с": g.loc[g.kind == "long_prefill", "prefill_tps"].max(),
        "генерация, ток/с": g.loc[g.kind == "decode", "decode_tps"].mean()})).round(1)
    display(t.rename(index=NAME, level=0))
mem = dm[dm.source.isin(["bench2", "bench4"]) & dm.kind.ne("error")]
display(mem.groupby("model").agg(запросов=("ts", "size"), свободно_RAM_мин=("mem_free_pct", "min"),
                                 свободно_RAM_медиана=("mem_free_pct", "median"), своп_ГБ_макс=("swap_used_mb", lambda x: x.max() / 1024),
                                 подкачка_МБ_с_медиана=("pagein_mb_per_s", "median"),
                                 процесс_ГБ_медиана=("server_footprint_gb", "median")).rename(index=NAME).round(2))
""")
md("""
### 16.4 Энергия и MGSM: английский против русского (`bench5.py`)

`power`: macmon каждые 0.5 с во время запроса — ватты чипа, GPU, памяти и всей системы, температура, вентилятор;
джоули на токен = средняя мощность × время ÷ токены. `mgsm`: 150 задач MGSM, каждая на английском и на русском
(порядок языков чередуется), лимит 700 токенов, без thinking: парный тест Макнемара внутри каждой модели.
""")
code("""
pw = dm[dm.block.eq("power")] if "chip_w" in dm else dm.iloc[0:0]
if len(pw):
    pw = pw.assign(cfg=np.where(pw.model.eq(M9), "9B", np.where(pw.mtp.eq("on"), "27B · MTP", "27B · без MTP")))
    # Джоули на токен считаем здесь, а не берём из скрипта: для prefill скрипт делит на 8 токенов ответа (~100 Дж —
    # бессмыслица). Генерация: на токен ответа; промпт: на токен промпта; простой: только ватты.
    per = np.where(pw.kind.eq("prefill"), pw.prompt_tokens, np.where(pw.kind.eq("decode"), pw.completion_tokens, np.nan))
    pw["chip_j_per_tok"] = pw.chip_w * pw.wall_s / per
    pw["sys_j_per_tok"] = pw.sys_w * pw.wall_s / per
    cols = [c for c in ("chip_w", "gpu_w", "ram_w", "sys_w", "chip_j_per_tok", "sys_j_per_tok", "decode_tps", "prefill_tps",
                        "gpu_temp_c", "gpu_temp_max_c", "cpu_temp_c", "fan_rpm", "gpu_freq_mhz") if c in pw]
    print("Дж/токен: генерация — на токен ответа, промпт — на токен промпта; idle_loaded — модель загружена и ждёт (только ватты)")
    display(pw.groupby(["cfg", "kind"])[cols].mean().round(3))
    print("Пиковая температура GPU, °C:", pw.groupby(["cfg", "kind"]).gpu_temp_max_c.max().round(0).to_dict(),
          "| флаг thermal_warning (pmset) срабатывал:", int(pw.thermal_warning.fillna(False).astype(bool).sum()), "раз")
    dd = pw[pw.kind.eq("decode") & pw.sys_j_per_tok.notna()]
    if dd.cfg.nunique() > 1:
        order = [c for c in ("27B · MTP", "27B · без MTP", "9B") if c in set(dd.cfg)]
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(order) + 1.6))
        dots_ci(ax, [(c, dd[dd.cfg == c].sys_j_per_tok) for c in order],
                colors=[PAL[0] if c == "27B · MTP" else PAL[1] if c.startswith("27B") else PAL[2] for c in order], fmt="{:.2f}")
        ax.set_xlabel("джоулей на токен, весь Mac (sys_w × время ÷ токены)"); ax.set_xlim(left=0)
        header(fig, "Энергия на токен при генерации", "ответ 600 токенов; точка — запрос, черта — среднее, линия — 95% CI"); show(fig)
else:
    print("Блок power ещё не прогнан (results/bench5.jsonl, results/qwen3.5-9b/bench5.jsonl)")
mg = dq[dq.block.eq("mgsm") & ~(dq.model.eq(M27) & dq.mtp.ne("on"))] if "lang" in dq else dq.iloc[0:0]
if len(mg):
    display(rate_table(mg, ["model", "lang"]).rename(index=NAME, level=0))
    for m, g in mg.groupby("model"):
        p = g.pivot_table(index="q", columns="lang", values="auto_ok", aggfunc="first").dropna()
        if {"en", "ru"} <= set(p):
            b = int(((p.en == 1) & (p.ru == 0)).sum()); c = int(((p.en == 0) & (p.ru == 1)).sum())
            print(f"{NAME.get(m, m)}: пар {len(p)}, EN {p.en.mean():.1%}, RU {p.ru.mean():.1%}; только EN {b}, только RU {c}; "
                  f"McNemar p = {stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0:.4f}; "
                  f"обрезано {g.finish.eq('length').mean():.1%}")
else:
    print("Блок mgsm ещё не прогнан")
""")
md("""
### 16.5 Что из этого следует

Вывод собирается из таблиц выше (ячейка ниже печатает его по данным, а не заранее написанным текстом).
""")
code("""
def g(cfg, blk):
    s = dec[(dec.config == cfg) & (dec.block == blk)].decode_tps
    return s.mean() if len(s) else float("nan")
sig = cmp_q[cmp_q.p_holm < 0.05]
print(f"Скорость генерации: 9B {g('9B', 'decode_repeat'):.1f} ток/с против 27B {g('27B · MTP', 'decode_repeat'):.1f} (с MTP) "
      f"и {g('27B · без MTP', 'llamabench'):.1f} (без MTP, llama-bench).")
print("Наборы, где 27B значимо лучше после поправки Холма:", ", ".join(sig[sig["27B"] > sig["9B"]].index) or "нет")
print("Наборы, где 9B значимо лучше:", ", ".join(sig[sig["9B"] > sig["27B"]].index) or "нет")
ns = cmp_q[cmp_q.p_holm >= 0.05]
print("Без значимой разницы:", ", ".join(f"{i} ({r['27B']:.0%}/{r['9B']:.0%})" for i, r in ns.iterrows()))
raw = cmp_q[(cmp_q.p_mcnemar < 0.05) & (cmp_q.p_holm >= 0.05)]
print("Из них p < 0.05 до поправки (направление, не доказательство):",
      ", ".join(f"{i} ({r['27B']:.0%}/{r['9B']:.0%}, p={r.p_mcnemar:.3f})" for i, r in raw.iterrows()) or "нет")
# Общий парный тест по всем вопросам: сеты thinking on — повтор тех же вопросов, поэтому они не входят (иначе пары зависимы)
base = cmp_q[~cmp_q.index.str.contains("thinking on")]
b27, b9 = int(base["только 27B"].sum()), int(base["только 9B"].sum())
print(f"Все наборы без thinking вместе: только 27B прав в {b27} парах, только 9B — в {b9}; "
      f"McNemar p = {stats.binomtest(min(b27, b9), b27 + b9, 0.5).pvalue:.2g}. "
      f"27B впереди в {int((cmp_q['27B'] > cmp_q['9B']).sum())} наборах из {len(cmp_q)}.")
""")

md("## 17. Сводка проверки гипотез")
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

## 18. Ограничения
- Одна машина, один квант на модель; выборки качества — подвыборки официальных наборов (интервалы в разделе 14).
- IFEval-ru — наши собственные проверяемые инструкции по образцу IFEval, а не официальный набор; разбиение на предложения упрощённое (сокращения вроде «т.е.» его ломают).
- Фон macOS (индексация, другие программы) не контролировался полностью; поэтому записаны подкачка, своп и загрузка GPU.
- Порядок блоков не рандомизирован: возможен дрейф (нагрев, фрагментация памяти). Блок `sustained` оценивает нагрев.
- Режимы питания переключались вручную; точное время переключения на батарее восстановлено по скачку скорости.
""")


def main() -> None:
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    import nb_story  # reader-facing layer: summary, "what it means" after each section, recommendations
    CELLS[:] = nb_story.weave(CELLS)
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
