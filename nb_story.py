"""The reader-facing layer of analysis.ipynb: summary up front, "what it means" after each section, the two-model
comparison across every block, the answer-length re-run, and the final recommendations.

build_notebook.py calls weave(CELLS) before writing the notebook. Each entry below is placed relative to a markdown
cell of build_notebook.py found by the start of its text, so the analysis cells themselves stay untouched.
All numbers in the text come from nb_summary.py at run time.
"""
from __future__ import annotations

# (anchor: start of a markdown cell in build_notebook.py, where: "before" | "after", cells: [(kind, source)])
LOAD = """
# Слой выводов: все цифры в текстах ниже считаются из данных (nb_summary.py), а не вписаны руками
import nb_summary as S
from nb_summary import md
K = S.collect(load_all(with_9b=True))
"""

DASHBOARD = """
# 27B против 9B на одном листе: пять вопросов, которые определяют выбор модели
sp, cx, en = K["speed"], K["ctx"], K["energy"]
def _e(cfg):
    try:
        return en.loc[(cfg, "decode"), "sys_j"]
    except KeyError:
        return float("nan")
panels = [
    ("генерация ответа, ток/с", [sp[S.M27]["decode_everyday"], sp[S.M9]["decode_everyday"]], "{:.0f}", "больше — лучше"),
    ("чтение промпта 2k, ток/с", [sp[S.M27]["pp2048"], sp[S.M9]["pp2048"]], "{:.0f}", "больше — лучше"),
    (f"первый ход агента ({S.OPENCLAW_PROMPT // 1000}k), с", [sp[S.M27]["ttft_openclaw"], sp[S.M9]["ttft_openclaw"]], "{:.0f}", "меньше — лучше"),
    ("рабочий контекст, тыс. токенов", [cx[S.M27]["max_ok_k"], cx[S.M9]["max_ok_k"]], "{:.0f}", "больше — лучше"),
    ("энергия на токен, Дж (весь Mac)", [_e("27B · MTP"), _e("9B")], "{:.1f}", "меньше — лучше"),
]
fig, axes = plt.subplots(1, len(panels), figsize=(12, 2.6))
for ax, (title, vals, fmt, hint) in zip(axes, panels):
    ax.barh([1, 0], vals, color=[PAL[0], PAL[2]], height=0.62)
    for y, v in zip([1, 0], vals):
        ax.annotate(fmt.format(v), (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=10, color=INK)
    ax.set_yticks([1, 0], ["27B", "9B"]); ax.set_xlim(0, max(vals) * 1.35); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False); ax.grid(False); ax.tick_params(axis="y", labelcolor=INK)
    panel(ax, title); ax.set_xlabel(hint, fontsize=8.5, color=INK2)
header(fig, "Qwen3.8-27B против Qwen3.5-9B на M4 Pro 24 ГБ",
       "27B — с MTP (повседневная настройка), обе модели от сети, высокая мощность; качество — в таблице выше и в разделе 16.2")
show(fig)
"""

SIDE = """
t = S.side_by_side(K)
display(t.round({"27B": 1, "9B": 1, "9B ÷ 27B": 2, "p (Уэлч)": 4}))
if len(t):
    parts = [(w, t.loc[w]) for w in ("генерация", "чтение промпта") if w in t.index.get_level_values(0)]
    fig, axes = plt.subplots(1, len(parts), figsize=(12, 0.27 * max(len(g) for _, g in parts) + 1.9))
    for ax, (w, g), col in zip(np.atleast_1d(axes), parts, (PAL[0], PAL[1])):
        y = np.arange(len(g))[::-1]
        ax.scatter(g["9B ÷ 27B"], y, color=col, s=42, edgecolor=SURF, linewidth=1.5, zorder=3)
        med = g["9B ÷ 27B"].median()
        ax.axvline(med, color=col, linewidth=1, linestyle="--", zorder=1)
        ax.annotate(f"медиана {med:.1f}×", (med, len(g) - 0.4), xytext=(4, 0), textcoords="offset points", fontsize=9, color=INK2)
        ax.set_yticks(y, g.index, fontsize=8); ax.set_ylim(-0.7, len(g) + 0.2)
        log_axis(ax, "x", ticks=[1, 1.5, 2, 3, 4]); ax.set_xlim(1, 4.5); ax.grid(axis="y", visible=False)
        panel(ax, w); ax.set_xlabel("во сколько раз 9B быстрее (лог. шкала)")
    header(fig, "Во сколько раз 9B быстрее 27B: каждый тест скорости",
           "одинаковые промпты и загрузки у обеих моделей; пунктир — медиана; ответы из кэша промпта не включены")
    show(fig)
md(S.side_by_side_insight(t))
"""

CAP = """
cap = K["cap"]
if S.cap_done(K):
    display(cap[cap["обрезано при старом лимите"] > 0].round(3))
    sh = cap[cap["обрезано при старом лимите"] > 0].reset_index()
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(sh) + 1.9))
    y = np.arange(len(sh))[::-1]
    for yi, (_, r) in zip(y, sh.iterrows()):
        col = PAL[0] if r["модель"] == "27B" else PAL[2]
        lo, hi = r["нижняя граница"], r["верхняя граница"]
        ax.plot([r["старый лимит: точность"], lo], [yi, yi], color=BASE, linewidth=2, zorder=2)
        if hi - lo > 1e-9:
            ax.plot([lo, hi], [yi, yi], color=col, linewidth=7, alpha=0.3, solid_capstyle="round", zorder=2)
        ax.scatter(r["старый лимит: точность"], yi, color=SURF, edgecolor=col, s=60, linewidth=2, zorder=3)
        ax.scatter(lo, yi, color=col, s=60, edgecolor=SURF, linewidth=1.5, zorder=4)
    ax.set_yticks(y, [f"{r['модель']} · {S.LABEL.get(r['набор'], r['набор'])}" for _, r in sh.iterrows()])
    ax.set_xlim(0, 1); pct_axis(ax); ax.grid(axis="y", visible=False)
    header(fig, "Точность до и после снятия лимита длины ответа",
           "кольцо — старый лимит (обрезанный ответ = ошибка); точка — большой лимит, нерешённые ответы = ошибка (как в таблицах);\\n"
           "полоса — до какой точности можно дойти, если все нерешённые ответы верны")
    show(fig)
    if len(K["pairs_big"]):
        print("27B против 9B с большим лимитом (парный Макнемар, Холм):")
        display(K["pairs_big"].round(3))
else:
    tr = K["q"].groupby(["model", "set"]).agg(n=("cut", "size"), обрезано=("cut", "sum"),
                                              точность=("auto_ok", "mean"))
    tr["только законченные"] = K["q"][~K["q"].cut].groupby(["model", "set"]).auto_ok.mean()
    display(tr[tr["обрезано"] > 0].rename(index=S.NAME, level=0).round(3))
md(S.cap_insight(K))
"""

STORY: list[tuple[str, str, list[tuple[str, str]]]] = [
    ("## 1. Окружение", "before", [
        ("code", LOAD),
        ("code", "md(S.headline(K))"),
        ("code", DASHBOARD),
        ("code", "md(S.chain(K))"),
        ("markdown", "Дальше — подробности по каждому вопросу. После каждого раздела стоит блок **«Что это значит»**: вывод "
                     "простыми словами и что он даёт на практике. Разделы 1–15 — подробный разбор 27B (на ней шла основная "
                     "часть экспериментов); раздел 16 — та же методика на 9B и прямое сравнение; раздел 19 — рекомендации."),
    ]),
    ("## 3. Память", "before", [("code", 'md(S.insight(K, "power"))')]),
    ("**Потолок пропускной способности.**", "before", [("code", 'md(S.insight(K, "memory"))')]),
    ("## 4. Генерация", "before", [("code", 'md(S.insight(K, "bandwidth"))')]),
    ("## 5. Обработка промпта", "before", [("code", 'md(S.insight(K, "decode"))')]),
    ("## 6. MTP", "before", [("code", 'md(S.insight(K, "prefill"))')]),
    ("## 7. Кэш", "before", [("code", 'md(S.insight(K, "mtp"))')]),
    ("## 8. Настройки движка", "before", [("code", 'md(S.insight(K, "prefix"))')]),
    ("## 9. Длительная нагрузка", "before", [("code", 'md(S.insight(K, "engine"))')]),
    ("## 10. Вызов инструментов", "before", [("code", 'md(S.insight(K, "heat"))')]),
    ("## 11. Стандартные бенчмарки", "before", [("code", 'md(S.insight(K, "tools"))')]),
    ("## 12. Детерминизм", "before", [("code", 'md(S.insight(K, "quality"))')]),
    ("## 13. Сколько реально ждать", "before", [("code", 'md(S.insight(K, "determinism"))')]),
    ("## 13a.", "before", [("code", 'md(S.insight(K, "waits"))')]),
    ("## 16. Qwen3.8-27B против Qwen3.5-9B", "before", [("code", 'md(S.insight(K, "official"))')]),
    ("## 17. Сводка проверки гипотез", "before", [
        ("markdown", "### 16.6 Все тесты скорости и настроек: 27B и 9B бок о бок\n\n"
                     "Каждый блок, прогнанный на обеих моделях с одинаковыми промптами и загрузкой: среднее, отношение "
                     "скоростей и тест Уэлча. Это проверка, что вывод «9B быстрее в N раз» не зависит от выбранного теста."),
        ("code", SIDE),
        ("markdown", "### 16.7 Лимит длины ответа: исходный против большого\n\n"
                     "В исходном прогоне ответ ограничивался 700–800 токенами без рассуждений и 3500–4000 с ними; обрезанный "
                     "ответ засчитывался как ошибка. `bench6.py` перепрогоняет **только обрезанные** ответы с лимитом 8192 "
                     "(без рассуждений) и 30 000 (с рассуждениями). Законченные ответы не меняются: лимит влияет только на место "
                     "обрыва. Новый ответ засчитывается, только если он тоже длиннее старого лимита — то есть это ответ из того же "
                     "«длинного» случая; короткий новый ответ отбрасывается и задача прогоняется снова (до 4 раз). Так оценка "
                     "не завышается за счёт случайно коротких ответов. Исходные результаты сохранены как отдельная конфигурация."),
        ("code", CAP),
    ]),
    ("## 18. Ограничения", "before", [
        ("markdown", "### Все гипотезы: вердикты по данным"),
        ("code", "display(S.hypotheses(K))"),
    ]),
]
# Text replacements in build_notebook.py cells (kept here so that file needs only the one weave() call)
REPLACE = [
    ("Остальные вердикты (MTP, кэш, KV, батч, контекст, качество) сформулированы в README по таблицам разделов 6–12.\n\n", ""),
    ("**Движок:** LM Studio 0.4.29", "**Вторая модель для сравнения:** Qwen3.5-9B, GGUF unsloth Q4_K_M, 5.68 ГБ (раздел 16).\n"
                                     "**Движок:** LM Studio 0.4.29"),
    ("4. Сколько реально ждать ответа на типичные задачи, включая первый ход агента OpenClaw с промптом ~14k токенов?",
     "4. Сколько реально ждать ответа на типичные задачи, включая первый ход агента OpenClaw с промптом ~14k токенов?\n"
     "5. Какую модель выбрать для каких задач: 27B или 9B? (ответ — «Главное» ниже и раздел 19)"),
    ("- Режимы питания переключались вручную; точное время переключения на батарее восстановлено по скачку скорости.",
     "- Режимы питания переключались вручную; точное время переключения на батарее восстановлено по скачку скорости.\n"
     "- Исходные лимиты длины ответа (700–800 / 3500–4000 токенов) занижали точность; обрезанные ответы перепрогнаны с "
     "большим лимитом (16.7), но с другой случайной выборкой ответа — оценка несмещённая, но не тот же самый ответ.\n"
     "- Тесты энергии — короткие (3 ответа и 2 промпта на конфигурацию): годятся для порядка величин, не для точных процентов."),
]
TAIL = [("code", "md(S.recommendations(K))")]


def weave(cells: list[tuple[str, str]]) -> list[tuple[str, str]]:
    out = list(cells)
    for old, new in REPLACE:
        hits = [i for i, (k, s) in enumerate(out) if old in s]
        if len(hits) != 1:
            raise ValueError(f"replace anchor found {len(hits)} times: {old[:60]!r}")
        k, s = out[hits[0]]
        out[hits[0]] = (k, s.replace(old, new))
    for anchor, where, add in STORY:
        hits = [i for i, (k, s) in enumerate(out) if k == "markdown" and s.lstrip().startswith(anchor)]
        if len(hits) != 1:
            raise ValueError(f"anchor found {len(hits)} times: {anchor!r}")
        i = hits[0] + (1 if where == "after" else 0)
        out[i:i] = [(k, s.strip("\n")) for k, s in add]
    return out + [(k, s.strip("\n")) for k, s in TAIL]
