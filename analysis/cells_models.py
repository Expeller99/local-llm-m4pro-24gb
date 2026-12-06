"""Code cells of the model-table notebooks (analysis_models_ru.ipynb, analysis_models_en.ipynb).

models_ru.md / models_en.md place a cell with `<!-- code: name -->`; build_paper.py --target models inserts it.
Every model of bench/models.toml that has data is included; nothing here names a model.
"""

CELLS: dict[str, str] = {}


def cell(name: str, src: str) -> None:
    CELLS[name] = src.strip("\n")


cell("lb_setup", """
import sys; sys.path.insert(0, "analysis")
%matplotlib inline
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from nb_helpers import *
import nb_summary as S, models as MD, leaderboard as LB
LANG = "__LANG__"
set_lang(LANG); style()
pd.set_option("display.max_columns", 30); pd.set_option("display.width", 200)

RAW = load_all(models="all", mode="latest")      # every model of the registry that has data, one data set each
K = LB.collect(RAW)
KS = K["models"]
nm = lambda k: MD.name(k)
pc = lambda x: "—" if x != x else f"{100 * x:.0f}%"
f1 = lambda x: "—" if x != x else f"{x:.1f}"
f0 = lambda x: "—" if x != x else f"{x:.0f}"
rows = []
for k in KS:
    r = MD.REG()[k].raw if k in MD.REG() else {}
    rid = K["runs"][k]
    rows.append({L("модель", "model"): nm(k), L("семейство", "family"): r.get("family", "—"),
                 L("архитектура", "architecture"): r.get("arch", "—"),
                 L("параметров, млрд (активных)", "parameters, B (active)"): f"{r.get('params_b', '—')} ({MD.REG()[k].active_b if k in MD.REG() else '—'})",
                 L("квантование", "quantization"): r.get("quant", "—"), L("файл, ГБ", "file, GB"): round(MD.file_gb(k), 2) if k in MD.REG() else None,
                 L("спекулятивное декодирование", "speculative decoding"): MD.spec(k),
                 L("данные", "data"): rid or L("строки статьи", "the paper's rows"),
                 L("запросов", "requests"): int(RAW.model.eq(k).sum())})
display(pd.DataFrame(rows).set_index(L("модель", "model")))
print(L(f"Моделей с данными: {len(KS)}; запросов: {len(RAW)}.", f"Models with data: {len(KS)}; requests: {len(RAW)}."))
""")

cell("lb_choice", """
t = K["choice"]
show_t = pd.DataFrame({
    L("типичный ответ агента, с", "typical agent answer, s"): t.answer_s.round(0),
    L("средняя точность", "mean accuracy"): t.mean_acc.map(pc),
    L("95% ДИ", "95% CI"): [f"{pc(a)}–{pc(b)}" for a, b in zip(t.acc_lo, t.acc_hi)],
    L("место (95% ДИ)", "rank (95% CI)"): [f"{a}" if a == b else f"{a}–{b}" for a, b in zip(t.rank_lo, t.rank_hi)] if "rank_lo" in t else "—",
    L("энергия на ответ, кДж", "energy per answer, kJ"): (t.j_answer / 1000).round(1),
    L("потолок контекста, тыс. токенов", "context ceiling, k tokens"): t.ctx_max_k,
    L("символов в секунду", "characters per second"): t.chars_s.round(0),
    L("файл, ГБ", "file, GB"): t.file_gb.round(2),
    L("граница Парето", "Pareto frontier"): t.pareto.map({True: "◆", False: ""})}).rename(index=nm).rename_axis(None)
display(show_t)
show(LB.fig_pareto(K))
ok = t.dropna(subset=["answer_s", "mean_acc"])
if len(ok):
    fast, acc = ok.answer_s.idxmin(), ok.mean_acc.idxmax()
    front = [nm(k) for k in ok.sort_values("answer_s").index if ok.loc[k, "pareto"]]
    tied = [nm(k) for k in ok.index if ok.loc[k, "rank_lo"] == 1] if "rank_lo" in ok else [nm(acc)]
    display(Markdown(L(
        f"**Итог.** Быстрее всех отвечает {nm(fast)} ({f0(ok.loc[fast, 'answer_s'])} с на типичный ход агента). "
        f"Наибольшая средняя точность — у {nm(acc)} ({pc(ok.loc[acc, 'mean_acc'])}); "
        + (f"первое место статистически не отделено у: {', '.join(tied)}. " if len(tied) > 1 else "её первое место устойчиво в бутстрепе. ")
        + f"На границе Парето (никакая другая модель не быстрее и не точнее одновременно): {', '.join(front)}. "
        "Модель вне границы проигрывает какой-либо другой и по времени, и по точности, поэтому выбирать имеет смысл только среди моделей границы: "
        "чем левее модель на рисунке, тем меньше ожидание, чем выше — тем меньше ошибок.",
        f"**Summary.** The fastest model is {nm(fast)} ({f0(ok.loc[fast, 'answer_s'])} s per typical agent turn). "
        f"The highest mean accuracy is {nm(acc)}'s ({pc(ok.loc[acc, 'mean_acc'])}); "
        + (f"first place is not statistically separated among: {', '.join(tied)}. " if len(tied) > 1 else "its first place is stable under the bootstrap. ")
        + f"On the Pareto frontier (no other model is both faster and more accurate): {', '.join(front)}. "
        "A model off the frontier loses to another on both time and accuracy, so the choice is among frontier models only: "
        "further left means less waiting, higher means fewer errors.")))
""")

cell("lb_speed", """
t = K["speed_t"]
show_t = pd.DataFrame({
    L("генерация, ток/с", "decode, tok/s"): t.decode.round(1),
    L("95% ДИ", "95% CI"): [f"{a:.1f}–{b:.1f}" if a == a else "—" for a, b in zip(t.decode_lo, t.decode_hi)],
    L("без MTP, ток/с", "without MTP, tok/s"): t.decode_plain.round(1),
    L("потолок, ток/с", "ceiling, tok/s"): t.ceiling.round(1),
    L("доля потолка", "share of ceiling"): t.bw_share.map(pc),
    L("чтение промпта 2k, ток/с", "prefill 2k, tok/s"): t.pp2048.round(0),
    L(f"первый токен на {LB.TYPICAL_PROMPT // 1000}k, с", f"first token at {LB.TYPICAL_PROMPT // 1000}k, s"): t.ttft_typical.round(0),
    L("символов на токен", "characters per token"): t.chars_per_token.round(2),
    L("символов в секунду", "characters per second"): t.chars_s.round(0),
    L("энергия, Дж/токен", "energy, J/token"): t.j_token.round(2),
    L("свободно RAM, медиана", "free RAM, median"): t.free_median.map(lambda x: "—" if x != x else f"{x:.0f}%")},
    ).rename(index=nm).rename_axis(None)
display(show_t)
""")

cell("lb_speed_fig", """
show(LB.fig_decode(K))
show(LB.fig_size(K))
t = K["speed_t"].dropna(subset=["decode"])
if len(t):
    fast = t.decode.idxmax()
    display(Markdown(L(
        f"Самая быстрая генерация — у {nm(fast)}: {f1(t.loc[fast, 'decode'])} ток/с ({f0(t.loc[fast, 'chars_s'])} символов в секунду). "
        "Без спекулятивного декодирования модели работают на "
        + ", ".join(f"{pc(t.loc[k, 'bw_share'])} ({MD.short(k)})" for k in t.index)
        + " от потолка полосы памяти: скорость определяется тем, сколько байт весов читается на токен, поэтому точки на втором рисунке лежат "
        "вдоль кривой потолка, а расстояние до неё показывает потери самого движка.",
        f"The fastest decode is {nm(fast)}'s: {f1(t.loc[fast, 'decode'])} tok/s ({f0(t.loc[fast, 'chars_s'])} characters per second). "
        "Without speculative decoding the models run at "
        + ", ".join(f"{pc(t.loc[k, 'bw_share'])} ({MD.short(k)})" for k in t.index)
        + " of the memory-bandwidth ceiling: speed is set by how many bytes of weights are read per token, so the points in the second "
        "figure lie along the ceiling curve, and the gap to it is the engine's own loss.")))
""")

cell("lb_quality", """
qt = K["quality_t"]
w = qt.pivot_table(index="set", columns="model", values="rate", aggfunc="first")
order = [s for s in LB.MAIN_SETS + LB.THINK_SETS + LB.EXTRA_SETS if s in w.index]
w = w.loc[order, [k for k in KS if k in w.columns]]
w.columns.name = None
n = qt.pivot_table(index="set", values="n", aggfunc="max").reindex(order)["n"]
fam = {"main": L("основной", "main"), "thinking": L("с рассуждениями", "with thinking"), "extra": L("дополнительный", "extra")}
show_t = w.map(pc).rename(columns=nm)
show_t.insert(0, L("вопросов", "items"), n.astype(int))
show_t.insert(0, L("семейство", "family"), [fam[LB.family(s)] for s in order])
show_t.index = [block_name(s) for s in order]
display(show_t)
un = qt.groupby("model").unresolved.sum()
if un.sum():
    print(L("Обрезанных при первом лимите и не перепроверенных ответов (засчитаны как ошибки): ",
            "Answers cut at the first cap and not re-run (counted as errors): ")
          + "; ".join(f"{nm(k)} {int(v)}" for k, v in un.items()))
""")

cell("lb_sets_fig", """
show(LB.fig_sets(K))
""")

cell("lb_cochran", """
c = K["cochran"]
if len(c):
    fam = {"main": L("основной", "main"), "thinking": L("с рассуждениями", "with thinking"), "extra": L("дополнительный", "extra")}
    show_t = pd.DataFrame({L("семейство", "family"): c.family.map(fam), L("общих вопросов", "common items"): c.n,
                           L("моделей", "models"): c.k, "Q": c.Q.round(2), "p": c.p.round(3), L("p (Холм)", "p (Holm)"): c.p_holm.round(3)})
    show_t.index = [block_name(s) for s in c.set]
    display(show_t)
    sig = [block_name(s) for s, p in zip(c.set, c.p_holm) if p < 0.05]
    display(Markdown(L(
        "Различие между моделями после поправки Холма есть в наборах: " + (", ".join(sig) if sig else "ни в одном") + ".",
        "After the Holm correction the models differ on: " + (", ".join(sig) if sig else "no set") + ".")))
""")

cell("lb_pairs", """
p = K["pairs"]
if len(p):
    VER = {"=": L("не различимы", "not distinguishable"), "?": L("не ясно (обрезанные ответы)", "unclear (cut answers)")}
    show_t = pd.DataFrame({
        L("набор", "set"): p.set.map(block_name), "A": p.A.map(MD.short), "B": p.B.map(MD.short), "n": p.n,
        L("точность A", "accuracy A"): p.acc_A.map(pc), L("точность B", "accuracy B"): p.acc_B.map(pc),
        L("A − B, п.п.", "A − B, pp"): (100 * p["diff"]).round(1),
        L("только A / только B", "only A / only B"): [f"{a} / {b}" for a, b in zip(p.only_A, p.only_B)],
        "p": p.p.round(3), L("p (Холм)", "p (Holm)"): p.p_holm.round(3), L("p (БХ)", "p (BH)"): p.p_bh.round(3),
        L("вывод", "verdict"): [VER.get(v, L(f"точнее {MD.short(v)}", f"{MD.short(v)} more accurate")) for v in p.verdict]})
    display(show_t.set_index([L("набор", "set"), "A", "B"]))
""")

cell("lb_ranks", """
r = K["ranks"]
if len(r):
    show_t = pd.DataFrame({L("средняя точность", "mean accuracy"): r.mean_acc.map(pc),
                           L("95% ДИ", "95% CI"): [f"{pc(a)}–{pc(b)}" for a, b in zip(r.acc_lo, r.acc_hi)],
                           L("место", "rank"): r["rank"],
                           L("место, 95% ДИ", "rank, 95% CI"): [f"{a}" if a == b else f"{a}–{b}" for a, b in zip(r.rank_lo, r.rank_hi)]},
                          ).rename(index=nm).rename_axis(None)
    display(show_t)
    print(L(f"Наборов в среднем: {int(r.sets.iloc[0])} (основное семейство, без рассуждений, общие для всех моделей).",
            f"Sets in the mean: {int(r.sets.iloc[0])} (main family, thinking off, shared by every model)."))
    if len(KS) > 1:
        show(LB.fig_heat(K))
""")

cell("lb_mde", """
m = LB.mde(K)
if len(m):
    show_t = pd.DataFrame({L("общих вопросов", "common items"): m.n, L("доля расхождений ψ", "discordant share ψ"): m.psi.round(3),
                           L("различимая разница, п.п.", "detectable difference, pp"): (100 * m.mde).round(1)})
    show_t.index = [block_name(s) for s in m.set]
    display(show_t)
""")

cell("lb_missing", """
t = LB.missing(K)
if len(t):
    t = t.rename(columns=nm)
    t.index = [block_name(b) for b in t.index]
    display(t)
else:
    print(L("У всех моделей есть все блоки.", "Every model has every block."))
""")
