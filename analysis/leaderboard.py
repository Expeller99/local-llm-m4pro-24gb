"""Comparison of any number of models for analysis_models_ru.ipynb / analysis_models_en.ipynb.

Speed, memory and energy come from nb_summary (the same functions as the paper, run for every model); quality is
compared on the items every model answered. Statistics for many models:
  - accuracy with a Wilson 95% interval; speed with a t 95% interval, no p-values (the interval is the result);
  - per set, Cochran's Q: is there any difference among the k models at all (generalises McNemar to k models);
  - per pair and set, the exact McNemar test; p adjusted by Holm (claims "A is more accurate than B") and by
    Benjamini-Hochberg (exploratory); sets with thinking are a separate family;
  - answers cut by the length cap and never re-run: a claim stands only if it holds when every such answer is
    counted for A and when every one is counted for B;
  - ranks with a bootstrap 95% interval over items (the same resampled items for every model);
  - the smallest difference each set can detect (MDE, paired design, power 0.8).
Speed is also given in characters per second: models of different families split text into different tokens.
"""
from __future__ import annotations

import itertools
import math

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm

import models as MD
import nb_summary as S
from nb_helpers import (BASE, GRID, INK, INK2, SURF, L, block_name, ci_mean, header, holm, panel, pct_axis, wilson)

TYPICAL_PROMPT = S.OPENCLAW_PROMPT   # tokens: the first turn of an agent with a long system prompt
TYPICAL_ANSWER = 500                 # tokens in a typical answer
BW = S.BW                            # GB/s, M4 Pro
NAN = float("nan")

# Main family (thinking off): the sets the average accuracy and the ranks are computed on.
MAIN_SETS = ["gsm8k · thinking off", "mmlu", "mmlu_ru", "mmlu_pro · thinking off", "humaneval", "ifeval_ru",
             "mgsm · en", "mgsm · ru", "tools_multiturn"]
THINK_SETS = ["gsm8k · thinking on", "mmlu_pro · thinking on"]
EXTRA_SETS = ["niah", "tools", "structured", "quality", "thinking"]   # small or near the ceiling: shown, not ranked


def family(st: str) -> str:
    return "thinking" if st in THINK_SETS else "main" if st in MAIN_SETS else "extra"


# ----------------------------------------------------------------------------- data
def collect(dm: pd.DataFrame) -> dict:
    mode = dm.attrs.get("mode", "latest")
    ks = S.models_in(dm)
    d = S.clean(dm)
    q = S.quality_items(dm)
    cap, raw_items = S.cap_rerun(q, mode)
    K = {"models": ks, "mode": mode, "dm": dm, "d": d, "speed": S.speed(d), "ctx": S.ctx_ceiling(d),
         "energy": S.energy(d), "memory": S.memory(d), "raw_items": raw_items, "cap": cap,
         "items": S.bound_items(raw_items, None),   # ok_b: large cap where re-run; an unresolved cut answer = error
         "mtp": {m: S.mtp_effect(d, m) for m in ks if MD.spec(m) != "none"},
         "skipped": {m: MD.skipped(m, mode) if m in MD.REG() else {} for m in ks},
         "runs": {m: MD.selection(m, mode)[1] if m in MD.REG() else None for m in ks}}
    K["speed_t"] = speed_table(K)
    K["quality_t"] = quality_table(K)
    K["pairs"] = pairs(K)
    K["cochran"] = cochran(K)
    K["ranks"], K["pair_diff"] = ranks(K)
    K["choice"] = choice(K)
    return K


def nm(k: str) -> str:
    return MD.name(k)


# ----------------------------------------------------------------------------- speed
def _energy(en: pd.DataFrame, k: str, kind: str) -> float:
    """Joules per token for the whole Mac in the everyday load (with speculative decoding if the model has it)."""
    sh = S.NAME.get(k, k)
    for c in (f"{sh} · MTP", sh, f"{sh} · без MTP"):
        if len(en) and (c, kind) in en.index:
            return float(en.loc[(c, kind), "sys_j"])
    return NAN


def chars_per_token(d: pd.DataFrame, k: str) -> float:
    """Median characters of answer text per generated token, on the decode tests (thinking off, same prompts for
    every model). Converts tokens per second to characters per second, comparable across tokenizers."""
    x = d[d.model.eq(k) & d.block.isin(["decode_repeat", "decode_length"]) & d.content.notna()
          & d.reasoning_tokens.fillna(0).eq(0) & (d.completion_tokens >= 50)]
    if not len(x):
        return NAN
    return float((x.content.astype(str).str.len() / x.completion_tokens).median())


def everyday_decode(d: pd.DataFrame, k: str) -> pd.Series:
    dr = d[d.block.eq("decode_repeat") & d.model.eq(k) & (d.completion_tokens >= 100)]
    return dr[dr.mtp_on].decode_tps if dr.mtp_on.any() else dr.decode_tps


def speed_table(K: dict) -> pd.DataFrame:
    rows = []
    for k in K["models"]:
        sp, cx, mem = K["speed"].get(k, {}), K["ctx"].get(k, {}), K["memory"].get(k, {})
        m, lo, hi = ci_mean(everyday_decode(K["d"], k))
        cpt = chars_per_token(K["d"], k)
        ttft = sp.get("ttft_openclaw", NAN)
        jd, jp = _energy(K["energy"], k, "decode"), _energy(K["energy"], k, "prefill")
        plain = sp.get("decode_plain", NAN)
        rows.append({"model": k, "decode": m, "decode_lo": lo, "decode_hi": hi, "spec": MD.spec(k),
                     "decode_plain": plain, "ceiling": BW / MD.size_gb(k) if k in MD.REG() else NAN,
                     "bw_share": sp.get("bw_share", NAN), "pp512": sp.get("pp512", NAN), "pp2048": sp.get("pp2048", NAN),
                     "ttft_typical": ttft, "chars_per_token": cpt, "chars_s": m * cpt,
                     "answer_s": ttft + TYPICAL_ANSWER / m if m else NAN,
                     "ctx_max_k": cx.get("max_ok_k", NAN), "j_token": jd, "j_answer": TYPICAL_PROMPT * jp + TYPICAL_ANSWER * jd,
                     "free_median": mem.get("free_median", NAN), "file_gb": MD.file_gb(k) if k in MD.REG() else NAN})
    return pd.DataFrame(rows).set_index("model")


# ----------------------------------------------------------------------------- quality
def quality_table(K: dict, col: str = "ok_b") -> pd.DataFrame:
    """Accuracy per model and set (Wilson 95% interval), share of answers cut at the first cap."""
    rows = []
    for (k, st), g in K["items"].groupby(["model", "set"]):
        x = g[col].dropna().astype(bool)
        lo, hi = wilson(int(x.sum()), len(x))
        rows.append({"model": k, "set": st, "family": family(st), "n": len(x), "correct": int(x.sum()),
                     "rate": x.mean() if len(x) else NAN, "wilson_lo": lo, "wilson_hi": hi, "cut": g.cut.mean(),
                     "unresolved": int((g.cut & ~g.resolved.astype(bool)).sum())})
    return pd.DataFrame(rows)


def _matrix(items: pd.DataFrame, st: str, ks: list[str], col: str = "ok_b") -> pd.DataFrame:
    """Items x models of one set, only items every model in ks answered."""
    g = items[items.set.eq(st) & items.model.isin(ks)]
    p = g.pivot_table(index="key", columns="model", values=col, aggfunc="first")
    return p[[k for k in ks if k in p]].dropna() if set(ks) <= set(p) else pd.DataFrame()


def bh(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    p = pd.Series(p, dtype=float)
    if not len(p):
        return p
    o = p.sort_values()
    adj = (o * len(p) / np.arange(1, len(p) + 1))[::-1].cummin()[::-1].clip(upper=1)
    return adj[p.index]


def pairs(K: dict) -> pd.DataFrame:
    """Every pair of models on every set they share: accuracies, discordant items, exact McNemar p, Holm and BH
    within the family of the set, and the verdict that holds under both bounds for unresolved cut answers."""
    ks, items, raw = K["models"], K["items"], K["raw_items"]
    rows = []
    for st in sorted(items.set.unique()):
        for a, b in itertools.combinations(ks, 2):
            p = _matrix(items, st, [a, b])
            if not len(p):
                continue
            oa, ob, pv = S.mcnemar(p[a], p[b])
            bound = {}
            for fav in (a, b):
                t = S.bound_items(raw, fav)
                pb = _matrix(t, st, [a, b])
                bound[fav] = (pb[a].mean() - pb[b].mean(), S.mcnemar(pb[a], pb[b])[2])
            rows.append({"set": st, "family": family(st), "A": a, "B": b, "n": len(p), "acc_A": p[a].mean(),
                         "acc_B": p[b].mean(), "diff": p[a].mean() - p[b].mean(), "only_A": oa, "only_B": ob, "p": pv,
                         "diff_favA": bound[a][0], "p_favA": bound[a][1], "diff_favB": bound[b][0], "p_favB": bound[b][1]})
    t = pd.DataFrame(rows)
    if not len(t):
        return t
    t["p_holm"], t["p_bh"], t["p_holm_favA"], t["p_holm_favB"] = NAN, NAN, NAN, NAN
    for fam, g in t.groupby("family"):
        t.loc[g.index, "p_holm"] = holm(g.p)
        t.loc[g.index, "p_bh"] = bh(g.p)
        t.loc[g.index, "p_holm_favA"] = holm(g.p_favA)
        t.loc[g.index, "p_holm_favB"] = holm(g.p_favB)

    def verdict(r) -> str:
        if r.p_holm >= 0.05:
            return "="
        win = r.A if r["diff"] > 0 else r.B
        # the bound that is least favourable to the winner must still show the same winner at p < 0.05
        d, p = (r.diff_favB, r.p_holm_favB) if win == r.A else (r.diff_favA, r.p_holm_favA)
        same = (d > 0) == (win == r.A)
        return win if same and p < 0.05 else "?"
    t["verdict"] = t.apply(verdict, axis=1)
    return t


def cochran(K: dict) -> pd.DataFrame:
    """Per set: Cochran's Q over the items all models answered (H0: all models are equally accurate)."""
    from statsmodels.stats.contingency_tables import cochrans_q
    ks, rows = K["models"], []
    if len(ks) < 2:
        return pd.DataFrame()
    for st in sorted(K["items"].set.unique()):
        p = _matrix(K["items"], st, ks)
        if len(p) < 2:
            continue
        x = p.to_numpy(int)
        if (x.sum(1) % x.shape[1] == 0).all():   # every item all right or all wrong: no information, Q undefined
            q, pv = 0.0, 1.0
        else:
            r = cochrans_q(x)
            q, pv = float(r.statistic), float(r.pvalue)
        rows.append({"set": st, "family": family(st), "n": len(p), "k": len(ks), "Q": q, "p": pv})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = NAN
        for fam, g in t.groupby("family"):
            t.loc[g.index, "p_holm"] = holm(g.p)
    return t


def common_sets(K: dict, sets: list[str] | None = None) -> list[str]:
    sets = sets or MAIN_SETS
    return [st for st in sets if len(_matrix(K["items"], st, K["models"]))]


def ranks(K: dict, sets: list[str] | None = None, B: int = 10000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean accuracy over the common main sets (each set weighs the same), rank with a bootstrap 95% interval, and
    the pairwise difference of the mean with its interval. Items are resampled within each set, the same items for
    every model, so the models stay paired."""
    ks, sets = K["models"], common_sets(K, sets)
    if not sets or not ks:
        return pd.DataFrame(), pd.DataFrame()
    rng = np.random.default_rng(seed)
    point = np.zeros(len(ks))
    boot = np.zeros((B, len(ks)))
    for st in sets:
        x = _matrix(K["items"], st, ks).to_numpy(float)
        point += x.mean(0)
        idx = rng.integers(0, len(x), (B, len(x)))
        boot += x[idx].mean(1)
    point, boot = point / len(sets), boot / len(sets)
    rk = pd.DataFrame(boot).rank(axis=1, ascending=False, method="min").to_numpy()
    prk = pd.Series(point).rank(ascending=False, method="min").to_numpy()
    t = pd.DataFrame({"model": ks, "mean_acc": point, "acc_lo": np.percentile(boot, 2.5, 0),
                      "acc_hi": np.percentile(boot, 97.5, 0), "rank": prk.astype(int),
                      "rank_lo": np.percentile(rk, 2.5, 0).astype(int), "rank_hi": np.percentile(rk, 97.5, 0).astype(int),
                      "sets": len(sets)}).set_index("model").sort_values("mean_acc", ascending=False)
    pd_rows = []
    for i, a in enumerate(ks):
        for j, b in enumerate(ks):
            if i != j:
                dd = boot[:, i] - boot[:, j]
                lo, hi = np.percentile(dd, [2.5, 97.5])
                pd_rows.append({"A": a, "B": b, "diff": point[i] - point[j], "lo": lo, "hi": hi, "clear": lo > 0 or hi < 0})
    return t, pd.DataFrame(pd_rows)


def mde(K: dict, power: float = 0.8) -> pd.DataFrame:
    """Smallest difference in accuracy a set can detect between two models (paired items, two-sided 5%, given
    power): MDE ≈ (z_0.975 + z_power) · sqrt(ψ / n), ψ = share of items the two models answer differently (mean over
    the pairs measured, at least 0.05)."""
    za, zb = norm.ppf(0.975), norm.ppf(power)
    rows = []
    for st in sorted(K["items"].set.unique()):
        p = _matrix(K["items"], st, K["models"])
        if len(K["models"]) < 2 or not len(p):
            continue
        psi = np.mean([(p[a] != p[b]).mean() for a, b in itertools.combinations(p.columns, 2)])
        rows.append({"set": st, "family": family(st), "n": len(p), "psi": psi,
                     "mde": (za + zb) * math.sqrt(max(psi, 0.05) / len(p))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- what is missing, and the choice
EXPECTED = {  # row block -> suite block id (for the reason) ; what the reader loses without it
    "decode_repeat": "bench2.decode_repeat", "prefill_sizes": "bench2.prefill_sizes", "llamabench": "bench4.llamabench",
    "mtp_prefill": "bench3.mtp_prefill", "mtp_tune": "bench3.mtp_tune", "prefix_reuse": "bench3.prefix_reuse",
    "kv_quant": "bench3.kv_quant", "batch": "bench3.batch", "offload": "bench3.offload", "sustained": "bench3.sustained",
    "ctx_boundary_cli": "extra.ctx_cli", "power": "bench5.power", "determinism": "bench4.determinism",
    "gsm8k": "bench4.gsm8k", "mmlu": "bench4.mmlu", "mmlu_ru": "bench4.mmlu_ru", "mmlu_pro": "bench4.mmlu_pro",
    "humaneval": "bench4.humaneval", "ifeval_ru": "bench4.ifeval_ru", "niah": "bench4.niah", "tools": "bench2.tools",
    "tools_multiturn": "bench4.tools_multiturn", "structured": "bench4.structured", "mgsm": "bench5.mgsm"}


def reason(why: str) -> str:
    """The suite's skip reason, in the notebook's language."""
    if why.startswith("no speculative decoding"):
        return L("нет спекулятивного декодирования", "no speculative decoding")
    if why.startswith("speculative decoding proposed no drafts"):
        return L("спекулятивное декодирование не предложило ни одного черновика", "speculative decoding proposed no drafts")
    if why.startswith("template.tools"):
        return L("модель не вызывает инструменты", "the model does not call tools")
    if why.startswith("thinking.mode"):
        return L("нет режима рассуждений", "no thinking mode")
    if why.startswith("llama.cpp load option"):
        return L("настройка llama.cpp, движок ", "a llama.cpp setting, engine ") + why.rsplit(" ", 1)[-1]
    return why


def missing(K: dict) -> pd.DataFrame:
    """Blocks without rows for some model, with the reason the suite gave (or 'no data')."""
    dm, out = K["dm"], {}
    for k in K["models"]:
        have = set(dm[dm.model.eq(k)].block)
        sk = K["skipped"].get(k, {})
        for blk, sid in EXPECTED.items():
            if blk in have:
                continue
            why = reason(sk[sid]) if sid in sk else None
            if why is None and blk in ("mtp_prefill", "mtp_tune") and MD.spec(k) == "none":
                why = L("нет спекулятивного декодирования", "no speculative decoding")
            out.setdefault(blk, {})[k] = why or L("нет данных", "no data")
    if not out:
        return pd.DataFrame()
    t = pd.DataFrame(out).T.reindex(columns=K["models"]).fillna("✓")
    return t


def choice(K: dict) -> pd.DataFrame:
    """What a reader needs to pick a model: time of a typical agent answer, mean accuracy with its rank interval,
    energy per answer, context ceiling, file size; and whether the model is on the Pareto frontier of time and
    accuracy (no other model is both faster and at least as accurate)."""
    sp, rk = K["speed_t"], K["ranks"]
    t = sp[["answer_s", "j_answer", "ctx_max_k", "file_gb", "chars_s"]].copy()
    if len(rk):
        t = t.join(rk[["mean_acc", "acc_lo", "acc_hi", "rank_lo", "rank_hi"]])
    else:
        t["mean_acc"] = NAN
    front = []
    for k, r in t.iterrows():
        dom = [(o, s) for o, s in t.iterrows() if o != k and s.answer_s <= r.answer_s and s.mean_acc >= r.mean_acc
               and (s.answer_s < r.answer_s or s.mean_acc > r.mean_acc)]
        front.append(not dom and not (math.isnan(r.answer_s) or math.isnan(r.mean_acc)))
    t["pareto"] = front
    return t


# ----------------------------------------------------------------------------- figures
def colors(ks):
    return [MD.color(k) for k in ks]


def fig_decode(K: dict):
    """Everyday decode speed: every request a dot, mean a tick, 95% interval a line; one colour per model."""
    from nb_helpers import dots_ci
    ks = K["models"]
    groups = [(MD.name(k) + (" · MTP" if K["d"][K["d"].model.eq(k)].mtp_on.any() else ""), everyday_decode(K["d"], k))
              for k in ks]
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(ks) + 1.8))
    dots_ci(ax, groups, colors(ks))
    ax.set_xlim(0, None)
    ax.set_xlabel(L("генерация, токенов в секунду", "decode, tokens per second"))
    header(fig, L("Скорость ответа в обычной загрузке", "Answer speed in the everyday load"),
           L("одна и та же задача, ответ ≈ 300 токенов; точка — запрос, штрих — среднее, линия — 95% ДИ",
             "the same task, ~300-token answer; dot = request, tick = mean, line = 95% CI"))
    return fig


def fig_size(K: dict):
    """Decode without speculative decoding against gigabytes read per token, with the bandwidth ceiling BW / size."""
    ks, sp = K["models"], K["speed_t"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = np.array([MD.size_gb(k) for k in ks if k in MD.REG()] or [1.0])
    grid = np.linspace(max(0.5, xs.min() * 0.6), xs.max() * 1.25, 200)
    ax.plot(grid, BW / grid, color=INK2, lw=1.2, ls="--", zorder=1, label=L("потолок 273 ГБ/с ÷ размер", "ceiling 273 GB/s ÷ size"))
    for k in ks:
        if k not in MD.REG():
            continue
        x, y = MD.size_gb(k), sp.loc[k, "decode_plain"]
        mk = "D" if MD.is_moe(k) else "o"
        ax.scatter([x], [y], s=70, marker=mk, color=MD.color(k), edgecolor=SURF, linewidth=1.5, zorder=3, label=MD.name(k))
        ev = sp.loc[k, "decode"]
        if MD.spec(k) != "none" and not math.isnan(ev):
            ax.scatter([x], [ev], s=70, marker=mk, facecolor=SURF, edgecolor=MD.color(k), linewidth=1.8, zorder=3)
            ax.plot([x, x], [y, ev], color=MD.color(k), lw=1, zorder=2)
        ax.annotate(MD.short(k), (x, y), xytext=(8, -3), textcoords="offset points", fontsize=9.5, color=INK)
    ax.set_xlim(0, None); ax.set_ylim(0, None)
    ax.set_xlabel(L("гигабайт весов, читаемых на один токен", "gigabytes of weights read per token"))
    ax.set_ylabel(L("генерация без MTP, ток/с", "decode without MTP, tok/s"))
    header(fig, L("Скорость генерации определяется размером модели", "Decode speed is set by model size"),
           L("llama-bench tg, без спекулятивного декодирования; полый маркер — с MTP; ромб — MoE (размер оценён по активным параметрам)",
             "llama-bench tg, no speculative decoding; hollow marker = with MTP; diamond = MoE (size estimated from active parameters)"),
           legend=ax)
    return fig


def fig_pareto(K: dict):
    """Speed against quality: time of a typical agent answer (x) and mean accuracy over the common sets (y)."""
    t, ks = K["choice"], K["models"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ok = t.dropna(subset=["answer_s", "mean_acc"])
    for k, r in ok.iterrows():
        ax.errorbar([r.answer_s], [r.mean_acc], yerr=[[r.mean_acc - r.acc_lo], [r.acc_hi - r.mean_acc]], fmt="none",
                    ecolor=MD.color(k), elinewidth=1.4, capsize=3, zorder=2)
        ax.scatter([r.answer_s], [r.mean_acc], s=40 + 12 * r.file_gb, color=MD.color(k), edgecolor=SURF, linewidth=1.5,
                   zorder=3, label=MD.name(k))
        ax.annotate(MD.short(k) + ("  ◆" if r.pareto else ""), (r.answer_s, r.mean_acc), xytext=(9, 4),
                    textcoords="offset points", fontsize=9.5, color=INK)
    fr = ok[ok.pareto].sort_values("answer_s")
    if len(fr) > 1:
        ax.step(fr.answer_s, fr.mean_acc, where="post", color=INK2, lw=1, ls=":", zorder=1)
    pct_axis(ax, "y")
    ax.set_xlim(0, None)
    ax.set_xlabel(L(f"время типичного ответа агента, с (промпт {TYPICAL_PROMPT // 1000}k + ответ {TYPICAL_ANSWER} токенов)",
                    f"time of a typical agent answer, s ({TYPICAL_PROMPT // 1000}k prompt + {TYPICAL_ANSWER}-token answer)"))
    ax.set_ylabel(L("средняя точность, общие наборы", "mean accuracy, common sets"))
    header(fig, L("Скорость против качества", "Speed against quality"),
           L("левее — быстрее, выше — точнее; размер точки — размер файла; ◆ — граница Парето; линия — 95% ДИ бутстрепа",
             "left = faster, up = more accurate; dot size = file size; ◆ = Pareto frontier; bar = bootstrap 95% CI"),
           legend=ax)
    return fig


DIVERGE = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#c2410c", "#f2f2f2", "#1d5fb4"])


def fig_heat(K: dict):
    """Pairwise difference of mean accuracy (row minus column), in percentage points; bold = bootstrap 95% interval
    excludes zero."""
    ks, pdiff = K["models"], K["pair_diff"]
    n = len(ks)
    fig, ax = plt.subplots(figsize=(1.3 * n + 3.2, 0.9 * n + 1.9))
    if not len(pdiff):
        return fig
    M = np.full((n, n), np.nan)
    for _, r in pdiff.iterrows():
        M[ks.index(r.A), ks.index(r.B)] = 100 * r["diff"]
    lim = max(1.0, np.nanmax(np.abs(M)))
    ax.imshow(M, cmap=DIVERGE, vmin=-lim, vmax=lim)
    for _, r in pdiff.iterrows():
        i, j = ks.index(r.A), ks.index(r.B)
        v = 100 * r["diff"]
        ax.text(j, i, f"{v:+.1f}".replace("-", "−"), ha="center", va="center", fontsize=10,
                color=SURF if abs(v) > 0.55 * lim else INK, fontweight="bold" if r.clear else "normal")
    ax.set_xticks(range(n), [MD.short(k) for k in ks]); ax.set_yticks(range(n), [MD.short(k) for k in ks])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(L("с кем сравнивается (столбец)", "compared with (column)"))
    header(fig, L("Попарные разницы средней точности, п.п.", "Pairwise differences of mean accuracy, pp"),
           L("строка минус столбец; жирным — 95% ДИ бутстрепа не включает 0", "row minus column; bold = bootstrap 95% CI excludes 0"))
    return fig


def fig_sets(K: dict, sets: list[str] | None = None):
    """Small multiples: one panel per set, accuracy of every model with its Wilson 95% interval."""
    qt, ks = K["quality_t"], K["models"]
    sets = [st for st in (sets or MAIN_SETS + THINK_SETS) if st in set(qt.set)]
    nc = 3
    nr = math.ceil(len(sets) / nc) or 1
    fig, axes = plt.subplots(nr, nc, figsize=(10.5, 0.42 * len(ks) * nr + 1.0 * nr + 1.2), sharex=True, squeeze=False)
    for ax, st in zip(axes.flat, sets):
        g = qt[qt.set.eq(st)].set_index("model").reindex(ks)
        y = np.arange(len(ks))[::-1]
        for yi, k in zip(y, ks):
            r = g.loc[k]
            if math.isnan(r["rate"]):
                continue
            ax.plot([r.wilson_lo, r.wilson_hi], [yi, yi], color=MD.color(k), lw=2, solid_capstyle="butt", zorder=2)
            ax.scatter([r["rate"]], [yi], s=46, color=MD.color(k), edgecolor=SURF, linewidth=1.5, zorder=3)
        ax.set_yticks(y, [MD.short(k) for k in ks]); ax.set_ylim(-0.7, len(ks) - 0.3)
        ax.set_xlim(-0.02, 1.04); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); pct_axis(ax)
        ax.grid(axis="y", visible=False)
        panel(ax, f"{block_name(st)} · n={int(g.n.max()) if g.n.notna().any() else 0}")
    for ax in list(axes.flat)[len(sets):]:
        ax.set_visible(False)
    for c in range(nc):   # the lowest visible panel of each column carries the axis labels
        vis = [axes[r, c] for r in range(nr) if axes[r, c].get_visible()]
        if vis:
            vis[-1].xaxis.set_tick_params(labelbottom=True)
    header(fig, L("Точность по наборам", "Accuracy by set"),
           L("точка — доля верных, линия — 95% ДИ Уилсона; одни и те же вопросы для всех моделей",
             "dot = accuracy, line = Wilson 95% CI; the same items for every model"))
    return fig
