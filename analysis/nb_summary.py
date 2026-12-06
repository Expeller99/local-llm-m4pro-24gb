"""Numbers and plain-language conclusions for analysis.ipynb, computed from the data on every run.

Every figure quoted in the notebook's "Главное", "Что это значит" and "Выводы" cells comes from a function here, so
the text cannot drift away from the tables when the data change (for example after the answer-length re-run).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from scipy import stats

import models as MD
from nb_helpers import M9_DIR, RES, ci_mean, holm, wilson

M27, M9 = MD.paper_keys()                         # the paper's two models: larger, smaller
NAME = {k: MD.short(k) for k in MD.keys()}         # short labels: "27B", "9B", ...
SIZE_GB = {k: MD.size_gb(k) for k in MD.keys()}    # GB read per generated token (file size for a dense model)
BW = 273.0  # M4 Pro memory bandwidth, GB/s
OPENCLAW_PROMPT = 14000  # tokens in an OpenClaw agent's first turn (measured in preliminary/)
NAN = float("nan")


# ----------------------------------------------------------------------------- formatting
def f1(x, unit: str = "") -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1f}{unit}"


def f0(x, unit: str = "") -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.0f}{unit}"


def pct(x) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.0f}%"


def chg(x) -> str:
    """Relative change with an explicit sign: +42%, −29%, ±0%."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    v = round(100 * x)
    return "±0%" if v == 0 else f"+{v}%" if v > 0 else f"−{-v}%"


LABEL = {"gsm8k · thinking off": "GSM8K, математика без рассуждений", "gsm8k · thinking on": "GSM8K с рассуждениями",
         "mmlu": "MMLU, знания (англ.)", "mmlu_ru": "MMLU на русском", "mmlu_pro · thinking off": "MMLU-Pro без рассуждений",
         "mmlu_pro · thinking on": "MMLU-Pro с рассуждениями", "humaneval": "HumanEval, код", "ifeval_ru": "инструкции на русском",
         "mgsm · en": "MGSM англ.", "mgsm · ru": "MGSM рус.", "tools_multiturn": "инструменты, второй ход", "niah": "иголка в стоге",
         "structured": "JSON по расшифровке", "quality": "реальные задачи (автопроверка)", "thinking": "задачи на рассуждение",
         "tools": "инструменты, один вызов"}

LABEL_EN = {"gsm8k · thinking off": "GSM8K, math, thinking off", "gsm8k · thinking on": "GSM8K with thinking",
            "mmlu": "MMLU, knowledge (English)", "mmlu_ru": "MMLU in Russian", "mmlu_pro · thinking off": "MMLU-Pro, thinking off",
            "mmlu_pro · thinking on": "MMLU-Pro with thinking", "humaneval": "HumanEval, code", "ifeval_ru": "Russian instructions",
            "mgsm · en": "MGSM English", "mgsm · ru": "MGSM Russian", "tools_multiturn": "tools, second turn", "niah": "needle in a haystack",
            "structured": "JSON from a transcript", "quality": "real tasks (auto-checked)", "thinking": "reasoning tasks",
            "tools": "tools, single call"}


def pv(p) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "—"
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def secs(s) -> str:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return "—"
    return f"{s:.0f} с" if s < 90 else f"{s / 60:.1f} мин"


def tidy(text: str) -> str:
    return text.replace("p = < ", "p < ").replace("(p = —)", "").replace("±0% у", "без изменений у")


def md(text: str):
    from IPython.display import Markdown, display
    display(Markdown(tidy(text)))


# ----------------------------------------------------------------------------- data
def models_in(d: pd.DataFrame) -> list[str]:
    """Models present in the rows, in registry order (largest first); unknown keys at the end."""
    have = set(d.model.dropna()) | set(d.attrs.get("models", []))
    return [k for k in MD.keys() if k in have] + sorted(have - set(MD.keys()))


def cfg_of(model: pd.Series, spec_on: pd.Series) -> np.ndarray:
    """Configuration label of each row: '27B · MTP' / '27B · без MTP' for a model that has speculative decoding,
    just the short name ('9B') for a model without it."""
    short = model.map(lambda k: NAME.get(k, k))
    has = model.map(lambda k: MD.spec(k) != "none" if k in MD.REG() else False)
    tag = np.where(spec_on, " · MTP", " · без MTP")
    return np.where(has, short + tag, short)


def clean(dm: pd.DataFrame) -> pd.DataFrame:
    """Rows used for every model comparison: valid load, no background interference, mains power at High Power."""
    d = dm[dm.load_valid.astype(bool) & ~dm.interfered & dm.power_condition.eq("ac_highpower")].copy()
    d["mtp_on"] = d.draft_total.fillna(0) > 0
    d["cfg"] = cfg_of(d.model, d.mtp_on)
    return d


def _m(s) -> float:
    s = pd.Series(s).dropna()
    return float(s.mean()) if len(s) else NAN


def mcnemar(a: pd.Series, b: pd.Series) -> tuple[int, int, float]:
    """Paired 0/1 results on the same items: (only a right, only b right, exact binomial p)."""
    x, y = a.astype(bool), b.astype(bool)
    only_a, only_b = int((x & ~y).sum()), int((~x & y).sum())
    p = stats.binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


# ----------------------------------------------------------------------------- speed
def speed(d: pd.DataFrame) -> dict:
    out = {}
    lb = d[d.block.eq("llamabench")]
    for m in models_in(d):
        r = {}
        dr = d[d.block.eq("decode_repeat") & d.model.eq(m) & (d.completion_tokens >= 100)]
        if dr.mtp_on.any():
            dr = dr[dr.mtp_on]
        r["decode_everyday"] = _m(dr.decode_tps)  # the everyday load: with speculative decoding if the model has it
        tg = lb[lb.model.eq(m) & lb.test.astype(str).str.startswith("tg") & ~lb.mtp_on]
        r["decode_plain"] = _m(tg.decode_tps)  # llama-bench generation without MTP: the hardware comparison
        r["decode_plain_ci"] = ci_mean(tg.decode_tps)
        r["bw_share"] = r["decode_plain"] * SIZE_GB[m] / BW
        for t in ("pp512", "pp2048"):
            pp = lb[lb.model.eq(m) & lb.test.eq(t) & ~lb.mtp_on]
            r[t] = _m(pp.prefill_tps)
        ps = d[d.block.eq("prefill_sizes") & d.model.eq(m) & d.ttft_s.notna() & (d.completion_tokens <= 8)]
        r["prefill_by_size"] = ps.groupby("target_tokens").prefill_tps.mean().to_dict()
        if ps.prompt_tokens.nunique() >= 3:
            lr = stats.linregress(ps.prompt_tokens, ps.ttft_s)
            r["ttft_fit"] = (lr.intercept, lr.slope, lr.rvalue ** 2)
            r["ttft_openclaw"] = lr.intercept + OPENCLAW_PROMPT * lr.slope
        else:
            r["ttft_fit"], r["ttft_openclaw"] = None, NAN
        out[m] = r
    return out


def ctx_ceiling(d: pd.DataFrame) -> dict:
    out = {}
    cb = d[d.block.eq("ctx_boundary_cli")].copy()
    cb["ctx_k"] = cb.variant.astype(str).str.extract(r"ctx(\d+)k")[0].astype(float)
    for m in models_in(d):
        s = cb[cb.model.eq(m)]
        ok = s[s.kind.eq("long_prefill")]
        bad = s[s.kind.eq("error")]
        top = ok.ctx_k.max() if len(ok) else NAN
        r = {"max_ok_k": top, "first_fail_k": bad[bad.ctx_k > (top if not math.isnan(top) else 0)].ctx_k.min() if len(bad) else NAN,
             "tested_k": sorted(s.ctx_k.dropna().unique().tolist())}
        if len(ok):
            row = ok.sort_values("ctx_k").iloc[-1]
            r.update(long_tokens=row.prompt_tokens, long_wall=row.wall_s, long_tps=row.prefill_tps)
        out[m] = r
    return out


# ----------------------------------------------------------------------------- quality
QSETS = ["gsm8k", "mmlu", "mmlu_ru", "mmlu_pro", "humaneval", "ifeval_ru", "niah", "structured", "tools_multiturn",
         "tools", "quality", "thinking", "mgsm"]
KEYS = ["q", "lang", "case", "round", "i", "turn", "kind", "depth", "target_tokens", "mode", "task", "test", "thinking",
        "expected"]


def _setname(r) -> str:
    b = r["block"]
    if b in ("gsm8k", "mmlu_pro"):
        return f"{b} · thinking {r['thinking'] if isinstance(r['thinking'], str) else 'off'}"
    if b == "mgsm":
        return f"mgsm · {r['lang']}"
    return b


def _mgsm_spec_off(q: pd.DataFrame) -> pd.Series:
    """MGSM rows run without speculative decoding by a model whose MGSM rows also include runs with it."""
    on = set(q[q.block.eq("mgsm") & q.mtp.eq("on")].model)
    return q.block.eq("mgsm") & q.model.isin(on) & q.mtp.ne("on")


def quality_items(dm: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, set, item) with the result at the original token caps.

    Accuracy does not depend on background CPU load, so interference windows (which matter for speed) are not
    applied here; invalid loads still are."""
    q = dm[dm.load_valid.astype(bool) & dm.block.isin(QSETS) & dm.auto_ok.notna()].copy()
    q = q[~_mgsm_spec_off(q)]  # MGSM of a model with speculative decoding was run with it on (everyday load)
    q["set"] = q.apply(_setname, axis=1)
    q["key"] = q[[k for k in KEYS if k in q]].astype(str).agg("|".join, axis=1)
    q["cut"] = q.finish.eq("length")
    return q.drop_duplicates(["model", "set", "key"])


def paired(q: pd.DataFrame, col: str = "auto_ok", a_: str = M27, b_: str = M9) -> pd.DataFrame:
    """Two models on the same items of each set: accuracy, discordant pairs, exact McNemar p (Holm over sets).
    Columns are named by the short labels ('27B', '9B' for the paper's pair)."""
    rows = []
    A, B = NAME.get(a_, a_), NAME.get(b_, b_)
    for st, g in q.groupby("set"):
        p = g[g.model.isin([a_, b_])].pivot_table(index="key", columns="model", values=col, aggfunc="first").dropna()
        if not {a_, b_} <= set(p):
            continue
        a, b, pval = mcnemar(p[a_], p[b_])
        cut = g[g.key.isin(p.index)].groupby("model").cut.mean()
        rows.append({"набор": st, "пар": len(p), A: p[a_].mean(), B: p[b_].mean(), f"только {A}": a,
                     f"только {B}": b, "p": pval, f"обрезано {A}": cut.get(a_, NAN), f"обрезано {B}": cut.get(b_, NAN)})
    t = pd.DataFrame(rows).set_index("набор") if rows else pd.DataFrame()
    if len(t):
        t["p_holm"] = holm(t.p)
    return t


# Sets where the cap cuts real answers and bench6.py re-runs them. MMLU / MMLU-Pro without thinking ask for one letter
# (cap 5-8 tokens by design), NIAH for one code: a cut there means the model ignored the format, so they stay as they are.
RERUN_SETS = ["gsm8k · thinking on", "gsm8k · thinking off", "mmlu_pro · thinking on", "humaneval", "mgsm · en", "mgsm · ru",
              "structured"]


RERUN_TRIES = 3  # bench6.py MAX_TRIES (4 for items tried before 19:05 on 3 Dec)


def closed_sets(items: pd.DataFrame) -> list[str]:
    """Sets whose every cut item (both models) is settled: a long re-run draw was accepted, or RERUN_TRIES draws came
    out short. Unsettled-but-closed items stay unresolved; their effect is bounded by bound_items()."""
    out = []
    for st in RERUN_SETS:
        g = items[(items.set == st) & items.cut]
        if len(g) and bool((g.resolved | (g.tries >= RERUN_TRIES)).all()):
            out.append(st)
    return out


def bound_items(items: pd.DataFrame, favour: str | None) -> pd.DataFrame:
    """Per-item correctness with the large cap; an unresolved cut item counts as correct for `favour` and as an error
    for the other model (favour=None: an error for both, the conservative number shown in tables)."""
    t = items.copy()
    unres = t.cut & ~t.resolved.astype(bool)
    t["ok_b"] = t.ok_big.astype(float)
    t.loc[unres, "ok_b"] = (t.loc[unres, "model"] == favour).astype(float) if favour else 0.0
    return t


def who_wins(r: pd.Series) -> str:
    """'27B' / '9B' if paired McNemar p < 0.05, else 'равно'."""
    if r["p"] < 0.05:
        return "27B" if r["27B"] > r["9B"] else "9B"
    return "равно"


def cap_rerun(q: pd.DataFrame, mode: str = "paper") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accuracy with the large answer cap: old answers that ended on their own + accepted re-run draws (bench6.py).

    Returns (summary per model and set, per-item results with columns model/set/key/ok_big/resolved)."""
    rows = []
    for m in models_in(q):
        for r in MD.read_rows(m, "bench6_cap.jsonl", mode) if m in MD.REG() else []:
            r.pop("_path")
            r["model"] = m
            rows.append(r)
    items = q.copy()
    items["ok_big"], items["resolved"], items["still_cut"], items["tries"] = items.auto_ok, ~items.cut, False, 0
    items["wall_big"], items["tokens_big"] = items.wall_s, items.completion_tokens
    if rows:
        b6 = pd.DataFrame(rows)
        b6["set"] = b6.apply(_setname, axis=1)

        acc = b6[b6.accepted.astype(bool)].drop_duplicates(["model", "set", "old_ts"], keep="first")
        tries = b6.groupby(["model", "set", "old_ts"]).size()
        for idx, r in items[items.cut].iterrows():
            hit = acc[(acc.model == r.model) & (acc.set == r.set) & (acc.old_ts == r.ts.strftime("%Y-%m-%dT%H:%M:%S"))]
            items.loc[idx, "tries"] = int(tries.get((r.model, r.set, r.ts.strftime("%Y-%m-%dT%H:%M:%S")), 0))
            if len(hit):
                h = hit.iloc[0]
                items.loc[idx, "ok_big"] = float(bool(h.auto_ok))
                items.loc[idx, "resolved"] = True
                items.loc[idx, "still_cut"] = h.finish == "length"
                items.loc[idx, "wall_big"], items.loc[idx, "tokens_big"] = h.wall_s, h.completion_tokens
    out = []
    for (m, st), g in items[items.set.isin(RERUN_SETS)].groupby(["model", "set"]):
        n, cut = len(g), int(g.cut.sum())
        res = g[g.resolved]
        unres = n - len(res)
        k_res = res.ok_big.sum()
        out.append({"модель": NAME.get(m, m), "набор": st, "n": n, "обрезано при старом лимите": cut,
                    "старый лимит: точность": g.auto_ok.mean(),
                    "только законченные": g[~g.cut].auto_ok.mean() if (~g.cut).any() else NAN,
                    "перепрогнано": int((g.cut & g.resolved).sum()), "не решено": unres,
                    "большой лимит: точность": k_res / len(res) if len(res) else NAN,
                    "нижняя граница": k_res / n, "верхняя граница": (k_res + unres) / n,
                    "обрезано и при большом": int(g.still_cut.sum()),
                    "токенов в перепрогнанных (медиана)": g[g.cut & g.resolved].tokens_big.median(),
                    "время ответа, медиана, с (большой лимит)": g[g.resolved].wall_big.median()})
    return pd.DataFrame(out).set_index(["модель", "набор"]), items


# ----------------------------------------------------------------------------- energy, memory, heat
def energy(d: pd.DataFrame) -> pd.DataFrame:
    pw = d[d.block.eq("power")].copy()
    if not len(pw):
        return pd.DataFrame()
    pw["cfg"] = cfg_of(pw.model, pw.mtp.eq("on"))
    per = np.where(pw.kind.eq("prefill"), pw.prompt_tokens, np.where(pw.kind.eq("decode"), pw.completion_tokens, np.nan))
    pw["chip_j"] = pw.chip_w * pw.wall_s / per
    pw["sys_j"] = pw.sys_w * pw.wall_s / per
    return pw.groupby(["cfg", "kind"]).agg(n=("ts", "size"), chip_w=("chip_w", "mean"), gpu_w=("gpu_w", "mean"),
                                           sys_w=("sys_w", "mean"), chip_j=("chip_j", "mean"), sys_j=("sys_j", "mean"),
                                           tps=("decode_tps", "mean"), prefill_tps=("prefill_tps", "mean"),
                                           gpu_temp_max=("gpu_temp_max_c", "max"), fan=("fan_rpm", "mean"))


def memory(d: pd.DataFrame) -> dict:
    out = {}
    for m in models_in(d):
        s = d[d.model.eq(m) & d.source.isin(["bench2", "bench4"]) & d.kind.ne("error")]
        out[m] = {"free_min": s.mem_free_pct.min(), "free_median": s.mem_free_pct.median(),
                  "swap_max_gb": s.swap_used_mb.max() / 1024, "footprint_gb": s.server_footprint_gb.median(),
                  "pagein_median": s.pagein_mb_per_s.median()}
    return out


def heat(d: pd.DataFrame, dm: pd.DataFrame) -> dict:
    out = {}
    for m in models_in(d):
        su = d[d.block.eq("sustained") & d.model.eq(m)].sort_values("ts")
        r = {"n": len(su)}
        if len(su) > 3:
            lr = stats.linregress(np.arange(len(su)), su.decode_tps)
            kt = stats.kendalltau(np.arange(len(su)), su.decode_tps)
            r.update(slope=lr.slope, p=kt.pvalue, first=su.decode_tps.iloc[:3].mean(), last=su.decode_tps.iloc[-3:].mean())
        r["thermal_warnings"] = int(dm[dm.model.eq(m)].thermal_warning.eq(True).sum())
        r["gpu_temp_max"] = d[d.model.eq(m)].gpu_temp_max_c.max() if "gpu_temp_max_c" in d else NAN
        out[m] = r
    return out


def power_modes(dm: pd.DataFrame) -> dict:
    """27B, same short task, MTP on: battery + Low Power Mode versus mains at High Power."""
    s = dm[dm.model.eq(M27) & dm.block.isin(["first_decode", "decode_repeat"]) & ~dm.interfered
           & (dm.variant.isna() | dm.variant.eq("mtp_on"))]
    return {c: (_m(g.decode_tps), len(g)) for c, g in s.groupby("power_condition")}


# ----------------------------------------------------------------------------- engine options
def variant_effect(d: pd.DataFrame, block: str, a: str, b: str, col: str, kind: str) -> dict:
    """Mean of variant b relative to variant a, per model, with Welch p."""
    out = {}
    for m in models_in(d):
        s = d[d.block.eq(block) & d.model.eq(m) & d.kind.eq(kind)]
        x, y = s[s.variant.eq(a)][col].dropna(), s[s.variant.eq(b)][col].dropna()
        if len(x) >= 2 and len(y) >= 2:
            out[m] = {"a": x.mean(), "b": y.mean(), "change": y.mean() / x.mean() - 1,
                      "p": stats.ttest_ind(x, y, equal_var=False).pvalue}
    return out


def offload_vs_full(d: pd.DataFrame) -> dict:
    """Offload variants against the all-on-GPU load of the same loading path (memory A: mmap, ctx 32k)."""
    out = {}
    for m in models_in(d):
        base = d[d.block.eq("memory") & d.model.eq(m) & d.variant.eq("A_mmap_ctx32k") & d.kind.eq("decode")].decode_tps
        r = {"full_gpu": _m(base)}
        for v in ("gpu_ratio_0.85", "kv_on_cpu"):
            x = d[d.block.eq("offload") & d.model.eq(m) & d.variant.eq(v) & d.kind.eq("decode")].decode_tps
            r[v] = _m(x)
            r[v + "_change"] = _m(x) / r["full_gpu"] - 1 if len(base) else NAN
            r[v + "_p"] = stats.ttest_ind(x.dropna(), base.dropna(), equal_var=False).pvalue if len(x) > 1 and len(base) > 1 else NAN
        out[m] = r
    return out


def mtp_effect(d: pd.DataFrame, m: str = M27) -> dict:
    """Speculative decoding on / off for one model: decode and prefill (ABBA block), and the draft-length sweep."""
    mp = d[d.block.eq("mtp_prefill") & d.model.eq(m)]
    r = {}
    for kind, col in (("decode", "decode_tps"), ("prefill", "prefill_tps")):
        s = mp[mp.kind.eq(kind)] if kind == "decode" else mp[mp.kind.ne("decode")]
        on, off = s[s.mtp.eq("on")][col].dropna(), s[s.mtp.eq("off")][col].dropna()
        if len(on) > 1 and len(off) > 1:
            r[kind] = {"on": on.mean(), "off": off.mean(), "change": on.mean() / off.mean() - 1,
                       "p": stats.ttest_ind(on, off, equal_var=False).pvalue}
    mt = d[d.block.eq("mtp_tune") & d.model.eq(m)]
    if len(mt):
        g = mt.groupby("config").agg(tps=("decode_tps", "mean"), acc=("mtp_accept", "mean"))
        r["tune"] = g
        r["best"] = g.tps.idxmax()
    return r


def prefix(d: pd.DataFrame) -> dict:
    out = {}
    for m in models_in(d):
        pr = d[d.block.eq("prefix_reuse") & d.model.eq(m)]
        if len(pr):
            t = pr.groupby(["target_tokens", "attempt"]).ttft_s.mean().unstack()
            big = t.index.max()
            out[m] = {"tokens": big, **t.loc[big].to_dict()}
    return out


def tools(d: pd.DataFrame) -> dict:
    out = {}
    for m in models_in(d):
        t = d[d.block.eq("tools") & d.model.eq(m)].ok.dropna().astype(bool)
        mt = d[d.block.eq("tools_multiturn") & d.model.eq(m)].auto_ok.dropna().astype(bool)
        st = d[d.block.eq("structured") & d.model.eq(m)]
        out[m] = {"tools": (int(t.sum()), len(t)), "multiturn": (int(mt.sum()), len(mt)),
                  "schema": (int(st[st["mode"].eq("json_schema")].auto_ok.sum()), int(st["mode"].eq("json_schema").sum())),
                  "free": (int(st[st["mode"].eq("free_text")].auto_ok.sum()), int(st["mode"].eq("free_text").sum()))}
    return out


def determinism(d: pd.DataFrame) -> dict:
    out = {}
    for m in models_in(d):
        de = d[d.block.eq("determinism") & d.model.eq(m)]
        if len(de):
            g = de.groupby(de.mtp.fillna("—")).output_md5.agg(["count", "nunique"])
            on, off = set(de[de.mtp.eq("on")].output_md5), set(de[de.mtp.eq("off")].output_md5)
            out[m] = {"by_mtp": g.to_dict("index"), "same_across": bool(on & off) if on and off else None}
    return out


def parallel(d: pd.DataFrame) -> dict:
    out = {}
    for m in models_in(d):
        p = d[d.block.eq("parallel") & d.model.eq(m)]
        if len(p):
            out[m] = {"single": _m(p[p["mode"].eq("single")].decode_tps),
                      "pair_each": _m(p[p["mode"].eq("pair")].decode_tps),
                      "pair_total": _m(p[p["mode"].eq("pair")].drop_duplicates("i").pair_throughput_tps)}
    return out


def waits(d: pd.DataFrame) -> pd.DataFrame:
    w = d[d.block.isin(["quality", "gsm8k", "mmlu_pro", "humaneval", "ifeval_ru", "tools", "mgsm", "thinking"]) & d.wall_s.notna()].copy()
    w = w[~_mgsm_spec_off(w)]
    w["задача"] = np.where(w.block.eq("thinking"), "задачи на рассуждение · thinking " + w["mode"].astype(str),
                           np.where(w.thinking.eq("on"), w.block + " · thinking", w.block))
    return w.pivot_table(index="задача", columns="model", values="wall_s", aggfunc="median").rename(columns=NAME)


# ----------------------------------------------------------------------------- everything at once
def collect(dm: pd.DataFrame) -> dict:
    mode = dm.attrs.get("mode", "paper")
    d = clean(dm)
    q = quality_items(dm)
    cap, cap_items = cap_rerun(q, mode)
    closed = closed_sets(cap_items) if cap["перепрогнано"].sum() > 0 else []
    pb = {k: paired(bound_items(cap_items, f), "ok_b") if closed else pd.DataFrame()
          for k, f in (("pairs_big", None), ("pairs_fav27", M27), ("pairs_fav9", M9))}
    return {"d": d, "speed": speed(d), "ctx": ctx_ceiling(d), "q": q, "pairs": paired(q), "cap": cap, "items": cap_items,
            "closed": closed, **pb,
            "energy": energy(d), "memory": memory(d), "heat": heat(d, dm), "power_modes": power_modes(dm),
            "mtp": mtp_effect(d), "mtp_all": {m: mtp_effect(d, m) for m in models_in(d) if MD.spec(m) != "none"},
            "prefix": prefix(d), "tools": tools(dm[dm.load_valid.astype(bool)]),
            "offload_vs_full": offload_vs_full(d), "determinism": determinism(d),
            "parallel": parallel(d), "waits": waits(d),
            "kv": {k: variant_effect(d, "kv_quant", "kv_f16_ctx16k", "kv_q8_ctx16k", c, k) for k, c in (("decode", "decode_tps"), ("prefill", "prefill_tps"))},
            "batch": {k: variant_effect(d, "batch", "batch256", "batch1024", c, k) for k, c in (("decode", "decode_tps"), ("prefill", "prefill_tps"))},
            "offload": {k: variant_effect(d, "offload", "gpu_ratio_0.85", "kv_on_cpu", c, k) for k, c in (("decode", "decode_tps"), ("prefill", "prefill_tps"))},
            "mmap": {k: variant_effect(d, "memory", "A_mmap_ctx32k", "B_ram_ctx32k", c, k) for k, c in (("decode", "decode_tps"), ("prefill", "prefill_tps"))},
            "fa_off": {k: variant_effect(d, "engine_fa_off", "FA_on_batch512", "FA_off_batch512", c, k) for k, c in (("decode", "decode_tps"), ("prefill", "prefill_tps"))},
            "load_path": {k: variant_effect(d, "load_path", "cli_ctx32k", "sdk_ctx32k", c, k) for k, c in (("decode", "decode_tps"), ("prefill", "prefill_tps"))}}


def quality_view(K: dict) -> pd.DataFrame:
    """The comparison table to quote. For sets closed by the re-run (closed_sets): large-cap accuracy with unresolved
    items counted as errors, and column 'вывод' = the winner if it is the same when every unresolved item favours 27B
    and when every one favours 9B, else 'не ясно'. Other sets: the original cap, 'вывод' from McNemar as usual."""
    p = K["pairs"].copy()
    p["лимит"], p["вывод"] = "исходный", p.apply(who_wins, axis=1) if len(p) else None
    cols = ["27B", "9B", "только 27B", "только 9B", "p"]
    for st in K.get("closed", []):
        if st in p.index and st in K["pairs_big"].index:
            p.loc[st, cols] = K["pairs_big"].loc[st, cols]
            p.loc[st, "лимит"] = "большой"
            a, b = who_wins(K["pairs_fav27"].loc[st]), who_wins(K["pairs_fav9"].loc[st])
            p.loc[st, "вывод"] = a if a == b else "не ясно"
    if len(p):
        p["p_holm"] = holm(p.p)
    return p


# ----------------------------------------------------------------------------- plain-language text
def cap_done(K: dict) -> bool:
    return bool(len(K["cap"])) and K["cap"]["перепрогнано"].sum() > 0
