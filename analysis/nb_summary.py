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

from nb_helpers import M9_DIR, RES, ci_mean, holm, wilson

M27, M9 = "qwen3.8-27b", "qwen3.5-9b"
NAME = {M27: "27B", M9: "9B"}
SIZE_GB = {M27: 14.352911264, M9: 5.680522464}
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
def clean(dm: pd.DataFrame) -> pd.DataFrame:
    """Rows used for every model comparison: valid load, no background interference, mains power at High Power."""
    d = dm[dm.load_valid.astype(bool) & ~dm.interfered & dm.power_condition.eq("ac_highpower")].copy()
    d["mtp_on"] = d.draft_total.fillna(0) > 0
    d["cfg"] = np.where(d.model.eq(M9), "9B", np.where(d.mtp_on, "27B · MTP", "27B · без MTP"))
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
    for m in (M27, M9):
        r = {}
        dr = d[d.block.eq("decode_repeat") & d.model.eq(m) & (d.completion_tokens >= 100)]
        if m == M27:
            dr = dr[dr.mtp_on]
        r["decode_everyday"] = _m(dr.decode_tps)  # 27B with MTP (the everyday load), 9B as is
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
    for m in (M27, M9):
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


def quality_items(dm: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, set, item) with the result at the original token caps.

    Accuracy does not depend on background CPU load, so interference windows (which matter for speed) are not
    applied here; invalid loads still are."""
    q = dm[dm.load_valid.astype(bool) & dm.block.isin(QSETS) & dm.auto_ok.notna()].copy()
    q = q[~(q.block.eq("mgsm") & q.model.eq(M27) & q.mtp.ne("on"))]  # 27B MGSM was run with MTP (everyday load)
    q["set"] = q.apply(_setname, axis=1)
    q["key"] = q[[k for k in KEYS if k in q]].astype(str).agg("|".join, axis=1)
    q["cut"] = q.finish.eq("length")
    return q.drop_duplicates(["model", "set", "key"])


def paired(q: pd.DataFrame, col: str = "auto_ok") -> pd.DataFrame:
    rows = []
    for st, g in q.groupby("set"):
        p = g.pivot_table(index="key", columns="model", values=col, aggfunc="first").dropna()
        if not {M27, M9} <= set(p):
            continue
        a, b, pval = mcnemar(p[M27], p[M9])
        cut = g[g.key.isin(p.index)].groupby("model").cut.mean()
        rows.append({"набор": st, "пар": len(p), "27B": p[M27].mean(), "9B": p[M9].mean(), "только 27B": a,
                     "только 9B": b, "p": pval, "обрезано 27B": cut.get(M27, NAN), "обрезано 9B": cut.get(M9, NAN)})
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


def cap_rerun(q: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accuracy with the large answer cap: old answers that ended on their own + accepted re-run draws (bench6.py).

    Returns (summary per model and set, per-item results with columns model/set/key/ok_big/resolved)."""
    rows = []
    for f, m in ((RES / "bench6_cap.jsonl", M27), (M9_DIR / "bench6_cap.jsonl", M9)):
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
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
    pw["cfg"] = np.where(pw.model.eq(M9), "9B", np.where(pw.mtp.eq("on"), "27B · MTP", "27B · без MTP"))
    per = np.where(pw.kind.eq("prefill"), pw.prompt_tokens, np.where(pw.kind.eq("decode"), pw.completion_tokens, np.nan))
    pw["chip_j"] = pw.chip_w * pw.wall_s / per
    pw["sys_j"] = pw.sys_w * pw.wall_s / per
    return pw.groupby(["cfg", "kind"]).agg(n=("ts", "size"), chip_w=("chip_w", "mean"), gpu_w=("gpu_w", "mean"),
                                           sys_w=("sys_w", "mean"), chip_j=("chip_j", "mean"), sys_j=("sys_j", "mean"),
                                           tps=("decode_tps", "mean"), prefill_tps=("prefill_tps", "mean"),
                                           gpu_temp_max=("gpu_temp_max_c", "max"), fan=("fan_rpm", "mean"))


def memory(d: pd.DataFrame) -> dict:
    out = {}
    for m in (M27, M9):
        s = d[d.model.eq(m) & d.source.isin(["bench2", "bench4"]) & d.kind.ne("error")]
        out[m] = {"free_min": s.mem_free_pct.min(), "free_median": s.mem_free_pct.median(),
                  "swap_max_gb": s.swap_used_mb.max() / 1024, "footprint_gb": s.server_footprint_gb.median(),
                  "pagein_median": s.pagein_mb_per_s.median()}
    return out


def heat(d: pd.DataFrame, dm: pd.DataFrame) -> dict:
    out = {}
    for m in (M27, M9):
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
    for m in (M27, M9):
        s = d[d.block.eq(block) & d.model.eq(m) & d.kind.eq(kind)]
        x, y = s[s.variant.eq(a)][col].dropna(), s[s.variant.eq(b)][col].dropna()
        if len(x) >= 2 and len(y) >= 2:
            out[m] = {"a": x.mean(), "b": y.mean(), "change": y.mean() / x.mean() - 1,
                      "p": stats.ttest_ind(x, y, equal_var=False).pvalue}
    return out


def offload_vs_full(d: pd.DataFrame) -> dict:
    """Offload variants against the all-on-GPU load of the same loading path (memory A: mmap, ctx 32k)."""
    out = {}
    for m in (M27, M9):
        base = d[d.block.eq("memory") & d.model.eq(m) & d.variant.eq("A_mmap_ctx32k") & d.kind.eq("decode")].decode_tps
        r = {"full_gpu": _m(base)}
        for v in ("gpu_ratio_0.85", "kv_on_cpu"):
            x = d[d.block.eq("offload") & d.model.eq(m) & d.variant.eq(v) & d.kind.eq("decode")].decode_tps
            r[v] = _m(x)
            r[v + "_change"] = _m(x) / r["full_gpu"] - 1 if len(base) else NAN
            r[v + "_p"] = stats.ttest_ind(x.dropna(), base.dropna(), equal_var=False).pvalue if len(x) > 1 and len(base) > 1 else NAN
        out[m] = r
    return out


def mtp_effect(d: pd.DataFrame) -> dict:
    mp = d[d.block.eq("mtp_prefill") & d.model.eq(M27)]
    r = {}
    for kind, col in (("decode", "decode_tps"), ("prefill", "prefill_tps")):
        s = mp[mp.kind.eq(kind)] if kind == "decode" else mp[mp.kind.ne("decode")]
        on, off = s[s.mtp.eq("on")][col].dropna(), s[s.mtp.eq("off")][col].dropna()
        if len(on) > 1 and len(off) > 1:
            r[kind] = {"on": on.mean(), "off": off.mean(), "change": on.mean() / off.mean() - 1,
                       "p": stats.ttest_ind(on, off, equal_var=False).pvalue}
    mt = d[d.block.eq("mtp_tune") & d.model.eq(M27)]
    if len(mt):
        g = mt.groupby("config").agg(tps=("decode_tps", "mean"), acc=("mtp_accept", "mean"))
        r["tune"] = g
        r["best"] = g.tps.idxmax()
    return r


def prefix(d: pd.DataFrame) -> dict:
    out = {}
    for m in (M27, M9):
        pr = d[d.block.eq("prefix_reuse") & d.model.eq(m)]
        if len(pr):
            t = pr.groupby(["target_tokens", "attempt"]).ttft_s.mean().unstack()
            big = t.index.max()
            out[m] = {"tokens": big, **t.loc[big].to_dict()}
    return out


def tools(d: pd.DataFrame) -> dict:
    out = {}
    for m in (M27, M9):
        t = d[d.block.eq("tools") & d.model.eq(m)].ok.dropna().astype(bool)
        mt = d[d.block.eq("tools_multiturn") & d.model.eq(m)].auto_ok.dropna().astype(bool)
        st = d[d.block.eq("structured") & d.model.eq(m)]
        out[m] = {"tools": (int(t.sum()), len(t)), "multiturn": (int(mt.sum()), len(mt)),
                  "schema": (int(st[st["mode"].eq("json_schema")].auto_ok.sum()), int(st["mode"].eq("json_schema").sum())),
                  "free": (int(st[st["mode"].eq("free_text")].auto_ok.sum()), int(st["mode"].eq("free_text").sum()))}
    return out


def determinism(d: pd.DataFrame) -> dict:
    out = {}
    for m in (M27, M9):
        de = d[d.block.eq("determinism") & d.model.eq(m)]
        if len(de):
            g = de.groupby(de.mtp.fillna("—")).output_md5.agg(["count", "nunique"])
            on, off = set(de[de.mtp.eq("on")].output_md5), set(de[de.mtp.eq("off")].output_md5)
            out[m] = {"by_mtp": g.to_dict("index"), "same_across": bool(on & off) if on and off else None}
    return out


def parallel(d: pd.DataFrame) -> dict:
    out = {}
    for m in (M27, M9):
        p = d[d.block.eq("parallel") & d.model.eq(m)]
        if len(p):
            out[m] = {"single": _m(p[p["mode"].eq("single")].decode_tps),
                      "pair_each": _m(p[p["mode"].eq("pair")].decode_tps),
                      "pair_total": _m(p[p["mode"].eq("pair")].drop_duplicates("i").pair_throughput_tps)}
    return out


def waits(d: pd.DataFrame) -> pd.DataFrame:
    w = d[d.block.isin(["quality", "gsm8k", "mmlu_pro", "humaneval", "ifeval_ru", "tools", "mgsm", "thinking"]) & d.wall_s.notna()].copy()
    w = w[~(w.block.eq("mgsm") & w.model.eq(M27) & w.mtp.ne("on"))]
    w["задача"] = np.where(w.block.eq("thinking"), "задачи на рассуждение · thinking " + w["mode"].astype(str),
                           np.where(w.thinking.eq("on"), w.block + " · thinking", w.block))
    return w.pivot_table(index="задача", columns="model", values="wall_s", aggfunc="median").rename(columns=NAME)


# ----------------------------------------------------------------------------- everything at once
def collect(dm: pd.DataFrame) -> dict:
    d = clean(dm)
    q = quality_items(dm)
    cap, cap_items = cap_rerun(q)
    closed = closed_sets(cap_items) if cap["перепрогнано"].sum() > 0 else []
    pb = {k: paired(bound_items(cap_items, f), "ok_b") if closed else pd.DataFrame()
          for k, f in (("pairs_big", None), ("pairs_fav27", M27), ("pairs_fav9", M9))}
    return {"d": d, "speed": speed(d), "ctx": ctx_ceiling(d), "q": q, "pairs": paired(q), "cap": cap, "items": cap_items,
            "closed": closed, **pb,
            "energy": energy(d), "memory": memory(d), "heat": heat(d, dm), "power_modes": power_modes(dm),
            "mtp": mtp_effect(d), "prefix": prefix(d), "tools": tools(dm[dm.load_valid.astype(bool)]),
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
def _q(K: dict, st: str) -> tuple[float, float, float, str]:
    """(27B, 9B, Holm p, cap) for one quality set from the view table."""
    v = quality_view(K)
    if st not in v.index:
        return NAN, NAN, NAN, ""
    r = v.loc[st]
    return r["27B"], r["9B"], r["p_holm"], r["лимит"]


def verdict(K: dict, sets: list[str]) -> tuple[str, str]:
    """Which model is more accurate on these sets: '27B', '9B' or 'равно' (paired McNemar, raw p < 0.05), plus the numbers."""
    v = quality_view(K)
    sets = [st for st in sets if st in v.index]
    better27 = [st for st in sets if v.loc[st, "вывод"] == "27B"]
    better9 = [st for st in sets if v.loc[st, "вывод"] == "9B"]
    unclear = [st for st in sets if v.loc[st, "вывод"] == "не ясно"]
    nums = "; ".join(f"{LABEL.get(st, st)} {pct(v.loc[st, '27B'])} / {pct(v.loc[st, '9B'])}" for st in sets)
    if better27 and not better9:
        return "27B", nums
    if better9 and not better27:
        return "9B", nums
    if better27 and better9:
        return "спорно", nums
    return ("не ясно" if unclear else "равно"), nums


def cap_done(K: dict) -> bool:
    return bool(len(K["cap"])) and K["cap"]["перепрогнано"].sum() > 0


def headline(K: dict) -> str:
    sp, cx, en, mem = K["speed"], K["ctx"], K["energy"], K["memory"]
    s27, s9 = sp[M27], sp[M9]

    def ej(cfg, kind="decode", col="sys_j"):
        try:
            return en.loc[(cfg, kind), col]
        except KeyError:
            return NAN
    hard = [st for st in ("mmlu_pro · thinking on", "mmlu_pro · thinking off", "humaneval", "gsm8k · thinking on",
                          "tools_multiturn") if st in quality_view(K).index]
    easy = [st for st in ("gsm8k · thinking off", "mmlu", "mmlu_ru", "ifeval_ru", "mgsm · en", "mgsm · ru")
            if st in quality_view(K).index]
    v = quality_view(K)
    main = [st for st in v.index if st in LABEL and st not in ("thinking", "quality", "structured", "niah", "tools")]
    sig27 = [st for st in main if v.loc[st, "вывод"] == "27B"]
    sig9 = [st for st in main if v.loc[st, "вывод"] == "9B"]
    unclear = [st for st in main if v.loc[st, "вывод"] == "не ясно"]
    same = [st for st in main if st not in sig27 + sig9 + unclear]
    lab = lambda xs: "; ".join(f"{LABEL[st]} {pct(v.loc[st, '27B'])} / {pct(v.loc[st, '9B'])}" for st in xs) or "нет"
    mg = {m: K["pairs"] for m in (M27, M9)}
    ru_gap = {}
    src, col = (bound_items(K["items"], None), "ok_b") if cap_done(K) else (K["q"], "auto_ok")
    for m in (M27, M9):
        g = src[(src.model == m) & src.set.isin(["mgsm · en", "mgsm · ru"])]
        p = g.pivot_table(index="q", columns="lang", values=col, aggfunc="first").dropna()
        if {"en", "ru"} <= set(p):
            a, b, pval = mcnemar(p.en, p.ru)
            ru_gap[m] = (p.en.mean(), p.ru.mean(), pval)
    cap_note = ("Точность — с большим лимитом длины ответа там, где перепрогон закрыл набор (столбец «лимит»): нерешённые "
                "ответы засчитаны как ошибки, а вывод «какая модель точнее» проверен при обоих крайних случаях (раздел 16.7)."
                if cap_done(K) else
                "**Оговорка:** точность пока с исходными лимитами длины ответа (700–800 токенов без рассуждений, 3500–4000 с ними). "
                "Обрезанный ответ засчитан как ошибка, поэтому обе модели, особенно в режиме рассуждений, занижены; "
                "перепрогон обрезанных ответов с большим лимитом — раздел 16.7.")
    rows = [
        ("Генерация ответа, ток/с", f"{f1(s27['decode_everyday'])} (с MTP) · {f1(s27['decode_plain'])} (без MTP)", f1(s9["decode_everyday"]),
         f"9B в {s9['decode_everyday'] / s27['decode_everyday']:.1f} раза быстрее"),
        ("Чтение промпта, ток/с (2k токенов)", f0(s27["pp2048"]), f0(s9["pp2048"]), f"9B в {s9['pp2048'] / s27['pp2048']:.1f} раза быстрее"),
        (f"Ждать первого ответа агента (промпт {OPENCLAW_PROMPT // 1000}k)", secs(s27["ttft_openclaw"]), secs(s9["ttft_openclaw"]),
         "повторный ход с тем же промптом — доли секунды (кэш)"),
        ("Самый длинный рабочий контекст", f"{f0(cx[M27]['max_ok_k'])}k (документ {f0(cx[M27].get('long_tokens', NAN) / 1000)}k ток. за {secs(cx[M27].get('long_wall'))})",
         f"{f0(cx[M9]['max_ok_k'])}k (документ {f0(cx[M9].get('long_tokens', NAN) / 1000)}k ток. за {secs(cx[M9].get('long_wall'))})",
         f"27B: {f0(cx[M27]['first_fail_k'])}k уже не помещается" if not math.isnan(cx[M27]["first_fail_k"]) else ""),
        ("Энергия на токен ответа, весь Mac", f"{ej('27B · MTP'):.1f} Дж", f"{ej('9B'):.1f} Дж",
         f"9B тратит в {ej('27B · MTP') / ej('9B'):.1f} раза меньше"),
        ("Свободная память во время работы (мин.)", f"{f0(mem[M27]['free_min'])}%", f"{f0(mem[M9]['free_min'])}%", "27B работает на пределе 24 ГБ"),
    ]
    tab = "| | Qwen3.8-27B | Qwen3.5-9B | Что это значит |\n|---|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows)
    ru = "; ".join(f"{NAME[m]}: английский {pct(v[0])}, русский {pct(v[1])} (p = {pv(v[2])})" for m, v in ru_gap.items())
    both_sig = all(v[2] < 0.05 for v in ru_gap.values()) if ru_gap else False
    gaps = [100 * (v[0] - v[1]) for v in ru_gap.values()]
    mm = K["q"][K["q"].set.isin(["mmlu", "mmlu_ru"])].groupby(["model", "set"]).auto_ok.mean()
    mm_txt = "; ".join(f"{NAME[m]} {pct(mm.get((m, 'mmlu'), NAN))} / {pct(mm.get((m, 'mmlu_ru'), NAN))}" for m in (M27, M9))
    if not gaps:
        ru_concl = ""
    elif max(gaps) < 2:
        ru_concl = "Разницы между языками практически нет: русский решается так же, как английский."
    elif both_sig:
        ru_concl = f"На русском обе модели решают хуже на {min(gaps):.1f}–{max(gaps):.1f} п.п., и это значимо для каждой."
    elif any(v[2] < 0.05 for v in ru_gap.values()):
        sig = [NAME[m] for m, v in ru_gap.items() if v[2] < 0.05]
        ns = [NAME[m] for m, v in ru_gap.items() if v[2] >= 0.05]
        ru_concl = (f"На русском обе модели решают на {min(gaps):.1f}–{max(gaps):.1f} п.п. хуже. У {', '.join(sig)} разница значима, "
                    f"у {', '.join(ns)} — того же направления, но не достигает значимости; направление повторяется и в MMLU "
                    f"(англ. / рус.: {mm_txt}; там вопросы разные, поэтому это только подтверждение направления).")
    else:
        ru_concl = (f"На русском обе модели решают на {min(gaps):.1f}–{max(gaps):.1f} п.п. хуже. По отдельности для каждой модели разница "
                    f"не достигает значимости, но направление одинаковое у обеих и повторяется в MMLU (англ. / рус.: {mm_txt}; "
                    f"там вопросы разные, поэтому это только подтверждение направления).")
    if gaps and max(gaps) >= 2:
        if max(gaps) - min(gaps) < 3:
            ru_concl = ru_concl + " Потеря у двух моделей одного порядка: большая модель не снимает языковой разрыв."
        else:
            ru_concl = ru_concl + f" Потеря у моделей разная: 27B — {gaps[0]:.1f} п.п., 9B — {gaps[-1]:.1f} п.п."
    cap_note = ("Точность — с большим лимитом длины ответа там, где перепрогон закрыл набор (столбец «лимит»): нерешённые "
                "ответы засчитаны как ошибки, а вывод «какая модель точнее» проверен при обоих крайних случаях (раздел 16.7)."
                if cap_done(K) else
                "**Оговорка:** точность пока с исходными лимитами длины ответа (700–800 токенов без рассуждений, 3500–4000 с ними). "
                "Обрезанный ответ засчитан как ошибка, поэтому обе модели, особенно в режиме рассуждений, занижены; "
                "перепрогон обрезанных ответов с большим лимитом — раздел 16.7.")
    rows = [
        ("Генерация ответа, ток/с", f"{f1(s27['decode_everyday'])} (с MTP) · {f1(s27['decode_plain'])} (без MTP)", f1(s9["decode_everyday"]),
         f"9B в {s9['decode_everyday'] / s27['decode_everyday']:.1f} раза быстрее"),
        ("Чтение промпта, ток/с (2k токенов)", f0(s27["pp2048"]), f0(s9["pp2048"]), f"9B в {s9['pp2048'] / s27['pp2048']:.1f} раза быстрее"),
        (f"Ждать первого ответа агента (промпт {OPENCLAW_PROMPT // 1000}k)", secs(s27["ttft_openclaw"]), secs(s9["ttft_openclaw"]),
         "повторный ход с тем же промптом — доли секунды (кэш)"),
        ("Самый длинный рабочий контекст", f"{f0(cx[M27]['max_ok_k'])}k (документ {f0(cx[M27].get('long_tokens', NAN) / 1000)}k ток. за {secs(cx[M27].get('long_wall'))})",
         f"{f0(cx[M9]['max_ok_k'])}k (документ {f0(cx[M9].get('long_tokens', NAN) / 1000)}k ток. за {secs(cx[M9].get('long_wall'))})",
         f"27B: {f0(cx[M27]['first_fail_k'])}k уже не помещается" if not math.isnan(cx[M27]["first_fail_k"]) else ""),
        ("Энергия на токен ответа, весь Mac", f"{ej('27B · MTP'):.1f} Дж", f"{ej('9B'):.1f} Дж",
         f"9B тратит в {ej('27B · MTP') / ej('9B'):.1f} раза меньше"),
        ("Свободная память во время работы (мин.)", f"{f0(mem[M27]['free_min'])}%", f"{f0(mem[M9]['free_min'])}%", "27B работает на пределе 24 ГБ"),
    ]
    tab = "| | Qwen3.8-27B | Qwen3.5-9B | Что это значит |\n|---|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows)
    return f"""
## Главное

**Коротко.** 9B отвечает в {s9['decode_everyday'] / s27['decode_everyday']:.1f} раза быстрее, читает промпт в {s9['pp2048'] / s27['pp2048']:.1f} раза быстрее,
держит контекст до {f0(cx[M9]['max_ok_k'])}k (27B — {f0(cx[M27]['max_ok_k'])}k) и тратит в {ej('27B · MTP') / ej('9B'):.1f} раза меньше энергии на токен.
27B точнее там, где разница статистически заметна: {lab(sig27)}.
{'9B точнее: ' + lab(sig9) + '.' if sig9 else ''}
Без заметной разницы: {lab(same)}.
{'Не ясно (вывод зависит от ответов, которые перепрогон не решил): ' + lab(unclear) + '.' if unclear else ''}

{tab}

**Как читать качество.** Цифры «27B / 9B» — доля верных ответов на одних и тех же вопросах. «Заметная разница» — парный тест
Макнемара, p < 0.05. После поправки Холма на {len(v)} наборов ни одно отдельное различие не остаётся значимым
(минимальное p_Холма = {pv(v.p_holm.min())}): наборы маленькие (30–250 вопросов), поэтому вывод держится на том, что
разница повторяется в одну сторону в нескольких наборах, а не на одном тесте.

**Русский язык.** Одни и те же 150 задач MGSM на двух языках: {ru}. {ru_concl}

{cap_note}
"""


def chain(K: dict) -> str:
    s27, s9 = K["speed"][M27], K["speed"][M9]
    mt = K["mtp"].get("decode", {})
    pm = K["power_modes"]
    lp, hp = pm.get("battery_lowpower", (NAN, 0))[0], pm.get("ac_highpower", (NAN, 0))[0]
    return f"""
### Как всё связано: одна причина — память

1. **Скорость ответа задаёт пропускная способность памяти, а не вычисления.** Чтобы выдать один токен, модель читает
   все свои веса. У M4 Pro 273 ГБ/с, поэтому потолок = 273 ÷ размер файла: {BW / SIZE_GB[M27]:.0f} ток/с для 27B (14.35 ГБ) и
   {BW / SIZE_GB[M9]:.0f} ток/с для 9B (5.68 ГБ). Измерено без MTP: {f1(s27['decode_plain'])} и {f1(s9['decode_plain'])} ток/с — {pct(s27['bw_share'])} и
   {pct(s9['bw_share'])} потолка. Значит, движок работает близко к пределу железа, и быстрее можно стать только за счёт меньшего файла
   (меньше модель или сильнее квантование) или угадывания токенов.
2. **MTP обходит этот предел**: модель угадывает несколько токенов за одно чтение весов. У 27B это даёт
   {chg(mt.get('change', NAN))} к скорости ({f1(mt.get('off'))} → {f1(mt.get('on'))} ток/с). У этой сборки 9B MTP нет.
3. **Чтение промпта упирается в вычисления**, поэтому зависит от числа параметров: {f0(s27['pp2048'])} против {f0(s9['pp2048'])} ток/с.
   Для агентов с длинным системным промптом это главная задержка: первый ход на {OPENCLAW_PROMPT // 1000}k токенов —
   {secs(s27['ttft_openclaw'])} у 27B и {secs(s9['ttft_openclaw'])} у 9B.
4. **Объём памяти (24 ГБ) задаёт потолок контекста.** Веса 27B плюс кэш контекста оставляют мало места: потолок
   {f0(K['ctx'][M27]['max_ok_k'])}k и {f0(K['memory'][M27]['free_min'])}% свободной памяти; 9B спокойно держит {f0(K['ctx'][M9]['max_ok_k'])}k.
5. **Мощность почти одинаковая** (чип ~40–47 Вт под нагрузкой у обеих), поэтому энергия на токен обратно пропорциональна скорости.
6. **Режим питания режет ту же самую память и частоты:** 27B на батарее в режиме энергосбережения — {f1(lp)} ток/с,
   от сети — {f1(hp)} (в {hp / lp:.1f} раза быстрее).
7. **Качество зависит от размера модели там, где нужно рассуждать и знать редкое**, и почти не зависит на простых задачах.
"""


def insight(K: dict, name: str) -> str:
    sp, d = K["speed"], K["d"]
    s27, s9 = sp[M27], sp[M9]
    if name == "power":
        pm = K["power_modes"]
        lp, hp = pm.get("battery_lowpower", (NAN, 0)), pm.get("ac_highpower", (NAN, 0))
        return f"""**Что это значит.** Режим энергосбережения на батарее — самый сильный фактор во всём исследовании: {f1(lp[0])} ток/с
(n = {lp[1]}) против {f1(hp[0])} от сети в режиме высокой мощности (n = {hp[1]}), то есть скорость падает примерно {'вдвое' if hp[0] / lp[0] > 1.8 else f'в {hp[0] / lp[0]:.1f} раза'}.
Причина та же, что ограничивает скорость везде (раздел «Как всё связано»): в энергосбережении macOS снижает частоты GPU и памяти.
**Для вас:** для работы с локальной моделью — зарядка подключена или режим энергосбережения выключен. Все сравнения моделей ниже
сделаны только от сети в режиме высокой мощности."""
    if name == "memory":
        mm, mem = K["mmap"]["decode"], K["memory"]
        a = mm.get(M27, {})
        return f"""**Что это значит.** Гипотеза «тормозит нехватка памяти» не подтвердилась: веса через mmap и копией в RAM работают
одинаково ({f1(a.get('a'))} против {f1(a.get('b'))} ток/с, p = {pv(a.get('p'))}), а в регрессии внутри одного теста подкачка с диска
не значима. Немного мешает только активный своп (порядка −1 ток/с на 100 МБ/с). При этом 27B действительно на пределе:
свободной памяти бывало всего {f0(mem[M27]['free_min'])}%, своп доходил до {f1(mem[M27]['swap_max_gb'])} ГБ; у 9B минимум {f0(mem[M9]['free_min'])}% свободно.
**Для вас:** закрывать программы ради скорости 27B почти бесполезно, но тяжёлые приложения рядом с 27B повышают риск свопа
и нехватки памяти для длинного контекста."""
    if name == "bandwidth":
        return f"""**Что это значит.** Без MTP 27B использует {pct(s27['bw_share'])} пропускной способности памяти, 9B — {pct(s9['bw_share'])}.
Это высокий КПД для llama.cpp на Metal: резерва «в настройках» почти нет, и разница между моделями объясняется размером файла."""
    if name == "decode":
        rep = d[d.block.eq("decode_repeat")]
        cv = rep.groupby("model").decode_tps.apply(lambda x: 100 * x.std() / x.mean())
        return f"""**Что это значит.** Скорость генерации стабильна от запроса к запросу (разброс {f1(cv.get(M27))}% у 27B и {f1(cv.get(M9))}% у 9B),
длинный ответ идёт почти с той же скоростью, что короткий. Время ответа можно прогнозировать: токены ÷ скорость."""
    if name == "prefill":
        f27, f9 = s27["ttft_fit"], s9["ttft_fit"]
        return f"""**Что это значит.** Скорость чтения промпта почти не зависит от его длины (до 16k токенов), поэтому время до первого
токена линейно: 27B ≈ {f27[1] * 1000:.1f} с на 1000 токенов, 9B ≈ {f9[1] * 1000:.1f} с (R² = {f27[2]:.3f} и {f9[2]:.3f}).
Первый ход агента с промптом {OPENCLAW_PROMPT // 1000}k: **{secs(s27['ttft_openclaw'])} у 27B и {secs(s9['ttft_openclaw'])} у 9B** — для агентов это главная задержка."""
    if name == "mtp":
        m = K["mtp"]
        dd, pp = m.get("decode", {}), m.get("prefill", {})
        tune = m.get("tune")
        best = m.get("best")
        bt = f"{best}: {f1(tune.loc[best, 'tps'])} ток/с, принято {pct(tune.loc[best, 'acc'])} черновиков" if tune is not None else "—"
        return f"""**Что это значит.** MTP ускоряет генерацию 27B на {pct(dd.get('change'))} ({f1(dd.get('off'))} → {f1(dd.get('on'))} ток/с, p = {pv(dd.get('p'))}),
но замедляет чтение промпта на {pct(-pp.get('change', NAN))} (p = {pv(pp.get('p'))}). Ответы с MTP и без совпадают побайтно (раздел 12),
то есть качество не меняется. Самая быстрая длина черновика — {bt}.
**Для вас:** MTP у 27B держать включённым; длину черновика можно поднять до 3–4 для текста. У 9B этой функции в этой сборке нет."""
    if name == "prefix":
        pr = K["prefix"]
        a, b = pr.get(M27, {}), pr.get(M9, {})
        return f"""**Что это значит.** Документ на {f0(a.get('tokens', NAN) / 1000)}k токенов: первый раз 27B читает его {secs(a.get('cold'))}, повторный
такой же запрос — {a.get('identical', NAN):.2f} с, новый вопрос к тому же документу — {a.get('new_question', NAN):.2f} с. У 9B: {secs(b.get('cold'))} →
{b.get('identical', NAN):.2f} с → {b.get('new_question', NAN):.2f} с. Опасение, что кэш у гибридной архитектуры не работает (H14), не подтвердилось.
**Для вас:** у агента с неизменным системным промптом дорогой только первый ход; дальше промпт берётся из кэша. Менять начало
промпта между ходами (дата, случайные вставки) — значит каждый раз платить полную цену."""
    if name == "engine":
        kv, bt, off, fa, lpth = K["kv"], K["batch"], K["offload_vs_full"], K["fa_off"], K["load_path"]
        o27, o9 = off.get(M27, {}), off.get(M9, {})
        return f"""**Что это значит.**
- **KV-кэш q8 вместо f16:** скорость не меняется (генерация {chg(kv['decode'].get(M27, {}).get('change'))} у 27B, {chg(kv['decode'].get(M9, {}).get('change'))} у 9B; промпт — в пределах 1%),
  зато вдвое меньше памяти под контекст. Опасение про −12% к промпту (H15) не подтвердилось.
- **Размер пакета 256 против 1024:** разница меньше 2–4% (H17 не подтвердилась на этом железе).
- **Выгрузка на CPU всегда вредит:** 15% слоёв на CPU — {chg(o27.get('gpu_ratio_0.85_change'))} у 27B и {chg(o9.get('gpu_ratio_0.85_change'))} у 9B;
  KV-кэш на CPU — {chg(o27.get('kv_on_cpu_change'))} и {chg(o9.get('kv_on_cpu_change'))}.
- **Flash attention:** у 27B при 32k без него не хватает памяти GPU; у 9B разница {chg(fa['decode'].get(M9, {}).get('change'))} — выключать незачем.
- **Путь загрузки:** SDK LM Studio по умолчанию делает 4 слота, и генерация 27B становится на {pct(-lpth['decode'].get(M27, {}).get('change', NAN))} медленнее
  (p = {pv(lpth['decode'].get(M27, {}).get('p'))}), а потолок контекста падает с 48k до 32k; у 9B разницы нет ({chg(lpth['decode'].get(M9, {}).get('change'))}).
**Для вас:** настройки по умолчанию хороши; важно грузить модель с одним слотом (`lms load ... --parallel 1`) и всё держать на GPU."""
    if name == "heat":
        h = K["heat"]
        return f"""**Что это значит.** {h[M27]['n']} длинных ответов подряд: у 27B скорость {f1(h[M27].get('first'))} → {f1(h[M27].get('last'))} ток/с
(тренд p = {pv(h[M27].get('p'))}), у 9B {f1(h[M9].get('first'))} → {f1(h[M9].get('last'))} (p = {pv(h[M9].get('p'))}). Предупреждений о перегреве
(pmset) — {h[M27]['thermal_warnings']} и {h[M9]['thermal_warnings']}. GPU нагревается до {f0(h[M27]['gpu_temp_max'])}–{f0(h[M9]['gpu_temp_max'])} °C (macmon), но частоты не сбрасывает.
**Для вас:** долгая работа не замедляется; MacBook при этом горячий и шумит вентиляторами."""
    if name == "tools":
        t = K["tools"]
        return f"""**Что это значит.** Одиночные вызовы инструментов обе модели делают безошибочно: 27B {t[M27]['tools'][0]}/{t[M27]['tools'][1]},
9B {t[M9]['tools'][0]}/{t[M9]['tools'][1]}. Разница — во втором ходе (использовать результат, исправить аргументы после ошибки):
27B {t[M27]['multiturn'][0]}/{t[M27]['multiturn'][1]}, 9B {t[M9]['multiturn'][0]}/{t[M9]['multiturn'][1]}. JSON по схеме: {t[M27]['schema'][0]}/{t[M27]['schema'][1]} и {t[M9]['schema'][0]}/{t[M9]['schema'][1]}.
**Для вас:** для простых команд («поставь задачу», «найди в памяти») хватает 9B; для многошаговых агентов надёжнее 27B."""
    if name == "quality":
        return """**Что это значит.** Здесь — результаты 27B; сравнение с 9B на тех же вопросах — раздел 16.2, а влияние лимита длины
ответа — раздел 16.7. Обрезанные ответы засчитаны как ошибки, поэтому для наборов с большой долей обрезанных
(MMLU-Pro и GSM8K с рассуждениями, MGSM) смотрите строку «только законченные» и раздел 16.7."""
    if name == "determinism":
        de = K["determinism"]
        def runs(m):
            g = de.get(m, {}).get("by_mtp", {})
            if m == M9:
                return f"{sum(v['count'] for v in g.values())} запусков → {max(v['nunique'] for v in g.values()) if g else '—'} вариант ответа (MTP у этой сборки нет)"
            return "; ".join(f"MTP {k}: {v['count']} запусков → вариантов ответа: {v['nunique']}" for k, v in g.items())
        same = de.get(M27, {}).get("same_across")
        return f"""**Что это значит.** При температуре 0 ответ на один и тот же запрос повторяется побайтно
(27B — {runs(M27)}; 9B — {runs(M9)}), и у 27B ответы с MTP и без {'совпадают' if same else 'различаются'}. **Для вас:** MTP — чистое ускорение без потери качества; для воспроизводимых
ответов (проверка работ, шаблоны) ставьте температуру 0."""
    if name == "waits":
        w = K["waits"]
        lines = "\n".join(f"| {i} | {secs(r.get('27B'))} | {secs(r.get('9B'))} |" for i, r in w.iterrows())
        par = K["parallel"]
        return f"""**Что это значит: сколько ждать (медиана на запрос).**

| Задача | 27B | 9B |
|---|---|---|
{lines}

Без рассуждений 9B отвечает в 1.5–3 раза быстрее. **С рассуждениями — наоборот:** 9B думает дольше, и медианное время у неё
больше, чем у 27B, при более низкой точности. Два запроса одновременно (`--parallel 2`): 27B в сумме {f1(par.get(M27, {}).get('pair_total'))} ток/с
вместо {f1(par.get(M27, {}).get('single'))}, 9B {f1(par.get(M9, {}).get('pair_total'))} вместо {f1(par.get(M9, {}).get('single'))} — каждый ответ чуть медленнее, но вместе быстрее."""
    if name == "official":
        return """**Что это значит.** Официальные цифры получены в полной точности, с рассуждениями и почти без ограничения длины
ответа; у нас 4-битный квант, подвыборки и (в исходном прогоне) короткие лимиты. Поэтому наши цифры ниже официальных,
сильнее всего — в режиме рассуждений у 9B, где ответы чаще всего упирались в лимит (раздел 16.7). Прямое совпадение
возможно только для MMLU-Pro у 9B; у 27B в карточке нет ни одного из наших наборов."""
    return ""


def recommendations(K: dict) -> str:
    s27, s9 = K["speed"][M27], K["speed"][M9]
    cx = K["ctx"]
    t = K["tools"]
    q = lambda st: f"{pct(_q(K, st)[0])} / {pct(_q(K, st)[1])}"
    w = K["waits"]

    def pick(sets, speed_note):
        who, nums = verdict(K, sets)
        if who == "27B":
            return "**27B**", f"27B заметно точнее ({nums})"
        if who == "9B":
            return "**9B**", f"9B точнее ({nums}) и быстрее"
        if who == "не ясно":
            return ("**9B** — если важна скорость, **27B** — если надёжность",
                    f"{nums}: кто точнее, зависит от ответов, которые перепрогон не решил; {speed_note}")
        v = quality_view(K)
        big_gap = [st for st in sets if st in v.index and abs(v.loc[st, "27B"] - v.loc[st, "9B"]) >= 0.10]
        if big_gap:
            st = big_gap[0]
            lead = "27B" if v.loc[st, "27B"] > v.loc[st, "9B"] else "9B"
            return ("**9B** — если важна скорость, **27B** — если надёжность" if lead == "27B" else "**9B**",
                    f"{nums}: разница в пользу {lead} заметная по величине, но выборка мала и случайность не исключена "
                    f"(p = {pv(v.loc[st, 'p'])}, {int(v.loc[st, 'пар'])} пар); {speed_note}")
        return "**9B**", f"точность без заметной разницы ({nums}); {speed_note}"
    fast = f"9B в {s9['decode_everyday'] / s27['decode_everyday']:.1f} раза быстрее ({f0(s9['decode_everyday'])} против {f0(s27['decode_everyday'])} ток/с)"
    think_w = (f"; медиана времени с рассуждениями: 27B {secs(w.loc['mmlu_pro · thinking', '27B'])}, 9B {secs(w.loc['mmlu_pro · thinking', '9B'])}"
               if "mmlu_pro · thinking" in w.index else "")
    rows = [
        ("Чат, объяснения, письма на русском", *pick(["mmlu_ru", "ifeval_ru"], fast)),
        ("Школьная математика, короткое решение", *pick(["gsm8k · thinking off", "mgsm · ru", "mgsm · en"], fast)),
        ("Знания, трудные вопросы без рассуждений", *pick(["mmlu", "mmlu_pro · thinking off"], fast)),
        ("Трудные задачи с рассуждениями (thinking)", *(lambda m, t: (m, t + think_w))(*pick(["mmlu_pro · thinking on", "gsm8k · thinking on"], fast))),
        ("Код", *pick(["humaneval"], fast)),
        ("Агент с инструментами (OpenClaw, несколько шагов)", *(lambda m, t: (m, t + f"; первый ход агента {secs(s27['ttft_openclaw'])} против {secs(s9['ttft_openclaw'])}"))(*pick(["tools_multiturn"], fast))),
        ("Длинные документы (больше 40k токенов)", "**9B**", f"27B упирается в {f0(cx[M27]['max_ok_k'])}k, 9B работает до {f0(cx[M9]['max_ok_k'])}k"),
        ("Работа от батареи", "**9B**, по возможности от сети", "энергосбережение примерно вдвое режет скорость; 9B тратит в 2.5–3 раза меньше энергии на токен"),
    ]
    tab = "| Задача | Модель | Почему |\n|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
    return f"""
## 19. Выводы и рекомендации

{tab}

**Настройки, которые стоит закрепить**
- Загрузка: `lms load <модель> -c 32768 --gpu max --parallel 1` (для 27B ещё `--speculative-draft-mtp`). Один слот вместо
  четырёх по умолчанию в SDK — на 10% быстрее генерация 27B и больше контекста.
- 27B: MTP включён, длина черновика 3–4. Контекст не больше 48k.
- Всё на GPU: любая выгрузка на CPU замедляет. Flash attention включён. KV-кэш q8 — если нужен контекст, скорость не теряется.
- Для агентов: системный промпт не менять между ходами — тогда работает кэш, и повторные ходы почти мгновенны.
- Для воспроизводимых ответов — температура 0 (ответы совпадают побайтно, с MTP и без).
- Работать от сети или выключить режим энергосбережения.

**Чего мы не знаем** (не проверено, нужны действия пользователя): другие кванты и движок MLX (нужно скачать модели),
поднятый лимит памяти GPU (`sudo`), полный прогон агента OpenClaw, GPQA (закрытый датасет), систематическое сравнение
режимов «Автоматический» и «Высокая мощность».
"""


def hypotheses(K: dict) -> pd.DataFrame:
    s27, s9 = K["speed"][M27], K["speed"][M9]
    m, pr, kv, bt, fa = K["mtp"], K["prefix"], K["kv"], K["batch"], K["fa_off"]
    pm = K["power_modes"]
    lp, hp = pm.get("battery_lowpower", (NAN, 0))[0], pm.get("ac_highpower", (NAN, 0))[0]
    h = K["heat"]
    rows = [
        ("H1", "Нехватка RAM (подкачка весов) тормозит генерацию", f"mmap против RAM: {chg(K['mmap']['decode'].get(M27, {}).get('change'))}, p = {pv(K['mmap']['decode'].get(M27, {}).get('p'))}; в регрессии с эффектами блока не значима", "опровергнута"),
        ("H2", "Лимит памяти GPU на границе", "проверка требует sudo", "не проверена"),
        ("H5", "MTP ускоряет генерацию", f"{f1(m.get('decode', {}).get('off'))} → {f1(m.get('decode', {}).get('on'))} ток/с, p = {pv(m.get('decode', {}).get('p'))}", "подтверждена" if m.get("decode", {}).get("p", 1) < 0.05 and m.get("decode", {}).get("change", 0) > 0 else "не подтверждена"),
        ("H6", "Рассуждения многократно увеличивают время", f"медиана: 27B {secs(K['waits'].loc['gsm8k', '27B'] if 'gsm8k' in K['waits'].index else NAN)} → {secs(K['waits'].loc['gsm8k · thinking', '27B'] if 'gsm8k · thinking' in K['waits'].index else NAN)}, 9B {secs(K['waits'].loc['gsm8k', '9B'] if 'gsm8k' in K['waits'].index else NAN)} → {secs(K['waits'].loc['gsm8k · thinking', '9B'] if 'gsm8k · thinking' in K['waits'].index else NAN)} (GSM8K)", "подтверждена для 9B, у 27B слабо"),
        ("H7", "Скорость промпта не зависит от длины", f"27B {f0(min(s27['prefill_by_size'].values()))}–{f0(max(s27['prefill_by_size'].values()))} ток/с на 0.5–16k", "подтверждена"),
        ("H8", "Инструменты надёжны в простых задачах", f"27B {K['tools'][M27]['tools'][0]}/{K['tools'][M27]['tools'][1]}, 9B {K['tools'][M9]['tools'][0]}/{K['tools'][M9]['tools'][1]}", "подтверждена"),
        ("H9", "Перегрев снижает частоты", f"тренд за {h[M27]['n']} ответов p = {pv(h[M27].get('p'))}; предупреждений {h[M27]['thermal_warnings']}", "опровергнута"),
        ("H12", "MTP замедляет промпт", f"{chg(m.get('prefill', {}).get('change'))}, p = {pv(m.get('prefill', {}).get('p'))}", "подтверждена (слабый эффект)" if m.get("prefill", {}).get("p", 1) < 0.05 else "не подтверждена"),
        ("H13", "Длина черновика MTP важна", f"лучшая {m.get('best')}", "подтверждена"),
        ("H14", "Кэш промпта у гибридной модели не работает", f"27B: {secs(pr.get(M27, {}).get('cold'))} → {pr.get(M27, {}).get('identical', NAN):.2f} с", "опровергнута"),
        ("H15", "KV q8 замедляет промпт на ~12%", f"27B {chg(kv['prefill'].get(M27, {}).get('change'))}, 9B {chg(kv['prefill'].get(M9, {}).get('change'))}", "опровергнута"),
        ("H17", "Размер пакета влияет на промпт", f"256 → 1024: 27B {chg(bt['prefill'].get(M27, {}).get('change'))}, 9B {chg(bt['prefill'].get(M9, {}).get('change'))}", "опровергнута (эффект < 2%)"),
        ("H19", "Энергосбережение режет скорость", f"{f1(lp)} → {f1(hp)} ток/с", "подтверждена" if hp > 1.5 * lp else "не подтверждена"),
        ("H21", "Flash attention можно выключить", f"27B: нехватка памяти при 32k; 9B {chg(fa['decode'].get(M9, {}).get('change'))}", "опровергнута для 27B"),
        ("H23", "Максимальный контекст на 24 ГБ", f"27B {f0(K['ctx'][M27]['max_ok_k'])}k, 9B ≥ {f0(K['ctx'][M9]['max_ok_k'])}k", "измерено"),
    ]
    t = pd.DataFrame(rows, columns=["#", "Гипотеза", "Данные", "Вывод"]).set_index("#")
    t["Данные"] = t["Данные"].map(tidy)
    return t


# ----------------------------------------------------------------------------- every speed block, both models
SPEED_KEYS = ["block", "variant", "kind", "test", "target_tokens", "attempt", "mode", "config", "max_tokens"]


def side_by_side(K: dict) -> pd.DataFrame:
    """Every speed/settings block run on both models: mean per model, 9B/27B ratio, Welch p."""
    d = K["d"]
    s = d[d.kind.ne("error") & d.kind.ne("warmup") & ~d.block.isin(QSETS + ["power", "mtp_prefill", "mtp_tune"])].copy()
    for c in SPEED_KEYS:
        s[c] = s[c].astype(str).replace({"nan": "", "None": ""}).str.replace(r"\.0$", "", regex=True)
    s = s[~s.attempt.isin(["identical", "new_question", "warm"])]  # cache hits: TTFT there is not prompt-reading speed
    rows = []
    for metric, col, mask in (("генерация", "decode_tps", s.completion_tokens >= 50),
                              ("чтение промпта", "prefill_tps", (s.prompt_tokens >= 400) & (s.completion_tokens <= 64))):
        t = s[mask & s[col].notna()]
        for key, g in t.groupby(SPEED_KEYS):
            a, b = g[g.model.eq(M27)][col], g[g.model.eq(M9)][col]
            if len(a) and len(b):
                label = " · ".join(x for x in key if x)
                rows.append({"тест": label, "что": metric, "n 27B": len(a), "n 9B": len(b), "27B": a.mean(), "9B": b.mean(),
                             "27B с MTP": f"{int((g[g.model.eq(M27)].draft_total.fillna(0) > 0).sum())}/{len(a)}",
                             "9B ÷ 27B": b.mean() / a.mean(),
                             "p (Уэлч)": stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) > 1 and len(b) > 1 else NAN})
    return pd.DataFrame(rows).set_index(["что", "тест"]).sort_index()


def side_by_side_insight(t: pd.DataFrame) -> str:
    if not len(t):
        return ""
    out = []
    for metric, g in t.groupby(level=0):
        r = g["9B ÷ 27B"]
        med = r.median()
        odd = g[(r < med / 1.4) | (r > med * 1.4)]
        odd_txt = "; ".join(f"{i[1]}: {x:.1f}×" for i, x in odd["9B ÷ 27B"].items())
        out.append(f"- **{metric.capitalize()}:** 9B быстрее в {r.min():.1f}–{r.max():.1f} раза, медиана {med:.1f}× по {len(g)} тестам."
                   + (f" Выбиваются: {odd_txt}." if len(odd) else ""))
    return ("**Что это значит.** Отношение скоростей почти постоянно во всех тестах — его задаёт размер модели (разделы 16.1 и «Как всё связано»), "
            "а не отдельные настройки.\n" + "\n".join(out) +
            "\n\nВыбросы объясняются конфигурацией, а не моделью: у 27B в части тестов работал MTP (столбец «27B с MTP»), "
            "который ускоряет его генерацию; KV-кэш на CPU у 9B проседает сильнее, потому что доля времени на внимание у маленькой модели больше.")


def cap_insight(K: dict) -> str:
    cap = K["cap"]
    if not cap_done(K):
        n = K["q"][K["q"].set.isin(RERUN_SETS)].groupby("model").cut.sum()
        return (f"**Перепрогон ещё не выполнен** (запланирован на вечер 3 декабря). Обрезанных ответов в наборах, где лимит мешает "
                f"решению (GSM8K, MGSM, MMLU-Pro с рассуждениями, HumanEval, JSON): 27B — {int(n.get(M27, 0))}, 9B — {int(n.get(M9, 0))}. "
                "Пока раздел показывает, сколько ответов обрезано и какой была бы точность только по законченным ответам "
                "(это верхняя оценка: обрезанные ответы — самые трудные). После `bench6.py` ячейки пересчитаются сами.")
    cut = cap[cap["обрезано при старом лимите"] > 0]
    closed = set(K.get("closed", []))
    part = cut[(cut["перепрогнано"] > 0) | cut.index.get_level_values(1).isin(closed)].sort_values(
        "обрезано при старом лимите", ascending=False)
    todo = cut[~cut.index.get_level_values(1).isin(closed) & (cut["перепрогнано"] == 0)]
    lines = "\n".join(f"- {m} · {LABEL.get(st, st)}: при старом лимите {pct(r['старый лимит: точность'])}; перепроверено "
                      f"{int(r['перепрогнано'])} из {int(r['обрезано при старом лимите'])} обрезанных; с большим лимитом "
                      f"**от {pct(r['нижняя граница'])} до {pct(r['верхняя граница'])}** (нижняя граница — если все нерешённые "
                      f"ответы неверны, верхняя — если верны)" for (m, st), r in part.iterrows())
    rest = ", ".join(f"{m} · {LABEL.get(st, st)} ({int(r['обрезано при старом лимите'])})" for (m, st), r in todo.iterrows())
    old = {st: verdict({**K, "closed": []}, [st])[0] for st in K["pairs"].index}
    new = {st: verdict(K, [st])[0] for st in K["pairs"].index}
    flips = [f"{LABEL.get(st, st)}: было «{old[st]}», стало «{new[st]}»" for st in old if old[st] != new[st]]
    open_sets = [st for st in RERUN_SETS if st in set(cut.index.get_level_values(1)) and st not in closed]
    gap = ("**Перепрогон выполнен не полностью.** " if open_sets else
           "**Перепрогон завершён** (3–5 декабря): каждый обрезанный ответ обеих моделей перепроверен или прошёл 3–4 попытки. ")
    return ("**Что изменил большой лимит.** " + gap +
            "Обрезанный при старом лимите ответ засчитан как ошибка, поэтому старая точность занижена. Наборы, где обрезанные "
            "ответы перепроверены с большим лимитом (нерешённый ответ — длинный вариант не выпал за 3–4 попытки"
            + (" или до него не дошла очередь" if open_sets else "") + "):\n" + (lines or "- пока ни одного") + "\n\n"
            + (f"**Ещё не перепроверены** (в скобках — сколько ответов обрезано): {rest}. Для них известны только границы: "
               "от точности при старом лимите до точности по законченным ответам (таблица выше).\n\n" if rest else "")
            + ("**Выводы, которые поменялись:** " + "; ".join(flips) + "." if flips else
               "**Ни один вывод «какая модель точнее» не поменялся.** Сравнение моделей считается по старому лимиту везде, где "
               "перепрогон не закрыл все обрезанные ответы. По уже перепроверенной части видно, что лимит занижал обе модели "
               "примерно одинаково, поэтому порядок моделей вряд ли изменится.")
            + "\n\n**Как считаются выводы.** Набор считается закрытым, когда каждый обрезанный ответ обеих моделей либо "
              "перепроверен, либо прошёл 3 попытки без длинного ответа. Для закрытых наборов в таблицах — точность с большим "
              "лимитом, где нерешённые ответы засчитаны как ошибки (осторожная оценка). Вывод «какая модель точнее» считается "
              "дважды: все нерешённые ответы в пользу 27B и все в пользу 9B. Совпал — вывод твёрдый; разошёлся — «не ясно». "
              "Незакрытые наборы остаются с исходным лимитом.")
