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


def pv(p) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "—"
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def secs(s) -> str:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return "—"
    return f"{s:.0f} с" if s < 90 else f"{s / 60:.1f} мин"


def md(text: str):
    from IPython.display import Markdown, display
    display(Markdown(text))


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
    out = []
    for (m, st), g in items.groupby(["model", "set"]):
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
                    "обрезано и при большом": int(g.still_cut.sum())})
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
    big = q.merge(cap_items[["model", "set", "key", "ok_big", "resolved"]], on=["model", "set", "key"], how="left")
    big = big[big.resolved.astype(bool)]
    return {"d": d, "speed": speed(d), "ctx": ctx_ceiling(d), "q": q, "pairs": paired(q), "cap": cap,
            "pairs_big": paired(big, "ok_big") if len(big) and cap["перепрогнано"].sum() > 0 else pd.DataFrame(),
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
    """The comparison table to quote: large-cap results where the re-run resolved every cut item, else original."""
    p = K["pairs"].copy()
    if len(K["pairs_big"]):
        pb = K["pairs_big"]
        for st in pb.index:
            full = all(K["cap"].loc[(NAME[m], st), "не решено"] == 0 for m in (M27, M9) if (NAME[m], st) in K["cap"].index)
            if full and st in p.index:
                p.loc[st, ["27B", "9B", "только 27B", "только 9B", "p"]] = pb.loc[st, ["27B", "9B", "только 27B", "только 9B", "p"]]
                p.loc[st, "лимит"] = "большой"
        p["p_holm"] = holm(p.p)
    p["лимит"] = p.get("лимит", pd.Series(index=p.index, dtype=object)).fillna("исходный")
    return p
