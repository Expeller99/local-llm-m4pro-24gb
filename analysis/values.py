"""Every number quoted in the prose of paper_ru.md / paper_en.md, computed from the raw data.

The text refers to a value as {{name}}; build_paper.py substitutes it when it writes the notebooks, so the prose
cannot drift away from the tables. Numbers use a decimal point in both languages, like the tables and figures.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import nb_summary as S
from nb_helpers import bootstrap_diff, load_all, wilson

M27, M9 = S.M27, S.M9


def f(x, d: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:,.{d}f}".replace(",", " ").replace("-", "−")


def pc(x, d: int = 0) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def sg(x, d: int = 0) -> str:
    """Signed percent change: +42%, −10%."""
    v = round(100 * x, d)
    return ("+" if v > 0 else "−" if v < 0 else "±") + f"{abs(v):.{d}f}%"


def p_(p) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "—"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def P(p) -> str:
    """'p = 0.012' or 'p < 0.001'."""
    s = p_(p)
    return f"p {s}" if s.startswith("<") else f"p = {s}"


def compute() -> dict[str, str]:
    raw = load_all(with_9b=True)
    K = S.collect(raw)
    V: dict[str, str] = {}
    allv = raw[raw.load_valid.astype(bool)]
    main = allv[allv.power_condition.eq("ac_highpower")]
    sp = main[~main.interfered].copy()
    sp["mtp_on"] = sp.draft_total.fillna(0) > 0

    # ---------------------------------------------------------------- data volume
    V.update(n_total=f(len(raw), 0), n_excl=f(len(raw) - len(allv), 0), n_main=f(len(main), 0),
             n_speed=f(len(sp), 0), n_lowpower=f(int((allv.power_condition != "ac_highpower").sum()), 0),
             n_27=f(int(main.model.eq(M27).sum()), 0), n_9=f(int(main.model.eq(M9).sum()), 0),
             n_quality_items=f(int(len(K["q"])), 0))
    b6 = sum(len(open(p).read().splitlines()) for p in (S.RES / "bench6_cap.jsonl", S.M9_DIR / "bench6_cap.jsonl") if p.exists())
    V["n_bench6"] = f(b6, 0)

    # ---------------------------------------------------------------- speed
    s27, s9 = K["speed"][M27], K["speed"][M9]
    V.update(dec27=f(s27["decode_everyday"]), dec27p=f(s27["decode_plain"]), dec9=f(s9["decode_everyday"]),
             ceil27=f(S.BW / S.SIZE_GB[M27]), ceil9=f(S.BW / S.SIZE_GB[M9]),
             bw27=f(s27["decode_plain"] * S.SIZE_GB[M27], 0), bw9=f(s9["decode_plain"] * S.SIZE_GB[M9], 0),
             share27=pc(s27["bw_share"]), share9=pc(s9["bw_share"]),
             r_dec=f(s9["decode_everyday"] / s27["decode_everyday"]), r_dec_plain=f(s9["decode_plain"] / s27["decode_plain"]),
             r_size=f(S.SIZE_GB[M27] / S.SIZE_GB[M9]), size27=f(S.SIZE_GB[M27], 2), size9=f(S.SIZE_GB[M9], 2),
             pp27=f(s27["pp2048"], 0), pp9=f(s9["pp2048"], 0), r_pp=f(s9["pp2048"] / s27["pp2048"]))
    for m, k in ((M27, "27"), (M9, "9")):
        a, b, r2 = K["speed"][m]["ttft_fit"]
        pbs = K["speed"][m]["prefill_by_size"]
        V.update({f"tt_a{k}": f(a, 2), f"tt_v{k}": f(1 / b, 0), f"tt_r2{k}": f(r2, 4), f"tt14k{k}": f(K["speed"][m]["ttft_openclaw"], 0),
                  f"pp_min{k}": f(min(pbs.values()), 0), f"pp_max{k}": f(max(pbs.values()), 0),
                  f"tt1k{k}": f(1000 * b, 1)})
    V["tt14k27_min"] = f(s27["ttft_openclaw"] / 60, 1)

    # ---------------------------------------------------------------- memory (27B, mains)
    g = sp[sp.model.eq(M27) & (sp.completion_tokens >= 100) & sp.decode_tps.notna() & sp.pagein_mb_per_s.notna()].copy()
    r = stats.spearmanr(g.pagein_mb_per_s, g.decode_tps)
    V.update(rho_pagein=f(r.statistic, 2), p_rho_pagein=P(r.pvalue), n_rho=f(len(g), 0))
    m = g.assign(mtp=g.mtp_on.astype(int))[["decode_tps", "pagein_mb_per_s", "swap_mb_per_s", "mem_free_pct",
                                            "completion_tokens", "prompt_tokens", "block", "mtp"]].dropna()
    fe = smf.ols("decode_tps ~ pagein_mb_per_s + swap_mb_per_s + mem_free_pct + np.log(completion_tokens)"
                 " + np.log(prompt_tokens) + mtp + C(block)", data=m).fit(cov_type="HC3")
    V.update(fe_pagein=f(100 * fe.params["pagein_mb_per_s"], 2), fe_pagein_p=P(fe.pvalues["pagein_mb_per_s"]),
             fe_swap=f(100 * fe.params["swap_mb_per_s"], 2), fe_swap_p=P(fe.pvalues["swap_mb_per_s"]),
             fe_free_p=P(fe.pvalues["mem_free_pct"]), fe_mtp=f(fe.params["mtp"], 1), fe_r2=f(fe.rsquared, 2), fe_n=f(fe.nobs, 0),
             fe_blocks=f(m.block.nunique(), 0))
    mm = K["mmap"]["decode"]
    V.update(mmap27_a=f(mm[M27]["a"]), mmap27_b=f(mm[M27]["b"]), mmap27_chg=sg(mm[M27]["change"], 1), mmap27_p=P(mm[M27]["p"]),
             mmap9_chg=sg(mm[M9]["change"], 1), mmap9_p=P(mm[M9]["p"]))
    me = K["memory"]
    V.update(free_min27=f(me[M27]["free_min"], 0), free_med27=f(me[M27]["free_median"], 0), swap_max27=f(me[M27]["swap_max_gb"]),
             free_min9=f(me[M9]["free_min"], 0), free_med9=f(me[M9]["free_median"], 0), swap_max9=f(me[M9]["swap_max_gb"]),
             pagein_med27=f(me[M27]["pagein_median"]), pagein_med9=f(me[M9]["pagein_median"]))

    # ---------------------------------------------------------------- stability, heat
    rep = sp[sp.block.eq("decode_repeat")]
    cv = rep.groupby("model").decode_tps.apply(lambda x: 100 * x.std() / x.mean())
    V.update(cv27=f(cv[M27]), cv9=f(cv[M9]))
    h = K["heat"]
    for mdl, k in ((M27, "27"), (M9, "9")):
        V.update({f"heat_n{k}": f(h[mdl]["n"], 0), f"heat_first{k}": f(h[mdl]["first"]), f"heat_last{k}": f(h[mdl]["last"]),
                  f"heat_p{k}": P(h[mdl]["p"]), f"heat_slope{k}": f(h[mdl]["slope"], 3), f"tmax{k}": f(h[mdl]["gpu_temp_max"], 0),
                  f"thermal{k}": f(h[mdl]["thermal_warnings"], 0)})

    # ---------------------------------------------------------------- MTP, determinism, cache
    mt = K["mtp"]
    V.update(mtp_on=f(mt["decode"]["on"]), mtp_off=f(mt["decode"]["off"]), mtp_chg=sg(mt["decode"]["change"]),
             mtp_p=P(mt["decode"]["p"]), mtp_pp_chg=sg(mt["prefill"]["change"], 1), mtp_pp_p=P(mt["prefill"]["p"]),
             mtp_pp_on=f(mt["prefill"]["on"], 0), mtp_pp_off=f(mt["prefill"]["off"], 0))
    tu = mt["tune"]
    V.update(d1_tps=f(tu.loc["draft1", "tps"]), d1_acc=pc(tu.loc["draft1", "acc"]), d4_tps=f(tu.loc["draft4", "tps"]),
             d4_acc=pc(tu.loc["draft4", "acc"]), d2_tps=f(tu.loc["draft2", "tps"]), d3_tps=f(tu.loc["draft3", "tps"]),
             d4p_tps=f(tu.loc["draft4_p075", "tps"]), d4p_acc=pc(tu.loc["draft4_p075", "acc"]))
    pr = K["prefix"]
    V.update(pfx_tok=f(pr[M27]["tokens"], 0), pfx_cold27=f(pr[M27]["cold"]), pfx_id27=f(pr[M27]["identical"], 2),
             pfx_new27=f(pr[M27]["new_question"], 2), pfx_cold9=f(pr[M9]["cold"]), pfx_id9=f(pr[M9]["identical"], 2),
             pfx_new9=f(pr[M9]["new_question"], 2), pfx_x27=f(pr[M27]["cold"] / pr[M27]["new_question"], 0))

    # ---------------------------------------------------------------- settings
    def eff(key, mdl, kind="decode"):
        e = K[key][kind].get(mdl, {})
        return sg(e.get("change", float("nan")), 1), P(e.get("p", float("nan")))
    for key in ("kv", "batch", "load_path"):
        for mdl, k in ((M27, "27"), (M9, "9")):
            for kind in ("decode", "prefill"):
                c, p = eff(key, mdl, kind)
                V[f"{key}_{kind[:3]}{k}"], V[f"{key}_{kind[:3]}{k}_p"] = c, p
    c, p = eff("fa_off", M9)
    V.update(fa9=c, fa9_p=p)
    o = K["offload_vs_full"]
    V.update(off15_27=sg(o[M27]["gpu_ratio_0.85_change"]), off15_9=sg(o[M9]["gpu_ratio_0.85_change"]),
             kvcpu27=sg(o[M27]["kv_on_cpu_change"]), kvcpu9=sg(o[M9]["kv_on_cpu_change"]),
             off15_27_p=P(o[M27]["gpu_ratio_0.85_p"]), kvcpu9_p=P(o[M9]["kv_on_cpu_p"]))

    # ---------------------------------------------------------------- context, energy
    cx = K["ctx"]
    V.update(ctx27=f(cx[M27]["max_ok_k"], 0), ctxfail27=f(cx[M27]["first_fail_k"], 0), ctx9=f(cx[M9]["max_ok_k"], 0),
             long27=f(cx[M27]["long_tokens"] / 1000, 0), long27_min=f(cx[M27]["long_wall"] / 60), long27_tps=f(cx[M27]["long_tps"], 0),
             long9=f(cx[M9]["long_tokens"] / 1000, 0), long9_min=f(cx[M9]["long_wall"] / 60), long9_tps=f(cx[M9]["long_tps"], 0))
    en = K["energy"]
    j27, j27p, j9 = en.loc[("27B · MTP", "decode"), "sys_j"], en.loc[("27B · без MTP", "decode"), "sys_j"], en.loc[("9B", "decode"), "sys_j"]
    V.update(j27=f(j27, 2), j27p=f(j27p, 2), j9=f(j9, 2), r_j=f(j27 / j9), r_jp=f(j27p / j9),
             w27=f(en.loc[("27B · MTP", "decode"), "chip_w"], 0), w9=f(en.loc[("9B", "decode"), "chip_w"], 0),
             sw27=f(en.loc[("27B · MTP", "decode"), "sys_w"], 0), sw9=f(en.loc[("9B", "decode"), "sys_w"], 0),
             idle_w=f(en.xs("idle_loaded", level=1).sys_w.mean(), 0))

    # ---------------------------------------------------------------- quality
    qv = S.quality_view(K)
    keys = {"gsm_off": "gsm8k · thinking off", "gsm_on": "gsm8k · thinking on", "mgsm_en": "mgsm · en", "mgsm_ru": "mgsm · ru",
            "mmlu": "mmlu", "mmlu_ru": "mmlu_ru", "pro_off": "mmlu_pro · thinking off", "pro_on": "mmlu_pro · thinking on",
            "he": "humaneval", "ife": "ifeval_ru", "mt": "tools_multiturn", "st": "structured", "niah": "niah"}
    for k, st in keys.items():
        r = qv.loc[st]
        V.update({f"q_{k}_27": pc(r["27B"]), f"q_{k}_9": pc(r["9B"]), f"q_{k}_p": P(r["p"]), f"q_{k}_ph": P(r["p_holm"]),
                  f"q_{k}_n": f(r["пар"], 0), f"q_{k}_a": f(r["только 27B"], 0), f"q_{k}_b": f(r["только 9B"], 0)})
    V["q_nsets"] = f(len(qv), 0)
    V["q_min_holm"] = P(qv.p_holm.min())
    base = qv.loc[K["pairs"][~K["pairs"].index.str.contains("thinking on")].index]
    b27, b9 = int(base["только 27B"].sum()), int(base["только 9B"].sum())
    V.update(pool27=f(b27, 0), pool9=f(b9, 0), pool_p=P(stats.binomtest(min(b27, b9), b27 + b9, 0.5).pvalue),
             lead27=f(int((qv["27B"] > qv["9B"]).sum()), 0), lead9=f(int((qv["9B"] > qv["27B"]).sum()), 0))

    items = S.bound_items(K["items"], None)
    for mdl, k in ((M27, "27"), (M9, "9")):
        g = items[(items.model == mdl) & items.set.isin(["mgsm · en", "mgsm · ru"])]
        p = g.pivot_table(index="q", columns="lang", values="ok_b", aggfunc="first").dropna()
        a, b, pv = S.mcnemar(p.en, p.ru)
        V.update({f"ru_en{k}": pc(p.en.mean(), 1), f"ru_ru{k}": pc(p.ru.mean(), 1), f"ru_gap{k}": f(100 * (p.en.mean() - p.ru.mean())),
                  f"ru_p{k}": P(pv), f"ru_a{k}": f(a, 0), f"ru_b{k}": f(b, 0)})
        q = K["q"][K["q"].model == mdl]
        common = set(q[q.set.eq("mmlu")].subject) & set(q[q.set.eq("mmlu_ru")].subject)
        s = q[q.set.isin(["mmlu", "mmlu_ru"]) & q.subject.isin(common)]
        en_, ru_ = s[s.set.eq("mmlu")].auto_ok.mean(), s[s.set.eq("mmlu_ru")].auto_ok.mean()
        V.update({f"mm_en{k}": pc(en_), f"mm_ru{k}": pc(ru_), f"mm_p{k}": P(stats.fisher_exact(pd.crosstab(s.set, s.auto_ok.astype(bool))).pvalue)})
        for blk in ("gsm8k", "mmlu_pro"):
            on = items[(items.model == mdl) & (items.set == f"{blk} · thinking on")]
            off = items[(items.model == mdl) & (items.set == f"{blk} · thinking off") & items.q.isin(on.q)]
            pp = pd.merge(off[["q", "ok_b", "wall_big"]], on[["q", "ok_b", "wall_big"]], on="q", suffixes=("_off", "_on"))
            a, b, pv = S.mcnemar(pp.ok_b_off, pp.ok_b_on)
            t = "gsm" if blk == "gsm8k" else "pro"
            V.update({f"th_{t}_off{k}": pc(pp.ok_b_off.mean()), f"th_{t}_on{k}": pc(pp.ok_b_on.mean()), f"th_{t}_p{k}": P(pv),
                      f"th_{t}_toff{k}": f(pp.wall_big_off.median(), 0), f"th_{t}_ton{k}": f(pp.wall_big_on.median(), 0)})

    t = K["tools"]
    for mdl, k in ((M27, "27"), (M9, "9")):
        V.update({f"tl{k}": f"{t[mdl]['tools'][0]}/{t[mdl]['tools'][1]}", f"mt{k}": f"{t[mdl]['multiturn'][0]}/{t[mdl]['multiturn'][1]}",
                  f"js{k}": f"{t[mdl]['schema'][0]}/{t[mdl]['schema'][1]}", f"jf{k}": f"{t[mdl]['free'][0]}/{t[mdl]['free'][1]}"})
    lo, hi = wilson(*t[M9]["tools"])
    V["tl_lo"] = pc(lo)

    # ---------------------------------------------------------------- cap re-run
    cap = K["cap"]
    cut = cap[cap["обрезано при старом лимите"] > 0]
    V.update(cap_cut=f(int(cut["обрезано при старом лимите"].sum()), 0), cap_res=f(int(cut["перепрогнано"].sum()), 0),
             cap_unres=f(int(cut["не решено"].sum()), 0), cap_again=f(int(cut["обрезано и при большом"].sum()), 0))
    for (mn, st), r in cap.iterrows():
        k = {"gsm8k · thinking off": "gsm_off", "gsm8k · thinking on": "gsm_on", "mgsm · en": "mgsm_en", "mgsm · ru": "mgsm_ru",
             "mmlu_pro · thinking on": "pro_on", "humaneval": "he", "structured": "st"}[st] + ("_27" if mn == "27B" else "_9")
        V.update({f"cap_old_{k}": pc(r["старый лимит: точность"]), f"cap_lo_{k}": pc(r["нижняя граница"]),
                  f"cap_hi_{k}": pc(r["верхняя граница"]), f"cap_cut_{k}": f(r["обрезано при старом лимите"], 0)})

    w = K["waits"]
    for k, row in (("gsm", "gsm8k"), ("gsm_th", "gsm8k · thinking"), ("pro_th", "mmlu_pro · thinking"), ("he", "humaneval"),
                   ("tools", "tools"), ("ife", "ifeval_ru")):
        V.update({f"w_{k}27": f(w.loc[row, "27B"], 0 if w.loc[row, "27B"] >= 10 else 1),
                  f"w_{k}9": f(w.loc[row, "9B"], 0 if w.loc[row, "9B"] >= 10 else 1)})
    par = K["parallel"]
    V.update(par27=f(par[M27]["pair_total"]), par27s=f(par[M27]["single"]), par9=f(par[M9]["pair_total"]), par9s=f(par[M9]["single"]))

    # ---------------------------------------------------------------- power mode (27B, all conditions)
    P27 = allv[allv.model.eq(M27) & ~allv.interfered]
    dec = P27[P27.block.isin(["first_decode", "decode_repeat"]) & (P27.variant.isna() | P27.variant.eq("mtp_on"))]
    g = dec.groupby("power_condition").decode_tps
    for c, k in (("battery_lowpower", "lp"), ("ac_automatic", "auto"), ("ac_highpower", "hp")):
        V.update({f"pw_{k}": f(g.mean().get(c, np.nan)), f"pw_{k}_n": f(g.size().get(c, 0), 0)})
    lp, hp = dec[dec.power_condition.eq("battery_lowpower")].decode_tps, dec[dec.power_condition.eq("ac_highpower")].decode_tps
    V.update(pw_ratio=f(hp.mean() / lp.mean()), pw_p=P(stats.ttest_ind(hp, lp, equal_var=False).pvalue))
    pre = P27[(P27.prompt_tokens >= 1000) & P27.prefill_tps.notna() & P27.block.isin(["first_prefill", "prefill_sizes", "decode_length"])]
    gp = pre.groupby("power_condition").prefill_tps.mean()
    V.update(pw_pp_lp=f(gp.get("battery_lowpower", np.nan), 0), pw_pp_hp=f(gp.get("ac_highpower", np.nan), 0))
    ab = sp[sp["round"].notna() & sp.variant.notna() & sp.kind.eq("decode")]
    rp = []
    for _, s_ in ab.groupby(["model", "block"]):
        if s_["round"].nunique() == 2 and s_.variant.nunique() > 1:
            import statsmodels.api as sm
            rp.append(sm.stats.anova_lm(smf.ols("decode_tps ~ C(variant) + C(round)", data=s_).fit(), typ=2).loc["C(round)", "PR(>F)"])
    V.update(abba_n=f(len(rp), 0), abba_minp=f(min(rp), 2))
    lowp = allv[allv.power_condition.ne("ac_highpower")]
    V.update(lp_from=lowp.ts.min().strftime("%H:%M"), lp_to=lowp.ts.max().strftime("%H:%M"), lp_rows=f(len(lowp), 0))
    return V


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    for k, v in compute().items():
        print(f"{k:16s} {v}")
