#!/usr/bin/env python3
"""README charts: (1) hero: speed of the same model under different power settings;
(2) model comparison: Qwen3.8-27B vs Qwen3.5-9B (speed, energy, accuracy on the same questions).

Reads every results/**.jsonl row of the default model (rows without "model" are qwen3.8-27b),
drops rows that overlap known background load (results/download_log.jsonl,
results/interference_log.jsonl), and draws decode and prefill speed per power condition,
in a light and a dark version for GitHub's <picture> tag.

Run:  uv run --with matplotlib --with pandas --with scipy python make_readme_charts.py
"""
from __future__ import annotations

import json
import math
import statistics as st
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "assets"
MODEL = "qwen3.8-27b"

COND = [("battery_lowpower", "Battery · Low Power Mode"),
        ("battery_highpower", "Battery · High Power"),
        ("ac_automatic", "Plugged in · Automatic"),
        ("ac_highpower", "Plugged in · High Power")]
THEMES = {
    "light": {"surf": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e6e6e6", "bar": "#257de0"},
    "dark": {"surf": "#0d1117", "ink": "#e6edf3", "ink2": "#9da7b3", "grid": "#30363d", "bar": "#338ced"},
}
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def rows() -> list[dict]:
    out = []
    for f in sorted(RES.rglob("*.jsonl")):
        if f.name in ("download_log.jsonl", "interference_log.jsonl") or "private" in f.parts:
            continue
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("model", MODEL) == MODEL and "ts" in r:
                    out.append(r)
    return out


def windows() -> list[tuple[datetime, datetime]]:
    wins = []
    for name in ("download_log.jsonl", "interference_log.jsonl"):
        f, start = RES / name, None
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            e = json.loads(line)
            if e["event"] == "start":
                start = datetime.fromisoformat(e["ts"])
            elif start and e["event"] in ("end", "stopped"):
                wins.append((start, datetime.fromisoformat(e["ts"])))
                start = None
    return wins


def cond(r: dict) -> str:
    if isinstance(r.get("power_condition"), str):
        return r["power_condition"]
    if r.get("power_ac") is None:
        return "battery_lowpower"  # rows logged before power fields existed were all battery + Low Power Mode
    hi = r.get("power_mode") == 2
    return ("ac_" if r["power_ac"] else "battery_") + ("highpower" if hi else ("automatic" if r["power_ac"] else "lowpower"))


def ci(xs: list[float]) -> tuple[float, float]:
    m = st.mean(xs)
    if len(xs) < 2:
        return m, 0.0
    t = T95.get(len(xs) - 1, 1.96)
    return m, t * st.stdev(xs) / math.sqrt(len(xs))


def main() -> None:
    wins = windows()
    data = [r for r in rows()
            if not any(a <= datetime.fromisoformat(r["ts"]) <= b for a, b in wins)]
    decode = {c: [r["decode_tps"] for r in data if cond(r) == c and r.get("decode_tps")
                  and (r.get("completion_tokens") or 0) >= 100 and r.get("draft_total")] for c, _ in COND}
    prefill = {c: [r["prefill_tps"] for r in data if cond(r) == c and r.get("prefill_tps")
                   and (r.get("prompt_tokens") or 0) >= 1000 and (r.get("completion_tokens") or 99) <= 16
                   and r["prefill_tps"] < 2000] for c, _ in COND}  # >2000 tok/s = served from prompt cache
    summary = {}
    OUT.mkdir(exist_ok=True)
    for theme, k in THEMES.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), facecolor=k["surf"])
        for ax, (title, groups) in zip(axes, (("Generation, tokens/s", decode),
                                              ("Prompt processing, tokens/s", prefill))):
            labels = [lab for c, lab in COND if groups[c]]
            vals = [ci(groups[c]) for c, _ in COND if groups[c]]
            ns = [len(groups[c]) for c, _ in COND if groups[c]]
            summary[title] = {lab: {"mean": round(m, 1), "ci95": round(h, 1), "n": n}
                              for lab, (m, h), n in zip(labels, vals, ns)}
            y = range(len(labels))[::-1]
            ax.set_facecolor(k["surf"])
            ax.barh(list(y), [m for m, _ in vals], height=0.42, color=k["bar"], zorder=2)
            ax.errorbar([m for m, _ in vals], list(y), xerr=[h for _, h in vals], fmt="none",
                        ecolor=k["ink2"], elinewidth=1.2, capsize=3, zorder=3)
            top = max(m + h for m, h in vals)
            for yi, (m, h), n in zip(y, vals, ns):
                ax.text(m + h + top * 0.02, yi, f"{m:.1f}  (n={n})", va="center", color=k["ink"], fontsize=10)
            ax.set_yticks(list(y), labels, color=k["ink"], fontsize=10)
            ax.set_xlim(0, top * 1.35)
            ax.set_title(title, loc="left", color=k["ink"], fontsize=12, fontweight="bold")
            ax.tick_params(axis="x", colors=k["ink2"], labelsize=9)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", color=k["grid"], linewidth=0.8)
            ax.set_axisbelow(True)
            for s in ax.spines.values():
                s.set_visible(False)
        fig.suptitle("Same Mac, same model, only the power setting changes",
                     x=0.01, ha="left", color=k["ink"], fontsize=14, fontweight="bold")
        fig.text(0.01, 0.88, "Qwen3.8-27B (GGUF UD-IQ4_XS) in LM Studio · MacBook Pro M4 Pro, 24 GB · default settings (MTP on, 32k context) · mean with 95% CI",
                 color=k["ink2"], fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(OUT / f"hero_power_{theme}.png", dpi=160, facecolor=k["surf"])
        plt.close(fig)
    (OUT / "hero_power.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


# ----------------------------------------------------------------------------- 27B vs 9B
SETS = [("gsm8k · thinking off", "GSM8K"), ("gsm8k · thinking on", "GSM8K · thinking"), ("mgsm · en", "MGSM English"),
        ("mgsm · ru", "MGSM Russian"), ("mmlu", "MMLU"), ("mmlu_ru", "MMLU (Russian)"),
        ("mmlu_pro · thinking off", "MMLU-Pro"), ("mmlu_pro · thinking on", "MMLU-Pro · thinking"), ("humaneval", "HumanEval"),
        ("ifeval_ru", "IFEval-style (Russian)"), ("tools_multiturn", "Multi-turn tool calls")]
M27, M9 = "qwen3.8-27b", "qwen3.5-9b"


def compare_data() -> dict:
    """Same filters as notebook section 16: plugged in + High Power, no interference, load verified by audit_loads.py."""
    import numpy as np
    from scipy import stats
    import nb_helpers as h
    d = h.load_all(with_9b=True)
    d = d[d.load_valid.astype(bool) & ~d.interfered & d.power_condition.eq("ac_highpower")].copy()
    # Speed and energy: bench5 "power" block, 600-token answers / 8k-token prompts, all three configs in one session.
    pw = d[d.block.eq("power")].copy()
    pw["cfg"] = np.where(pw.model.eq(M9), "9B", np.where(pw.mtp.eq("on"), "27B MTP", "27B"))
    per = np.where(pw.kind.eq("prefill"), pw.prompt_tokens, pw.completion_tokens)
    pw["j_tok"] = pw.sys_w * pw.wall_s / per
    out = {"decode_tps": {}, "prefill_tps": {}, "decode_j_tok": {}}
    for cfg in ("27B MTP", "27B", "9B"):
        g = pw[pw.cfg.eq(cfg)]
        out["decode_tps"][cfg] = ci(list(g[g.kind.eq("decode")].decode_tps))
        out["prefill_tps"][cfg] = ci(list(g[g.kind.eq("prefill")].prefill_tps))
        out["decode_j_tok"][cfg] = ci(list(g[g.kind.eq("decode")].j_tok))
    # Accuracy: the notebook's own table (nb_summary.quality_view, section 16.7): pairs of the same question, invalid
    # loads dropped; a subset switches to the large-cap re-run (bench6.py) only once every truncated answer was re-run.
    import nb_summary as S
    v = S.quality_view(S.collect(h.load_all(with_9b=True)))
    acc = []
    for st, label in SETS:
        if st in v.index:
            r = v.loc[st]
            acc.append({"set": label + (" · large cap" if r["лимит"] == "большой" else ""), "n": int(r["пар"]),
                        "27B": float(r["27B"]), "9B": float(r["9B"]), "p_mcnemar": float(r["p"]),
                        "p_holm": float(r["p_holm"]), "only_27B": int(r["только 27B"]), "only_9B": int(r["только 9B"])})
    base = v[~v.index.str.contains("thinking on")]
    b, c = int(base["только 27B"].sum()), int(base["только 9B"].sum())
    out["pooled_no_thinking"] = {"subsets": len(base), "only_27B": b, "only_9B": c,
                                 "p_mcnemar": float(stats.binomtest(min(b, c), b + c, 0.5).pvalue),
                                 "ahead_27B": int((v["27B"] > v["9B"]).sum()), "of": len(v)}
    out["accuracy"] = acc
    return out


def compare_chart() -> None:
    data = compare_data()
    c27, c9 = "#257de0", "#00b894"  # blue/aqua: validated pair (notebook palette, CVD ΔE ≥ 10)
    for theme, k in THEMES.items():
        c27t = k["bar"]
        fig = plt.figure(figsize=(12, 7.8), facecolor=k["surf"])
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.9], hspace=0.55, wspace=0.55)
        cfgs = [("27B MTP", "27B · MTP on", c27t, None), ("27B", "27B · MTP off", c27t, "////"), ("9B", "9B", c9, None)]
        for col, (key, title, fmt) in enumerate((("decode_tps", "Generation, tokens/s", "{:.1f}"),
                                                 ("prefill_tps", "Prompt processing, tokens/s", "{:.0f}"),
                                                 ("decode_j_tok", "Energy per generated token, J", "{:.1f}"))):
            ax = fig.add_subplot(gs[0, col], facecolor=k["surf"])
            y = list(range(len(cfgs)))[::-1]
            vals = [data[key][c] for c, *_ in cfgs]
            for yi, (m, hw), (_, lab, color, hatch) in zip(y, vals, cfgs):
                ax.barh(yi, m, height=0.5, color=k["surf"] if hatch else color, edgecolor=color, hatch=hatch,
                        linewidth=1.2, zorder=2)
                ax.errorbar(m, yi, xerr=hw, fmt="none", ecolor=k["ink2"], elinewidth=1.1, capsize=2.5, zorder=3)
            top = max(m + hw for m, hw in vals)
            for yi, (m, hw) in zip(y, vals):
                ax.text(m + hw + top * 0.03, yi, fmt.format(m), va="center", color=k["ink"], fontsize=10)
            ax.set_yticks(y, [lab for _, lab, *_ in cfgs], color=k["ink"], fontsize=10)
            ax.set_xlim(0, top * 1.3)
            ax.set_title(title, loc="left", color=k["ink"], fontsize=11, fontweight="bold")
            ax.tick_params(axis="x", colors=k["ink2"], labelsize=8.5); ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", color=k["grid"], linewidth=0.8); ax.set_axisbelow(True)
            for sp in ax.spines.values():
                sp.set_visible(False)
        ax = fig.add_subplot(gs[1, :], facecolor=k["surf"])
        acc = data["accuracy"]
        y = list(range(len(acc)))[::-1]
        for yi, a in zip(y, acc):
            ax.plot([a["9B"], a["27B"]], [yi, yi], color=k["grid"], linewidth=3, zorder=1, solid_capstyle="round")
            ax.scatter([a["27B"]], [yi], s=70, color=c27t, edgecolor=k["surf"], linewidth=1.5, zorder=3,
                       label="Qwen3.8-27B" if yi == y[0] else None)
            ax.scatter([a["9B"]], [yi], s=70, color=c9, edgecolor=k["surf"], linewidth=1.5, zorder=3,
                       label="Qwen3.5-9B" if yi == y[0] else None)
            sig = a["p_mcnemar"] < 0.05
            ax.annotate(f"{a['27B']:.0%} vs {a['9B']:.0%}   p = {a['p_mcnemar']:.2g}   n = {a['n']}", xy=(1, yi),
                        xycoords=("axes fraction", "data"), xytext=(10, 0), textcoords="offset points", va="center",
                        fontsize=9.5, color=k["ink"] if sig else k["ink2"], fontweight="bold" if sig else "normal")
        ax.set_yticks(y, [a["set"].replace(" · large cap", "") for a in acc], color=k["ink"], fontsize=10)
        ax.set_xlim(0.3, 1.02)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_title("Accuracy on the same questions · bold: paired McNemar p < 0.05", loc="left",
                     color=k["ink"], fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", colors=k["ink2"], labelsize=8.5); ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=k["grid"], linewidth=0.8); ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
        leg = ax.legend(loc="lower left", frameon=False, fontsize=10, ncol=2, bbox_to_anchor=(0, 1.06))
        for t in leg.get_texts():
            t.set_color(k["ink"])
        fig.suptitle("Qwen3.8-27B vs Qwen3.5-9B on a 24 GB M4 Pro", x=0.01, ha="left", color=k["ink"],
                     fontsize=14, fontweight="bold")
        fig.text(0.01, 0.925, "Top: 600-token answers and 8k-token prompts, same session, plugged in, n=3 each, mean with 95% CI · "
                 "energy = whole Mac (macmon system watts)", color=k["ink2"], fontsize=9.5)
        fig.text(0.01, 0.02, "Bottom: answers that hit the original token cap were re-run with a 8k/16k cap; an answer still "
                 "unresolved after 3 tries counts as wrong. No single subset survives Holm correction.",
                 color=k["ink2"], fontsize=9)
        fig.subplots_adjust(left=0.19, right=0.78, top=0.85, bottom=0.09)
        fig.savefig(OUT / f"models_{theme}.png", dpi=160, facecolor=k["surf"])
        plt.close(fig)
    (OUT / "models.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
    print(json.dumps(data, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
    compare_chart()
