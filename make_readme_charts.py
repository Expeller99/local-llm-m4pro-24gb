#!/usr/bin/env python3
"""Hero charts for the README: speed of the same model under different power settings.

Reads every results/**.jsonl row of the default model (rows without "model" are qwen3.8-27b),
drops rows that overlap known background load (results/download_log.jsonl,
results/interference_log.jsonl), and draws decode and prefill speed per power condition,
in a light and a dark version for GitHub's <picture> tag.

Run:  uv run --with matplotlib python make_readme_charts.py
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


if __name__ == "__main__":
    main()
