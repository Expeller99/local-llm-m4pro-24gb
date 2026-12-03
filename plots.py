#!/usr/bin/env python3
"""Charts for the report. Reads results/*.jsonl (AC run) plus the archived battery runs.

Run:  uv run --with matplotlib python plots.py
Writes PNGs to results/charts/. Every chart has a matching table in results/summary.md.
"""
from __future__ import annotations

import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "charts"

# Categorical slots in fixed order (reference palette, light mode); text inks; surface.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 14: 2.145, 19: 2.093, 29: 2.045}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 160,
})


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def ci(xs: list[float]) -> tuple[float, float]:
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (xs[0] if xs else math.nan), 0.0
    t = T95.get(len(xs) - 1) or T95[max(k for k in T95 if k <= len(xs) - 1)]
    return st.mean(xs), t * st.stdev(xs) / math.sqrt(len(xs))


def finish(fig, ax, name: str, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color=INK2)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def dots_with_ci(ax, groups: list[tuple[str, list[float]]], color_idx: list[int] | None = None) -> None:
    """Horizontal: every run as a dot, mean as a thick tick, 95% CI as a line."""
    for y, (label, xs) in enumerate(groups):
        col = C[(color_idx or list(range(len(groups))))[y] % len(C)]
        xs = [x for x in xs if x is not None]
        ax.scatter(xs, [y] * len(xs), s=36, color=col, alpha=0.55, edgecolor=SURF, linewidth=1.5, zorder=3)
        m, h = ci(xs)
        ax.plot([m - h, m + h], [y, y], color=INK, linewidth=2, zorder=4)
        ax.plot([m, m], [y - 0.22, y + 0.22], color=INK, linewidth=2.5, zorder=4)
        ax.text(m, y + 0.3, f"{m:.1f}  (n={len(xs)})", ha="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(-0.6, len(groups) - 0.4)
    ax.grid(axis="y", visible=False)


def main() -> None:
    ac = load(RES / "bench2.jsonl")
    for r in ac:
        r.setdefault("power_condition", "ac_automatic")
    switch = load(RES / "power_switch" / "bench2.jsonl")
    first_batt = load(RES / "battery_lowpower" / "runs.jsonl")
    first_ac = load(RES / "runs.jsonl")
    allrows = ac + switch

    # 1. Power condition -> decode speed (same short task, MTP on)
    groups = []
    batt_lp = [r["decode_tps"] for r in first_batt if r["phase"] == "decode" and r.get("variant") == "mtp_on"]
    batt_lp += [r["decode_tps"] for r in switch if r["power_condition"] == "battery_lowpower" and r["block"] == "decode_repeat"]
    groups.append(("Батарея, энергосбережение", batt_lp))
    groups.append(("Батарея, высокая мощность", [r["decode_tps"] for r in switch if r["power_condition"] == "battery_highpower"]))
    groups.append(("Сеть, авто", [r["decode_tps"] for r in ac if r["block"] == "decode_repeat"]))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    dots_with_ci(ax, groups)
    ax.set_xlabel("генерация, токенов/с")
    finish(fig, ax, "01_power_mode", "Режим питания важнее всего остального",
           "Qwen3.8-27B UD-IQ4_XS, M4 Pro 24 ГБ, MTP вкл. Точка — прогон, черта — среднее, линия — 95% CI")

    # 2. Page-ins during a request vs decode speed
    fig, ax = plt.subplots(figsize=(9, 5))
    conds = [("battery_lowpower", "Батарея, энергосбережение"), ("battery_highpower", "Батарея, высокая мощность"),
             ("ac_automatic", "Сеть, авто")]
    for i, (c, label) in enumerate(conds):
        rs = [r for r in allrows if r["power_condition"] == c and r.get("pagein_mb_per_s") is not None
              and (r.get("completion_tokens") or 0) >= 100 and r["block"] in ("decode_repeat", "decode_length", "sustained", "quality", "mtp_tune")]
        ax.scatter([r["pagein_mb_per_s"] for r in rs], [r["decode_tps"] for r in rs], s=40, color=C[i], alpha=0.7,
                   edgecolor=SURF, linewidth=1.5, label=f"{label} (n={len(rs)})")
    ax.set_xlabel("подкачка с диска во время запроса, МБ/с")
    ax.set_ylabel("генерация, токенов/с")
    ax.legend(loc="upper right")
    finish(fig, ax, "02_pagein_vs_decode", "Чем больше Mac подкачивает с диска, тем медленнее генерация",
           "Каждая точка — один запрос с ответом ≥ 100 токенов")

    # 3. Prefill speed vs prompt length (AC run)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    rs = [r for r in ac if r["block"] == "prefill_sizes"]
    g = defaultdict(list)
    for r in rs:
        g[r["target_tokens"]].append(r)
    xs = sorted(g)
    if xs:
        ms = [ci([r["prefill_tps"] for r in g[x]]) for x in xs]
        toks = [st.mean([r["prompt_tokens"] for r in g[x]]) for x in xs]
        ax.errorbar(toks, [m for m, _ in ms], yerr=[h for _, h in ms], color=C[0], linewidth=2, marker="o",
                    markersize=8, markeredgecolor=SURF, markeredgewidth=2, capsize=4, label="Сеть, авто")
    bl = [r for r in first_batt if r["phase"] == "prefill"]
    if bl:
        gb = defaultdict(list)
        for r in bl:
            gb[r["target_chars"]].append(r)
        ax.plot([st.mean([r["prompt_tokens"] for r in v]) for _, v in sorted(gb.items())],
                [st.mean([r["prefill_tps"] for r in v]) for _, v in sorted(gb.items())],
                color=C[1], linewidth=2, marker="o", markersize=8, markeredgecolor=SURF, markeredgewidth=2,
                label="Батарея, энергосбережение (1-й прогон)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("длина промпта, токенов (лог. шкала)")
    ax.set_ylabel("обработка промпта, токенов/с")
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right")
    finish(fig, ax, "03_prefill_vs_length", "Скорость чтения промпта", "Среднее и 95% CI; ответ 8 токенов")

    # 4/5. Load variants: decode and prefill (two charts, never one dual-axis chart)
    vr = [r for r in allrows if r["block"] in ("memory", "engine", "kv_quant", "batch", "ctx", "offload")
          and r["power_condition"] == "ac_automatic"]
    for kind, label, name in (("decode", "генерация, токенов/с", "04_variants_decode"),
                              ("prefill", "обработка промпта ~2k токенов, токенов/с", "05_variants_prefill")):
        g = defaultdict(list)
        for r in vr:
            if r.get("kind") == kind:
                g[f"{r['block']}: {r['variant']}"].append(r["decode_tps"] if kind == "decode" else r.get("prefill_tps"))
        if not g:
            continue
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(g) + 1.8))
        dots_with_ci(ax, sorted(g.items(), key=lambda kv: kv[0]), [0] * len(g))
        ax.set_xlabel(label)
        finish(fig, ax, name, "Варианты загрузки модели: " + ("генерация" if kind == "decode" else "промпт"),
               "Сеть, авто. Точка — прогон, черта — среднее, линия — 95% CI")

    # 6. MTP tuning
    mt = [r for r in ac if r["block"] == "mtp_tune"]
    if mt:
        cfgs = list(dict.fromkeys(r["config"] for r in mt))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        w = 0.36
        for j, kind in enumerate(("prose", "code")):
            ms = [ci([r["decode_tps"] for r in mt if r["config"] == c and r["kind"] == kind]) for c in cfgs]
            ax.bar([i + (j - 0.5) * w for i in range(len(cfgs))], [m for m, _ in ms], width=w - 0.04,
                   yerr=[h for _, h in ms], color=C[j], capsize=3, label="текст" if kind == "prose" else "код")
        off = [r["decode_tps"] for r in ac if r["block"] == "mtp_prefill" and r["mtp"] == "off" and r.get("kind") == "decode"]
        if off:
            ax.axhline(st.mean(off), color=INK2, linestyle="--", linewidth=1.5)
            ax.text(len(cfgs) - 0.5, st.mean(off), " без MTP", va="bottom", ha="right", color=INK2, fontsize=9)
        ax.set_xticks(range(len(cfgs)), cfgs)
        ax.set_ylabel("генерация, токенов/с")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left")
        finish(fig, ax, "06_mtp_tuning", "Настройка MTP: длина черновика и порог вероятности", "Среднее и 95% CI, n=3 на столбец")

    # 7. Sustained load
    su = [r for r in ac if r["block"] == "sustained"]
    if su:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot([r["i"] + 1 for r in su], [r["decode_tps"] for r in su], color=C[0], linewidth=2, marker="o",
                markersize=8, markeredgecolor=SURF, markeredgewidth=2)
        ax.set_xlabel("номер ответа подряд (по ~800 токенов)")
        ax.set_ylabel("генерация, токенов/с")
        ax.set_ylim(bottom=0)
        finish(fig, ax, "07_sustained", "20 длинных ответов подряд: падает ли скорость от нагрева",
               "Сеть, авто; thermal warning: " + ("есть" if any(r.get("thermal_warning") for r in su) else "нет"))

    # 8. Prefix reuse
    pr = [r for r in ac if r["block"] == "prefix_reuse"]
    if pr:
        lens = sorted({r["target_tokens"] for r in pr})
        atts = ["cold", "identical", "new_question"]
        names = {"cold": "первый раз", "identical": "тот же запрос", "new_question": "тот же промпт, новый вопрос"}
        fig, ax = plt.subplots(figsize=(9, 4.5))
        w = 0.27
        for j, a in enumerate(atts):
            ms = [ci([r["ttft_s"] for r in pr if r["target_tokens"] == L and r["attempt"] == a]) for L in lens]
            ax.bar([i + (j - 1) * w for i in range(len(lens))], [m for m, _ in ms], width=w - 0.03,
                   yerr=[h for _, h in ms], color=C[j], capsize=3, label=names[a])
        ax.set_xticks(range(len(lens)), [f"~{L} токенов" for L in lens])
        ax.set_ylabel("время до первого токена, с")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left")
        finish(fig, ax, "08_prefix_reuse", "Переиспользуется ли длинный системный промпт",
               "Гибридная архитектура: кэш работает только при совпадающем префиксе и наличии чекпоинта")

    # 9. Battery vs AC on the identical first-pass script
    if first_ac and first_batt:
        groups = []
        for label, rows in (("Батарея, энергосбережение", first_batt), ("Сеть, авто", first_ac)):
            for v in ("mtp_on", "mtp_off"):
                groups.append((f"{label} · {v.replace('_', ' ')}",
                               [r["decode_tps"] for r in rows if r["phase"] == "decode" and r.get("variant") == v]))
        fig, ax = plt.subplots(figsize=(9, 4.2))
        dots_with_ci(ax, groups, [0, 0, 2, 2])
        ax.set_xlabel("генерация, токенов/с")
        finish(fig, ax, "09_first_pass_battery_vs_ac", "Один и тот же скрипт: батарея против сети, MTP вкл/выкл",
               "Точка — прогон, черта — среднее, линия — 95% CI")


if __name__ == "__main__":
    main()
