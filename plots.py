#!/usr/bin/env python3
"""Static charts for the README. Same rows as analysis.ipynb: nb_helpers.load_all(), minus excluded/interfered rows.

Run:  uv run --with matplotlib --with pandas --with scipy python plots.py   (style comes from nb_helpers.py)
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

from nb_helpers import (BASE, COND_COLOR, COND_ORDER, COND_RU, GRID, INK, INK2, PAL, SURF, header,  # noqa: E402,F401
                        load_all, log_axis, num, save, style)

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "charts"

# Same palette, fonts and layout as analysis.ipynb (nb_helpers.style); categorical slots in fixed order.
C = PAL
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 14: 2.145, 19: 2.093, 29: 2.045}
style()


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def ci(xs: list[float]) -> tuple[float, float]:
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (xs[0] if xs else math.nan), 0.0
    t = T95.get(len(xs) - 1) or T95[max(k for k in T95 if k <= len(xs) - 1)]
    return st.mean(xs), t * st.stdev(xs) / math.sqrt(len(xs))


def finish(fig, ax, name: str, title: str, subtitle: str, legend: bool = False) -> None:
    header(fig, title, subtitle, legend=ax if legend else None)
    OUT.mkdir(parents=True, exist_ok=True)
    save(fig, OUT / f"{name}.png")
    print("wrote", OUT / f"{name}.png")


def dots_with_ci(ax, groups: list[tuple[str, list[float]]], colors: list[str] | None = None) -> None:
    """Horizontal, first group on top: every run as a dot, mean as a tick, 95% CI as a line (same look as
    nb_helpers.dots_ci; the CI here comes from this script's own t-table, ci())."""
    k = len(groups)
    for i, (label, xs) in enumerate(groups):
        y = k - 1 - i
        col = (colors or C)[i % len(colors or C)]
        xs = [x for x in xs if x is not None]
        jit = [((j * 7919) % 21 - 10) / 100 for j in range(len(xs))]  # deterministic jitter, ±0.1
        ax.scatter(xs, [y + d for d in jit], s=30, color=col, alpha=0.65, edgecolor=SURF, linewidth=1, zorder=3)
        m, h = ci(xs)
        ax.plot([m - h, m + h], [y, y], color=INK, linewidth=1.6, zorder=4, solid_capstyle="butt")
        ax.plot([m, m], [y - 0.22, y + 0.22], color=INK, linewidth=2.4, zorder=4, solid_capstyle="butt")
        ax.annotate(f"{m:.1f}  ·  n={len(xs)}", (m, y + 0.24), xytext=(0, 1), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_yticks(range(k), [g[0] for g in groups][::-1])
    ax.set_ylim(-0.55, k - 0.3)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelcolor=INK)


def main() -> None:
    # Same rows as the notebook: load_all() labels the power condition from pmset fields, and broken loads,
    # exclusions (results/exclusions.jsonl) and known interference windows are dropped.
    df = load_all()
    df = df[df.load_valid.astype(bool) & ~df.interfered]
    vals = lambda s, col: [float(x) for x in s[col].dropna()]  # noqa: E731
    present = [c for c in COND_ORDER if c in set(df.power_condition)]

    # 1. Power condition -> decode speed (same short task, MTP on)
    dec = df[((df.block == "decode_repeat") | ((df.block == "first_decode") & (df.variant == "mtp_on")))]
    groups = [(COND_RU[c], vals(dec[dec.power_condition == c], "decode_tps")) for c in present]
    groups = [g for g in groups if g[1]]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    dots_with_ci(ax, groups, [COND_COLOR[c] for c in present if vals(dec[dec.power_condition == c], "decode_tps")])
    ax.set_xlabel("генерация, токенов/с")
    finish(fig, ax, "01_power_mode", "Режим питания важнее всего остального",
           "Qwen3.8-27B UD-IQ4_XS, M4 Pro 24 ГБ, MTP вкл.; точка — прогон, черта — среднее, линия — 95% CI")

    # 2. Page-ins vs decode speed, MTP-on requests only (MTP alone moves speed by ~40%)
    g = df[(df.completion_tokens >= 100) & df.pagein_mb_per_s.notna() & df.decode_tps.notna()
           & df.draft_total.fillna(0).gt(0)]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for c in present:
        s = g[g.power_condition == c]
        if len(s):
            ax.scatter(s.pagein_mb_per_s, s.decode_tps, s=26, color=COND_COLOR[c], alpha=0.6, edgecolor=SURF,
                       linewidth=0.8, label=f"{COND_RU[c]} (n={len(s)})", zorder=2 if c == "ac_highpower" else 3)
    ax.set_xlabel("подкачка с диска во время запроса, МБ/с"); ax.set_ylabel("генерация, токенов/с")
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    finish(fig, ax, "02_pagein_vs_decode", "Подкачка с диска и скорость генерации",
           "запросы с MTP и ответом ≥ 100 токенов; внутри одного теста подкачка скорость не меняет (FINDINGS 10)",
           legend=True)

    # 3. Prefill speed vs prompt length, per power condition
    ps = df[df.block == "prefill_sizes"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for c in present:
        s = ps[ps.power_condition == c]
        if not len(s):
            continue
        by = s.groupby("target_tokens")
        xs = sorted(by.groups)
        ms = [ci(vals(by.get_group(x), "prefill_tps")) for x in xs]
        toks = [by.get_group(x).prompt_tokens.mean() for x in xs]
        ax.errorbar(toks, [m for m, _ in ms], yerr=[h for _, h in ms], color=COND_COLOR[c], linewidth=2, marker="o",
                    markersize=8, markeredgecolor=SURF, markeredgewidth=2, ecolor=INK, elinewidth=1.2, capsize=3,
                    label=COND_RU[c], zorder=3)
    log_axis(ax, "x", ticks=[256, 512, 1024, 2048, 4096, 8192, 16384, 32768], base=2)
    ax.set_xlabel("длина промпта, токенов (лог. шкала)"); ax.set_ylabel("обработка промпта, токенов/с")
    ax.set_ylim(bottom=0)
    finish(fig, ax, "03_prefill_vs_length", "Скорость чтения промпта", "среднее и 95% CI; ответ 8 токенов", legend=True)

    # 4/5. Load variants (SDK loads, 4 slots: compare within a block only), mains + high power
    vr = df[df.block.isin(["memory", "engine", "kv_quant", "batch", "ctx", "offload"]) & df.variant.notna()
            & (df.power_condition == "ac_highpower")]
    for kind, label, name in (("decode", "генерация, токенов/с", "04_variants_decode"),
                              ("prefill", "обработка промпта ~2k токенов, токенов/с", "05_variants_prefill")):
        s = vr[vr.kind == kind]
        col = "decode_tps" if kind == "decode" else "prefill_tps"
        items = sorted(((f"{b}: {v}", vals(x, col)) for (b, v), x in s.groupby(["block", "variant"])), key=lambda kv: kv[0])
        if not items:
            continue
        fig, ax = plt.subplots(figsize=(9, 0.5 * len(items) + 1.9))
        dots_with_ci(ax, items, [C[0]] * len(items))
        ax.set_xlabel(label)
        finish(fig, ax, name, "Варианты загрузки модели: " + ("генерация" if kind == "decode" else "промпт"),
               "сеть, высокая мощность; загрузка через SDK (4 слота) — сравнивать только внутри блока")

    # 6. MTP tuning
    mt = df[(df.block == "mtp_tune") & df.config.notna()]
    if len(mt):
        cfgs = list(dict.fromkeys(mt.config))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        w = 0.36
        for j, kind in enumerate(("prose", "code")):
            ms = [ci(vals(mt[(mt.config == c) & (mt.kind == kind)], "decode_tps")) for c in cfgs]
            ax.bar([i + (j - 0.5) * w for i in range(len(cfgs))], [m for m, _ in ms], width=w - 0.04,
                   yerr=[h for _, h in ms], color=C[j], error_kw=dict(ecolor=INK, elinewidth=1.2, capthick=1.2, capsize=3),
                   label="текст" if kind == "prose" else "код")
        off = vals(df[(df.block == "mtp_prefill") & (df.mtp == "off") & (df.kind == "decode")], "decode_tps")
        if off:
            ax.axhline(st.mean(off), color=INK2, linestyle="--", linewidth=1.2, zorder=1,
                       label=f"без MTP: {st.mean(off):.1f} ток/с")
        ax.set_xticks(range(len(cfgs)), cfgs); ax.set_ylabel("генерация, токенов/с"); ax.grid(axis="x", visible=False)
        finish(fig, ax, "06_mtp_tuning", "Настройка MTP: длина черновика и порог вероятности",
               "среднее и 95% CI, n = 4 на столбец (2 раунда ABBA × 2)", legend=True)

    # 7. Sustained load
    su = df[df.block == "sustained"].sort_values("ts")
    if len(su):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(range(1, len(su) + 1), su.decode_tps, color=C[0], linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURF, markeredgewidth=2)
        ax.set_xlabel("номер ответа подряд (по ~800 токенов)"); ax.set_ylabel("генерация, токенов/с")
        ax.set_ylim(0, su.decode_tps.max() * 1.15); ax.set_xlim(0.5, len(su) + 0.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1 if len(su) <= 20 else 5))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
        cond = ", ".join(sorted({COND_RU[c] for c in su.power_condition}))
        finish(fig, ax, "07_sustained", "20 длинных ответов подряд: падает ли скорость от нагрева",
               f"{cond}; предупреждение о перегреве: " + ("есть" if su.thermal_warning.fillna(False).astype(bool).any() else "нет"))

    # 8. Prefix reuse: n = 2 per point, so the range (min-max) is shown instead of a t-interval
    pr = df[(df.block == "prefix_reuse") & df.attempt.notna()]
    if len(pr):
        lens = sorted(pr.target_tokens.unique())
        names = {"cold": "первый раз", "identical": "тот же запрос", "new_question": "тот же промпт, новый вопрос"}
        fig, ax = plt.subplots(figsize=(9, 4.6))
        for j, a in enumerate(names):
            pts = [pr[(pr.target_tokens == L) & (pr.attempt == a)].ttft_s for L in lens]
            ms = [p.mean() for p in pts]
            ax.errorbar(lens, ms, yerr=[[m - p.min() for m, p in zip(ms, pts)], [p.max() - m for m, p in zip(ms, pts)]],
                        color=C[j], linewidth=2, marker="o", markersize=8, markeredgecolor=SURF, markeredgewidth=2,
                        ecolor=INK, elinewidth=1.2, capsize=3, label=names[a], zorder=3)
            below = a == "identical"
            for L, m in zip(lens, ms):
                ax.annotate(f"{m:.1f} с" if m >= 1 else f"{m:.2f} с", (L, m), xytext=(10, -8 if below else 6),
                            textcoords="offset points", ha="left", va="top" if below else "bottom", fontsize=9, color=INK2)
        log_axis(ax, "y", ticks=[0.1, 0.3, 1, 3, 10, 30, 100]); ax.set_ylim(0.05, 250)
        ax.set_xticks(lens, [f"~{num(L)}" for L in lens]); ax.set_xlim(min(lens) - 900, max(lens) + 1500)
        ax.set_xlabel("токенов в системном промпте"); ax.set_ylabel("время до первого токена, с (лог. шкала)")
        finish(fig, ax, "08_prefix_reuse", "Переиспользуется ли длинный системный промпт",
               "среднее и разброс (мин–макс, 2 повтора); кэш работает при совпадающем префиксе", legend=True)

    # 9. The identical first-pass script under each power condition it ran in
    fp = df[(df.block == "first_decode") & df.variant.isin(["mtp_on", "mtp_off"])]
    groups, cols = [], []
    for c in present:
        for v in ("mtp_on", "mtp_off"):
            xs = vals(fp[(fp.power_condition == c) & (fp.variant == v)], "decode_tps")
            if xs:
                groups.append((f"{COND_RU[c]} · {v.replace('_', ' ')}", xs)); cols.append(COND_COLOR[c])
    if len(groups) > 1:
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(groups) + 2))
        dots_with_ci(ax, groups, cols)
        ax.set_xlabel("генерация, токенов/с")
        finish(fig, ax, "09_first_pass_power_vs_mtp", "Один и тот же скрипт: режим питания и MTP",
               "точка — прогон, черта — среднее, линия — 95% CI")


if __name__ == "__main__":
    main()
