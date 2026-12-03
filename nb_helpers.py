"""Loading, statistics and chart style for analysis.ipynb."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RES = HERE / "results"

# Reference categorical palette (fixed order, light mode) and text inks.
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
COND_ORDER = ["battery_lowpower", "battery_highpower", "ac_automatic", "ac_highpower"]
COND_RU = {"battery_lowpower": "Батарея · энергосбережение", "battery_highpower": "Батарея · высокая мощность",
           "ac_automatic": "Сеть · авто", "ac_highpower": "Сеть · высокая мощность"}
COND_COLOR = {c: PAL[i] for i, c in enumerate(COND_ORDER)}


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 11, "figure.figsize": (9, 4.5),
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110,
        "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 13,
    })


# ----------------------------------------------------------------------------- loading
def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def _cond(r: dict) -> str:
    pc = r.get("power_condition")
    if isinstance(pc, str):
        return pc
    ac = r.get("power_ac")
    if ac is None or (isinstance(ac, float) and math.isnan(ac)):
        return "battery_lowpower"  # rows written before power logging existed were all on battery + Low Power Mode
    if r["power_ac"]:
        return "ac_highpower" if r.get("power_mode") == 2 else "ac_automatic"
    return "battery_highpower" if r.get("power_mode") == 2 else "battery_lowpower"


def interference_windows() -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Periods with known background load: the 9B download and our own analysis runs during benchmarks."""
    wins = []
    for name in ("download_log.jsonl", "interference_log.jsonl"):
        start = None
        for e in _read(RES / name):
            if e["event"] == "start":
                start = pd.Timestamp(e["ts"])
            elif start is not None and e["event"] in ("end", "stopped"):
                wins.append((start, pd.Timestamp(e["ts"]), e.get("what", name)))
                start = None
    return wins


def load_all() -> pd.DataFrame:
    """Every request from every run in one table. `source` says which script/run it came from."""
    parts = []
    for path, source in ((RES / "battery_lowpower" / "runs.jsonl", "first_pass"),
                         (RES / "runs.jsonl", "first_pass"),
                         (RES / "power_switch" / "bench2.jsonl", "bench2"),
                         (RES / "bench2.jsonl", "bench2"),
                         (RES / "bench4.jsonl", "bench4")):
        rows = _read(path)
        for r in rows:
            r["source"] = source
            r["file"] = str(path.relative_to(HERE))
            if source == "first_pass":
                r["block"] = "first_" + r.pop("phase")
        parts += rows
    df = pd.DataFrame(parts)
    # Columns some blocks never write; present everywhere so later cells can filter without KeyErrors.
    for col in ("variant", "kind", "auto_ok", "mtp", "thinking", "target_tokens", "attempt", "config", "task", "case",
                "expected", "names", "subject", "depth", "output_md5", "thermal_warning", "i", "max_tokens", "ok",
                "ok_json", "draft_total", "draft_accepted", "pagein_mb_per_s", "swap_mb_per_s", "gpu_util_mean",
                "power_ac", "power_mode", "test", "q", "load_s", "server_footprint_gb", "server_mapped_file_gb"):
        if col not in df:
            df[col] = np.nan
    df["ts"] = pd.to_datetime(df["ts"])
    df["power_condition"] = [_cond(r) for r in df.to_dict("records")]
    # A request is "interfered" if it ended inside a window or the window began while it was running.
    started = df["ts"] - pd.to_timedelta(df["wall_s"].fillna(0), unit="s")
    df["interfered"] = False
    for a, b, _ in interference_windows():
        df["interfered"] |= (df["ts"] >= a) & (started <= b)
    if {"draft_total", "draft_accepted"} <= set(df):
        df["mtp_accept"] = df["draft_accepted"] / df["draft_total"].replace(0, np.nan)
    df["gen_tokens_per_wall_s"] = df["completion_tokens"] / df["wall_s"]
    return df


# ----------------------------------------------------------------------------- statistics
def ci_mean(x, level: float = 0.95) -> tuple[float, float, float]:
    x = pd.Series(x).dropna().astype(float)
    if len(x) < 2:
        m = x.mean() if len(x) else math.nan
        return m, math.nan, math.nan
    m, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
    h = stats.t.ppf((1 + level) / 2, len(x) - 1) * se
    return m, m - h, m + h


def describe(df: pd.DataFrame, by, col: str) -> pd.DataFrame:
    """n, mean, sd, 95% CI (t), median, IQR, min, max, coefficient of variation."""
    def f(x):
        x = x.dropna()
        m, lo, hi = ci_mean(x)
        return pd.Series({"n": len(x), "mean": m, "sd": x.std(ddof=1) if len(x) > 1 else math.nan,
                          "ci95_lo": lo, "ci95_hi": hi, "median": x.median(),
                          "q1": x.quantile(.25), "q3": x.quantile(.75), "min": x.min(), "max": x.max(),
                          "cv_%": 100 * x.std(ddof=1) / m if len(x) > 1 and m else math.nan})
    return df.groupby(by)[col].apply(f).unstack().round(3)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def rate_table(df: pd.DataFrame, by, col: str = "auto_ok") -> pd.DataFrame:
    def f(x):
        x = x.dropna().astype(bool)
        lo, hi = wilson(int(x.sum()), len(x))
        return pd.Series({"n": len(x), "correct": int(x.sum()), "rate": x.mean(), "wilson_lo": lo, "wilson_hi": hi})
    return df.groupby(by)[col].apply(f).unstack().round(3)


def cohens_d(a, b) -> float:
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    s = math.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / s if s else math.nan


def bootstrap_diff(a, b, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Difference of means a-b with a 95% percentile bootstrap CI."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(pd.Series(a).dropna()), np.asarray(pd.Series(b).dropna())
    diffs = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return a.mean() - b.mean(), *np.percentile(diffs, [2.5, 97.5])


def compare(a, b, label_a: str, label_b: str) -> pd.Series:
    """Two independent groups: Welch t, Mann-Whitney U, Cohen's d, bootstrap CI of the difference."""
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    t = stats.ttest_ind(a, b, equal_var=False)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    d, lo, hi = bootstrap_diff(a, b)
    return pd.Series({"A": label_a, "B": label_b, "n_A": len(a), "n_B": len(b), "mean_A": a.mean(), "mean_B": b.mean(),
                      "diff_A-B": d, "diff_ci95_lo": lo, "diff_ci95_hi": hi, "ratio_A/B": a.mean() / b.mean(),
                      "welch_t": t.statistic, "welch_p": t.pvalue, "mannwhitney_p": u.pvalue,
                      "cohens_d": cohens_d(a, b)}).round(4)


def holm(pvals: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values (many hypotheses are tested in this notebook)."""
    order = pvals.sort_values().index
    m, adj, running = len(pvals), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return pd.Series(adj)[pvals.index]


# ----------------------------------------------------------------------------- plotting
def subtitle(ax, text: str) -> None:
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=10, color=INK2)


def dots_ci(ax, groups: list[tuple[str, pd.Series]], colors: list[str] | None = None, fmt: str = "{:.1f}") -> None:
    """Horizontal strip: each run a dot, mean a tick, 95% CI a line."""
    for y, (label, xs) in enumerate(groups):
        xs = pd.Series(xs).dropna()
        col = (colors or PAL)[y % len(colors or PAL)]
        jitter = np.random.default_rng(y).uniform(-0.12, 0.12, len(xs))
        ax.scatter(xs, y + jitter, s=34, color=col, alpha=0.6, edgecolor=SURF, linewidth=1.5, zorder=3)
        m, lo, hi = ci_mean(xs)
        if not math.isnan(lo):
            ax.plot([lo, hi], [y, y], color=INK, linewidth=2, zorder=4)
        ax.plot([m, m], [y - 0.25, y + 0.25], color=INK, linewidth=2.5, zorder=4)
        ax.annotate(f"{fmt.format(m)} (n={len(xs)})", (m, y + 0.3), ha="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(-0.6, len(groups) - 0.3)
    ax.grid(axis="y", visible=False)


def rate_bars(ax, tab: pd.DataFrame, color: str = PAL[0]) -> None:
    """Horizontal bars of a rate with Wilson CI whiskers; tab from rate_table()."""
    y = np.arange(len(tab))
    ax.barh(y, tab["rate"], color=color, height=0.6)
    ax.errorbar(tab["rate"], y, xerr=[tab["rate"] - tab["wilson_lo"], tab["wilson_hi"] - tab["rate"]],
                fmt="none", ecolor=INK, capsize=3, linewidth=1.5)
    for i, (r, n, k) in enumerate(zip(tab["rate"], tab["n"], tab["correct"])):
        ax.text(min(r + 0.02, 0.9), i, f"{k:.0f}/{n:.0f}", va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, [str(i) for i in tab.index])
    ax.set_xlim(0, 1.05)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
