"""Loading, statistics and chart style for analysis.ipynb."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
import matplotlib.axes
import matplotlib.container
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parents[1]  # repository root (this module lives in analysis/)
RES = HERE / "results"

# Reference categorical palette (fixed order, light mode; validated with the dataviz validate_palette.js:
# adjacent CVD ΔE ≥ 11.8, normal-vision ΔE ≥ 20.5). Series take slots in this order, never cycled.
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Text inks, hairline grid, baseline/axis, chart surface.
INK, INK2, GRID, BASE, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
COND_ORDER = ["battery_lowpower", "battery_highpower", "ac_automatic", "ac_highpower"]
COND_RU = {"battery_lowpower": "Батарея · энергосбережение", "battery_highpower": "Батарея · высокая мощность",
           "ac_automatic": "Сеть · авто", "ac_highpower": "Сеть · высокая мощность"}
# Power conditions share scatter plots, so all four must be distinct from each other, not just from neighbours:
# blue/aqua/yellow/red is a subset of PAL that passes the validator with --pairs all (CVD ΔE ≥ 10.2, normal ≥ 21.8).
# The main condition (mains, high power) takes slot 1.
COND_COLOR = {"ac_highpower": PAL[0], "ac_automatic": PAL[2], "battery_highpower": PAL[3], "battery_lowpower": PAL[7]}
FONT = ["Arial", "DejaVu Sans"]  # per-glyph fallback: ✓ ✗ ≥ come from DejaVu Sans if missing


def style() -> None:
    plt.rcParams.update({
        "font.family": FONT,  # a list of families enables per-glyph fallback
        "font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "axes.labelsize": 10.5, "axes.labelpad": 6,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "xtick.major.pad": 6, "ytick.major.pad": 6,
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "figure.figsize": (9, 4.2),
        "figure.dpi": 120, "savefig.dpi": 200,
        "axes.edgecolor": BASE, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 13,
        "axes.titlecolor": INK, "axes.titlepad": 22,
        "legend.frameon": False, "legend.fontsize": 10, "legend.handlelength": 1.8, "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.6, "legend.borderaxespad": 0.3, "legend.labelcolor": INK,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "lines.markersize": 7, "scatter.edgecolors": SURF, "errorbar.capsize": 3,
        "axes.unicode_minus": True, "axes.formatter.use_locale": False,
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


M9_DIR = RES / "qwen3.5-9b"  # legacy folder of the paper's second model (kept for old imports)


def _exclusions(keys: list[str], mode: str) -> list[dict]:
    """Known-broken runs: results/exclusions.jsonl (an entry without 'model' applies to every model) plus an
    exclusions.jsonl in a model's own suite folder (applies to that model)."""
    import models as MD
    out = list(_read(RES / "exclusions.jsonl"))
    for k in keys:
        for d in MD.selection(k, mode)[0]:
            if d != RES:
                out += [{**e, "model": k} for e in _read(d / "exclusions.jsonl")]
    return out


def load_all(with_9b: bool = False, models: list[str] | str | None = None, mode: str = "paper") -> pd.DataFrame:
    """Every request from every run in one table. `source` says which script/run it came from.

    models: list of registry keys, or "all" (every model with data). Default: the paper's larger model only;
    with_9b=True: both models of the paper. mode="paper" reads only the paper's rows; mode="latest" takes each
    model's last finished suite run if it has one (see analysis/models.py)."""
    import models as MD
    if models is None:
        keys = MD.paper_keys() if with_9b else MD.paper_keys()[:1]
    elif models == "all":
        keys = MD.with_data(mode)
    else:
        keys = list(models)
    parts = []
    # Model by model, file by file: the order rows were always read in (drop_duplicates keeps the first row).
    for k in keys:
        for fname in MD.DATA_FILES:
            rows = MD.read_rows(k, fname, mode)
            for r in rows:
                path = r.pop("_path")
                r["source"] = MD.SOURCE[fname]
                r["file"] = str(path.relative_to(HERE)) if HERE in path.parents else str(path)
                if r["source"] == "first_pass":
                    r["block"] = "first_" + r.pop("phase")
            parts += rows
    df = pd.DataFrame(parts)
    df.attrs["models"], df.attrs["mode"] = keys, mode
    # Columns some blocks never write; present everywhere so later cells can filter without KeyErrors.
    for col in ("variant", "kind", "auto_ok", "mtp", "thinking", "target_tokens", "attempt", "config", "task", "case",
                "expected", "names", "subject", "depth", "output_md5", "thermal_warning", "i", "max_tokens", "ok",
                "ok_json", "draft_total", "draft_accepted", "pagein_mb_per_s", "swap_mb_per_s", "gpu_util_mean",
                "power_ac", "power_mode", "test", "q", "load_s", "server_footprint_gb", "server_mapped_file_gb"):
        if col not in df:
            df[col] = np.nan
    for col in ("round", "position", "mode", "valid_json", "pair_throughput_tps", "finish", "error", "raw_letter",
                "cyrillic_letter"):
        if col not in df:
            df[col] = np.nan
    df["ts"] = pd.to_datetime(df["ts"])
    # auto_ok mixes True/False/None across blocks (object dtype); a float 0/1 column works in pivots, means and imshow.
    df["auto_ok"] = df["auto_ok"].map(lambda v: np.nan if v is None or (isinstance(v, float) and math.isnan(v))
                                      else float(bool(v)))
    df["power_condition"] = [_cond(r) for r in df.to_dict("records")]
    # A request is "interfered" if it ended inside a window or the window began while it was running.
    started = df["ts"] - pd.to_timedelta(df["wall_s"].fillna(0), unit="s")
    df["interfered"] = False
    for a, b, _ in interference_windows():
        df["interfered"] |= (df["ts"] >= a) & (started <= b)
    # audit_loads.py matches each load-variant row to the context llama-server actually served (from LM Studio's log).
    # A load that runs out of GPU memory is silently respawned at the default 8192, so the label can lie.
    df["served_ctx"], df["load_valid"] = np.nan, True
    audits = [f for k in keys for f in MD.audit_files(k, mode)]
    if audits:
        a = pd.concat([pd.read_csv(f) for f in audits], ignore_index=True)
        a["ts"] = pd.to_datetime(a["ts"])
        key = a.set_index(["ts", "variant"])
        idx = pd.MultiIndex.from_arrays([df["ts"], df["variant"]])
        hit = idx.isin(key.index)
        df.loc[hit, "served_ctx"] = key.loc[idx[hit], "served_ctx"].to_numpy()
        df.loc[hit, "load_valid"] = key.loc[idx[hit], "valid"].astype(bool).to_numpy()
    # Runs known to be broken (outside interference, wrong config), listed with the reason in results/exclusions.jsonl.
    for e in _exclusions(keys, mode):
        bad = (df["block"] == e["block"]) & (df["model"].eq(e["model"]) if e.get("model") else True)
        bad = bad & (df["ts"] >= pd.Timestamp(e["from"])) & (df["ts"] <= pd.Timestamp(e["to"]))
        df.loc[bad, "load_valid"] = False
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
    if len(a) < 2 or len(b) < 2:
        return math.nan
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
    if len(a) < 2 or len(b) < 2:  # not enough data in one group yet
        return pd.Series({"A": label_a, "B": label_b, "n_A": len(a), "n_B": len(b)})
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
# Every chart: header(fig, title, subtitle, legend=ax) once, then show(fig). The header (bold title, grey subtitle,
# legend in one row) sits above the plot, left-aligned to the figure edge, so it never collides with the data or
# with long tick labels. subtitle(ax, text) is kept for cells that still use ax.set_title().
def _fig(obj):
    return obj.figure if isinstance(obj, matplotlib.axes.Axes) else obj


def header(obj, title: str, sub: str | None = None, legend=None, ncol: int | None = None) -> None:
    """Title, subtitle and an optional one-row legend for the whole figure.
    legend: an Axes (its labelled artists) or a list of (handle, label)."""
    if isinstance(legend, matplotlib.axes.Axes):
        if legend.get_legend():
            legend.get_legend().remove()
        legend = list(zip(*legend.get_legend_handles_labels()))
    if legend:  # error-bar containers: show just the line + marker in the legend, not the caps
        legend = [(h.lines[0] if isinstance(h, matplotlib.container.ErrorbarContainer) else h, l) for h, l in legend]
    _fig(obj)._nb_header = {"title": title, "sub": sub, "legend": legend or None, "ncol": ncol}


def subtitle(ax, text: str) -> None:
    """Legacy: grey line between ax.set_title() and the plot (fixed 6 pt above the axes, under the 22 pt title pad)."""
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points",
                fontsize=10, color=INK2, va="bottom", ha="left")


def panel(ax, text: str) -> None:
    """Small title over one panel of a multi-panel figure (the figure title goes in header())."""
    ax.set_title(text, fontsize=10.5, fontweight="bold", color=INK, pad=8, loc="left")


def layout(fig=None):
    """tight_layout plus the header block above the plots. Returns the figure."""
    fig = fig or plt.gcf()
    h = getattr(fig, "_nb_header", None)
    if not h or h.get("done"):
        fig.tight_layout()
        return fig
    W, H = fig.get_size_inches() * 72  # points
    x, y = 10 / W, 8.0                 # left edge and running offset from the top, in points
    fig.text(x, 1 - y / H, h["title"], fontsize=13.5, fontweight="bold", color=INK, va="top", ha="left")
    y += 13.5 * 1.3
    if h["sub"]:
        y += 3
        fig.text(x, 1 - y / H, h["sub"], fontsize=10.5, color=INK2, va="top", ha="left", linespacing=1.35)
        y += 10.5 * 1.4 * (h["sub"].count("\n") + 1)
    if h["legend"]:
        y += 6
        hs, ls = zip(*h["legend"])
        fig.legend(hs, ls, loc="upper left", bbox_to_anchor=(x, 1 - y / H), ncol=h["ncol"] or len(ls),
                   borderaxespad=0, borderpad=0, frameon=False)
        y += 16
    fig.tight_layout(rect=(0, 0, 1, 1 - y / H))  # tight_layout adds its own ~12 pt pad under the header
    h["done"] = True
    return fig


def show(fig=None) -> None:
    layout(fig)
    plt.show()


def save(fig, path) -> None:
    """For scripts (plots.py): same layout as in the notebook, written as PNG."""
    layout(fig).savefig(path, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def pct_axis(ax, axis: str = "x") -> None:
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))


def num(v: float) -> str:
    """1234 -> '1 234' (Russian thousands separator), 0.5 -> '0.5'."""
    return f"{v:,.0f}".replace(",", " ") if abs(v) >= 1000 or float(v).is_integer() else f"{v:g}"


def log_axis(ax, axis: str = "x", ticks=None, base: float = 10) -> None:
    """Log scale with plain-number tick labels (no 10^2 / 2^9 notation)."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log", base=base)
    if ticks is not None:
        a.set_major_locator(matplotlib.ticker.FixedLocator(list(ticks)))
    a.set_major_formatter(plt.FuncFormatter(lambda v, _: num(v)))
    a.set_minor_formatter(matplotlib.ticker.NullFormatter())


def dots_ci(ax, groups: list[tuple[str, pd.Series]], colors: list[str] | None = None, fmt: str = "{:.1f}") -> None:
    """Horizontal strip, first group on top: each run a dot, mean a tick, 95% CI (t) a line, 'mean · n' above it."""
    k = len(groups)
    for i, (label, xs) in enumerate(groups):
        y = k - 1 - i
        xs = pd.Series(xs).dropna()
        col = (colors or PAL)[i % len(colors or PAL)]
        jitter = np.random.default_rng(i).uniform(-0.1, 0.1, len(xs))
        ax.scatter(xs, y + jitter, s=30, color=col, alpha=0.65, edgecolor=SURF, linewidth=1, zorder=3)
        m, lo, hi = ci_mean(xs)
        if not math.isnan(lo):
            ax.plot([lo, hi], [y, y], color=INK, linewidth=1.6, zorder=4, solid_capstyle="butt")
        ax.plot([m, m], [y - 0.22, y + 0.22], color=INK, linewidth=2.4, zorder=4, solid_capstyle="butt")
        ax.annotate(f"{fmt.format(m)}  ·  n={len(xs)}", (m, y + 0.24), xytext=(0, 1), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_yticks(range(k), [g[0] for g in groups][::-1])
    ax.set_ylim(-0.55, k - 0.3)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelcolor=INK)


def rate_bars(ax, tab: pd.DataFrame, color: str = PAL[0], labels: list[str] | None = None, xmax: float = 1) -> None:
    """Horizontal bars of a rate with Wilson 95% whiskers, first row on top; tab from rate_table().
    Rate and k/n go in a column right of the plot, so they never touch a whisker."""
    k = len(tab)
    y = k - 1 - np.arange(k)
    r, lo, hi = tab["rate"].to_numpy(float), tab["wilson_lo"].to_numpy(float), tab["wilson_hi"].to_numpy(float)
    ax.barh(y, r, color=color, height=0.5, zorder=2)
    ax.errorbar(r, y, xerr=[np.clip(r - lo, 0, None), np.clip(hi - r, 0, None)], fmt="none", ecolor=INK,
                elinewidth=1.2, capsize=3, capthick=1.2, zorder=3, clip_on=False)
    for yi, rate, n, c in zip(y, r, tab["n"], tab["correct"]):
        at = dict(xy=(1, yi), xycoords=("axes fraction", "data"), textcoords="offset points", va="center")
        ax.annotate(f"{rate:.0%}", xytext=(40, 0), ha="right", fontsize=10, color=INK, **at)
        ax.annotate(f"{c:.0f}/{n:.0f}", xytext=(46, 0), ha="left", fontsize=9, color=INK2, **at)
    ax.set_yticks(y, labels if labels is not None else [str(i) for i in tab.index])
    ax.set_ylim(-0.6, k - 0.4)
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
    pct_axis(ax)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", labelcolor=INK)


# ----------------------------------------------------------------------------- language (paper_ru / paper_en)
LANG = "ru"


def set_lang(lang: str) -> None:
    global LANG
    LANG = lang


def L(ru: str, en: str) -> str:
    """The Russian or the English string, by the notebook's language."""
    return ru if LANG == "ru" else en


COND_EN = {"battery_lowpower": "Battery · Low Power", "battery_highpower": "Battery · High Power",
           "ac_automatic": "Mains · Automatic", "ac_highpower": "Mains · High Power"}


def cond_name(c: str) -> str:
    return (COND_RU if LANG == "ru" else COND_EN).get(c, c)


def cfg_name(c: str) -> str:
    """Configuration label ('27B · MTP', '27B · без MTP', '9B') in the notebook's language."""
    return c if LANG == "ru" else c.replace("без MTP", "no MTP")


# Test blocks (Section 3.3) as the reader sees them: internal name -> (Russian, English).
BLOCK = {
    "decode_repeat": ("одна задача, 10 повторов", "one task, 10 repeats"),
    "decode_length": ("разная длина ответа", "different answer lengths"),
    "llamabench": ("методика llama-bench", "llama-bench method"),
    "prefill_sizes": ("длина промпта 0.5–16 тыс.", "prompt length 0.5–16k"),
    "memory": ("загрузка весов: mmap / RAM", "weight loading: mmap / RAM"),
    "ctx": ("размер окна контекста", "context window size"),
    "batch": ("размер пакета 256 / 1024", "batch size 256 / 1024"),
    "engine": ("размер пакета 512 / 2048", "batch size 512 / 2048"),
    "engine_fa_off": ("flash attention вкл. / выкл.", "flash attention on / off"),
    "kv_quant": ("KV-кэш f16 / q8", "KV cache f16 / q8"),
    "offload": ("выгрузка на CPU", "CPU offload"),
    "load_path": ("загрузка: CLI / SDK", "loading: CLI / SDK"),
    "ctx_boundary_cli": ("потолок контекста", "context ceiling"),
    "ctx_boundary": ("потолок контекста (SDK)", "context ceiling (SDK)"),
    "mtp_prefill": ("MTP вкл. / выкл.", "MTP on / off"),
    "mtp_tune": ("длина черновика MTP", "MTP draft length"),
    "prefix_reuse": ("кэш промпта", "prompt cache"),
    "prefix_cache": ("кэш промпта (пилот)", "prompt cache (pilot)"),
    "sustained": ("длительная нагрузка", "sustained load"),
    "determinism": ("детерминизм", "determinism"),
    "power": ("энергия", "energy"),
    "parallel": ("два параллельных запроса", "two parallel requests"),
    "first_decode": ("пилот: генерация", "pilot: decode"), "first_prefill": ("пилот: чтение промпта", "pilot: prefill"),
    "first_thinking": ("пилот: рассуждения", "pilot: thinking"), "first_tools": ("пилот: инструменты", "pilot: tools"),
    "gsm8k": ("GSM8K", "GSM8K"), "mmlu_pro": ("MMLU-Pro", "MMLU-Pro"), "mgsm": ("MGSM англ. и рус.", "MGSM English and Russian"),
}


def block_name(b) -> str:
    """Readable name of a test block (or of a quality set) in the notebook's language."""
    import nb_summary as _S
    if b in BLOCK:
        return BLOCK[b][0 if LANG == "ru" else 1]
    return (_S.LABEL if LANG == "ru" else _S.LABEL_EN).get(b, b)


# Column and index names shown in tables: internal name -> (Russian, English).
COLS = {
    "n": ("n", "n"), "mean": ("среднее", "mean"), "sd": ("ст. откл.", "SD"), "median": ("медиана", "median"),
    "ci95_lo": ("95% ДИ: от", "95% CI: low"), "ci95_hi": ("95% ДИ: до", "95% CI: high"),
    "q1": ("Q1", "Q1"), "q3": ("Q3", "Q3"), "min": ("мин.", "min"), "max": ("макс.", "max"), "cv_%": ("CV, %", "CV, %"),
    "correct": ("верно", "correct"), "rate": ("доля верных", "accuracy"),
    "wilson_lo": ("ДИ Уилсона: от", "Wilson CI: low"), "wilson_hi": ("ДИ Уилсона: до", "Wilson CI: high"),
    "model": ("модель", "model"), "block": ("тест", "test"), "variant": ("вариант", "variant"),
    "kind": ("тип запроса", "request type"), "power_condition": ("условие питания", "power condition"),
    "config": ("конфигурация", "configuration"), "cfg": ("конфигурация", "configuration"),
    "target_tokens": ("целевая длина, токенов", "target length, tokens"), "attempt": ("попытка", "attempt"),
    "max_tokens": ("лимит ответа, токенов", "answer cap, tokens"), "mtp": ("MTP", "MTP"), "test": ("тест", "test"),
    "thinking": ("рассуждения", "thinking"), "subject": ("предмет", "subject"), "lang": ("язык", "language"),
    "mode": ("режим", "mode"), "task": ("задача", "task"), "category": ("категория", "category"),
    "decode_tps": ("генерация, ток/с", "decode, tok/s"), "prefill_tps": ("чтение промпта, ток/с", "prefill, tok/s"),
    "ttft_s": ("до первого токена, с", "time to first token, s"), "wall_s": ("время запроса, с", "request time, s"),
    "server_footprint_gb": ("память процесса, ГБ", "process memory, GB"),
    "server_mapped_file_gb": ("отображено с диска, ГБ", "mapped from disk, GB"),
    "swap_used_mb": ("своп, МБ", "swap, MB"), "mem_free_pct": ("свободно RAM, %", "free RAM, %"),
    "pagein_mb_per_s": ("подкачка, МБ/с", "page-ins, MB/s"), "load_s": ("загрузка модели, с", "model load, s"),
    "coef": ("коэффициент", "coefficient"), "p": ("p", "p"), "p_holm": ("p (Холм)", "p (Holm)"),
    "welch_p": ("p (Уэлч)", "p (Welch)"), "mannwhitney_p": ("p (Манн–Уитни)", "p (Mann–Whitney)"),
    "cohens_d": ("d Коэна", "Cohen's d"), "diff_A-B": ("разница A−B", "difference A−B"),
    "diff_ci95_lo": ("ДИ разницы: от", "diff. CI: low"), "diff_ci95_hi": ("ДИ разницы: до", "diff. CI: high"),
    "ratio_A/B": ("A / B", "A / B"), "mean_A": ("среднее A", "mean A"), "mean_B": ("среднее B", "mean B"),
    "sum_sq": ("сумма квадратов", "sum of squares"), "df": ("степеней свободы", "df"), "PR(>F)": ("p", "p"),
    "on": ("вкл.", "on"), "off": ("выкл.", "off"),
    "n_A": ("n A", "n A"), "n_B": ("n B", "n B"), "welch_t": ("t (Уэлч)", "t (Welch)"), "A": ("A", "A"), "B": ("B", "B"),
}


def tr_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Rename known columns and index levels to the notebook's language."""
    k = 0 if LANG == "ru" else 1
    f = lambda c: COLS[c][k] if isinstance(c, str) and c in COLS else c
    out = df.rename(columns=f)
    if isinstance(out.columns.name, str):
        out.columns.name = f(out.columns.name)
    names = [f(n) for n in out.index.names]
    out.index = out.index.rename(names if isinstance(out.index, pd.MultiIndex) else names[0])
    return out


def table(df: pd.DataFrame, digits: int = 2):
    """A table for the reader: translated headers, rounded numbers."""
    from IPython.display import display
    display(tr_cols(df).round(digits))
