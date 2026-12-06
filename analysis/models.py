"""Which models the analysis knows, and where their rows are: everything comes from bench/models.toml.

The paper compares its two reference models (PAPER); the model table (analysis_models_*.ipynb) takes every model of
the registry that has data. Nothing here hard-codes a model: names, short labels, colours, sizes, speculative
decoding and data folders are read from the registry entry.

Data of one model:
  - the paper's rows ("legacy_results" in the registry, plus "legacy_extra" folders) never carry a run_id;
  - a run of bench/suite.py writes rows with a run_id to results/<key>/ (or the entry's "results" folder).
mode="paper" reads only the legacy rows, so a new suite run never changes the paper. mode="latest" takes the rows of
the last finished suite run of the model if it has one, else its legacy rows: one data set per model.

LLM_REGISTRY=<path to a models.toml> points the analysis at another registry (used by the synthetic test).
"""
from __future__ import annotations

import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "bench"))

import registry  # noqa: E402

# Reference categorical palette, same as nb_helpers.PAL (fixed order, validated). The two paper models keep the
# colours they have always had (slots 1 and 3); other models take the free slots in registry order, never cycled.
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#9a9a9a"           # models past the eighth: grey, unless selected
FIXED_COLOR = {"qwen3.8-27b": PAL[0], "qwen3.5-9b": PAL[2]}
DATA_FILES = ("runs.jsonl", "bench2.jsonl", "bench4.jsonl", "bench5.jsonl")
SOURCE = {"runs.jsonl": "first_pass", "bench2.jsonl": "bench2", "bench4.jsonl": "bench4", "bench5.jsonl": "bench5"}


@lru_cache(maxsize=None)
def REG() -> dict[str, registry.Model]:
    path = os.environ.get("LLM_REGISTRY")
    return registry.load_all(Path(path) if path else None)


def keys() -> list[str]:
    """Every model of the registry, ordered by total parameters (largest first), then by key."""
    return sorted(REG(), key=lambda k: (-float(REG()[k].raw["params_b"]), k))


def paper_keys() -> list[str]:
    """The two models of the paper (reference = true), larger first: [27B, 9B]."""
    return [k for k in keys() if REG()[k].raw.get("reference")]


def name(k: str) -> str:
    return REG()[k].raw["name"] if k in REG() else k


def short(k: str) -> str:
    """Label on charts: the registry's 'short', else the size part of the name ('27B', '30B-A3B'), else the name."""
    if k not in REG():
        return k
    r = REG()[k].raw
    if r.get("short"):
        return r["short"]
    m = re.search(r"(\d+(?:\.\d+)?B(?:-A\d+(?:\.\d+)?B)?)", r["name"])
    return m.group(1) if m else r["name"]


def color(k: str) -> str:
    if k in FIXED_COLOR:
        return FIXED_COLOR[k]
    free = [c for c in PAL if c not in FIXED_COLOR.values()]
    others = [m for m in keys() if m not in FIXED_COLOR]
    i = others.index(k) if k in others else len(others)
    return free[i] if i < len(free) else GREY


def size_gb(k: str) -> float:
    """Gigabytes read per generated token (the whole file for a dense model; scaled by active parameters for MoE)."""
    return REG()[k].bw_bytes / 1e9


def file_gb(k: str) -> float:
    return REG()[k].raw["bytes"] / 1e9


def spec(k: str) -> str:
    return REG()[k].spec if k in REG() else "none"


def is_moe(k: str) -> bool:
    return REG()[k].raw.get("arch") == "moe"


def family(k: str) -> str:
    return REG()[k].raw.get("family", "")


# ----------------------------------------------------------------------------- data folders and runs
def legacy_dirs(k: str) -> list[Path]:
    """Folders with the paper's rows of this model: legacy_extra first, then legacy_results (the order rows were
    always read in)."""
    r = REG()[k].raw
    dirs = [HERE / p for p in r.get("legacy_extra", [])]
    if r.get("legacy_results"):
        dirs.append(HERE / r["legacy_results"])
    return dirs


def suite_dir(k: str) -> Path:
    return REG()[k].results_dir


def runs(k: str) -> list[dict]:
    """Suite runs of the model (from suite_runs.jsonl), oldest first: start and end events merged by run_id."""
    f = suite_dir(k) / "suite_runs.jsonl"
    if not f.exists():
        return []
    by: dict[str, dict] = {}
    for line in f.read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            by.setdefault(e["run_id"], {}).update({e["event"]: e})
    return [{"run_id": rid, **ev} for rid, ev in by.items()]


def latest_run(k: str) -> dict | None:
    """The last suite run that reached its end without being stopped."""
    done = [r for r in runs(k) if "end" in r and not r["end"].get("stopped")]
    return done[-1] if done else None


def skipped(k: str, mode: str = "latest") -> dict[str, str]:
    """Blocks the chosen run left out, with the reason (e.g. 'no speculative decoding')."""
    r = latest_run(k) if mode == "latest" else None
    return dict(r["end"].get("skipped") or {}) if r else {}


def selection(k: str, mode: str) -> tuple[list[Path], str | None]:
    """(folders to read, run_id to keep). run_id None = legacy rows only (rows without a run_id)."""
    if mode == "latest":
        r = latest_run(k)
        if r:
            dirs = [suite_dir(k)]
            return dirs, r["run_id"]
    return legacy_dirs(k), None


def read_rows(k: str, filename: str, mode: str) -> list[dict]:
    """Rows of one output file of one model, in folder order; rows without 'model' get this model's key."""
    dirs, rid = selection(k, mode)
    out = []
    for d in dirs:
        p = d / filename
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("model", k) != k:
                continue
            if (rid is None and r.get("run_id")) or (rid is not None and r.get("run_id") != rid):
                continue
            r.setdefault("model", k)
            r["_path"] = p
            out.append(r)
    return out


def audit_files(k: str, mode: str) -> list[Path]:
    dirs, _ = selection(k, mode)
    return [d / "load_audit.csv" for d in dirs if (d / "load_audit.csv").exists()]


def has_data(k: str, mode: str = "latest") -> bool:
    dirs, _ = selection(k, mode)
    return any(read_rows(k, f, mode) for f in DATA_FILES if any((d / f).exists() for d in dirs))


def with_data(mode: str = "latest") -> list[str]:
    return [k for k in keys() if has_data(k, mode)]
