#!/usr/bin/env python3
"""Model registry: reads bench/models.toml, fills defaults, checks entries, builds `lms load` flags.

    python3 bench/registry.py            # list models
    python3 bench/registry.py <key>      # show one entry with defaults filled in, and check it
Stdlib only (Python 3.11+ for tomllib).
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # repository root (this module lives in bench/)
TOML = HERE / "bench" / "models.toml"
MODELS_DIR = Path.home() / ".lmstudio" / "models"

SPEC = ("none", "mtp", "draft")
THINK = ("toggle", "never", "always")
REQUIRED = ("name", "family", "params_b", "quant", "gguf", "bytes")


# Leaf tables: an entry that sets one of these replaces the default as a whole (a model's sampling must not inherit
# e.g. presence_penalty from the defaults by accident).
_LEAVES = {("thinking", "off"), ("thinking", "on"), ("sampling", "non_thinking"), ("sampling", "thinking")}


def _merge(base: dict, over: dict, path: tuple = ()) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        p = path + (k,)
        if isinstance(v, dict) and isinstance(out.get(k), dict) and p not in _LEAVES:
            out[k] = _merge(out[k], v, p)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class Model:
    key: str
    raw: dict = field(repr=False)

    def __getattr__(self, name: str):
        try:
            return self.raw[name]
        except KeyError:
            raise AttributeError(name) from None

    # ------------------------------------------------------------------ derived values
    @property
    def active_b(self) -> float:
        return float(self.raw.get("active_params_b") or self.raw["params_b"])

    @property
    def bw_bytes(self) -> int:
        """Bytes read per generated token, for the 'effective bandwidth' column. Dense: the whole file.
        MoE: the file scaled by active/total parameters (a rough lower bound: shared layers and the router are read
        every token too)."""
        if self.raw.get("bw_bytes"):
            return int(self.raw["bw_bytes"])
        return int(self.raw["bytes"] * min(1.0, self.active_b / float(self.raw["params_b"])))

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.raw["gguf"]

    @property
    def results_dir(self) -> Path:
        return HERE / self.raw.get("results", f"results/{self.key}")

    @property
    def spec(self) -> str:
        return self.raw["load"]["spec"]

    @property
    def thinking_mode(self) -> str:
        return self.raw["thinking"]["mode"]

    def spec_flags(self, on: bool) -> list[str]:
        """`lms load` flags that switch speculative decoding on or off for this model."""
        s = self.spec
        if s == "mtp":
            return ["--speculative-draft-mtp"] if on else ["--no-speculative-draft-mtp"]
        if s == "draft":
            return ["--speculative-draft-simple", "--speculative-draft-model", self.raw["load"]["draft_model"]] if on else []
        return []

    def load_args(self, *, ctx: int | None = None, parallel: int | None = None, spec_on: bool | None = True,
                  extra: list[str] | tuple = ()) -> list[str]:
        """Arguments after `lms` for the everyday load (or a variant of it)."""
        L = self.raw["load"]
        args = ["load", self.key, "-c", str(ctx or L["context"]), "--gpu", str(L["gpu"]),
                "--parallel", str(parallel or L["parallel"])]
        if spec_on is not None:
            args += self.spec_flags(spec_on)
        return args + list(L.get("extra_flags") or []) + list(extra) + ["-y"]

    def summary(self) -> dict:
        r = self.raw
        return {"key": self.key, "name": r["name"], "family": r["family"], "arch": r["arch"], "params_b": r["params_b"],
                "active_params_b": self.active_b, "quant": r["quant"], "engine": r["engine"], "bytes": r["bytes"],
                "spec": self.spec, "thinking": self.thinking_mode, "context": r["load"]["context"]}

    # ------------------------------------------------------------------ checks
    def problems(self, sha: bool = False) -> list[str]:
        """Everything wrong with the entry, as readable lines. Empty list = fine."""
        r, out = self.raw, []
        for k in REQUIRED:
            if r.get(k) in (None, ""):
                out.append(f"missing field '{k}'")
        if r.get("arch") not in ("dense", "moe"):
            out.append(f"arch must be 'dense' or 'moe', not {r.get('arch')!r}")
        if r.get("arch") == "moe" and not r.get("active_params_b"):
            out.append("MoE model: set active_params_b")
        if r.get("engine") not in ("llama.cpp", "mlx"):
            out.append(f"engine must be 'llama.cpp' or 'mlx', not {r.get('engine')!r}")
        if self.spec not in SPEC:
            out.append(f"load.spec must be one of {SPEC}")
        if self.spec == "draft" and not r["load"].get("draft_model"):
            out.append("load.spec = 'draft' needs load.draft_model")
        if self.spec == "mtp" and r.get("engine") == "mlx":
            out.append("MTP in LM Studio needs a GGUF with an MTP head (llama.cpp engine)")
        if self.thinking_mode not in THINK:
            out.append(f"thinking.mode must be one of {THINK}")
        if self.thinking_mode == "always" and not r["thinking"].get("answer_cap_floor"):
            out.append("thinking.mode = 'always': set thinking.answer_cap_floor (e.g. 4096), or short answers get cut")
        p = self.path
        if r.get("gguf"):
            if not p.exists():
                out.append(f"model file not found: {p}")
            else:
                size = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
                if r.get("bytes") and size != r["bytes"]:
                    out.append(f"bytes = {r['bytes']} but the file has {size}")
                if sha and r.get("sha256") and p.is_file():
                    got = sha256(p)
                    if got != r["sha256"]:
                        out.append(f"sha256 mismatch: {got}")
        return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_all(path: Path | None = None) -> dict[str, Model]:
    d = tomllib.loads((path or TOML).read_text())
    base = d.get("defaults", {})
    return {k: Model(k, _merge(base, v)) for k, v in (d.get("models") or {}).items()}


def get(key: str, path: Path | None = None) -> Model:
    ms = load_all(path)
    if key not in ms:
        raise SystemExit(f"model '{key}' is not in {path or TOML}; known: {', '.join(ms)}")
    return ms[key]


def main() -> None:
    if len(sys.argv) == 1:
        for k, m in load_all().items():
            s = m.summary()
            print(f"{k:24s} {s['name']:22s} {s['arch']:5s} {s['params_b']:>5}B/{s['active_params_b']:>4}B "
                  f"{s['quant']:12s} {s['bytes'] / 1e9:5.2f} GB  spec={s['spec']:5s} thinking={s['thinking']}")
        return
    m = get(sys.argv[1])
    print(json.dumps({"key": m.key, **m.raw}, ensure_ascii=False, indent=2))
    print("lms", " ".join(m.load_args()))
    probs = m.problems(sha="--sha" in sys.argv)
    print("OK" if not probs else "\n".join("PROBLEM: " + p for p in probs))


if __name__ == "__main__":
    main()
