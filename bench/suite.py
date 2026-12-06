#!/usr/bin/env python3
"""The whole test suite on any model from bench/models.toml, with one command.

    python3 bench/suite.py --list                          # models in the registry, and every block of the suite
    python3 bench/suite.py <key> --dry-run                 # everything without LM Studio: plan, time estimate,
                                                           # fake rows in a temp folder, schema check against the paper
    uv run -q --with lmstudio python bench/suite.py <key>  # real run -> results/<key>/
    ... --stages speed | quality | all | power_mode | <block ids, comma-separated>     (default: all)
    ... --skip <block ids>     --append     --out DIR     --cap-hours 6     --blackbox

The blocks are the same code as in the paper (bench.py, bench2.py, bench3.py, bench4.py, bench5.py, bench6.py,
slots_test.py, ctx_boundary_cli.py), configured from the registry entry: model key, file size for the bandwidth
estimate, everyday load flags, speculative decoding, thinking switch, sampling, template quirks. Output files and
row fields are the same as results/qwen3.5-9b/ (runs.jsonl, bench2.jsonl, bench4.jsonl, bench5.jsonl,
bench6_cap.jsonl, load_audit.csv); every row also gets "model", "mtp_available", "spec" and "run_id".
results/<key>/suite_runs.jsonl gets one line at the start and one at the end of each run (environment, registry
entry, input hashes, blocks run, errors).

Safety, as in the paper's scripts: every request checks free RAM, swap, disk and battery (bench2.guard) and the run
stops cleanly if one is out of range. At the end the model is unloaded (a loaded 27B pushed the Mac into swap).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import runpy
import subprocess
import sys
import tempfile
import time
import types
import uuid
from dataclasses import dataclass
from pathlib import Path

BENCH = Path(__file__).resolve().parent
HERE = BENCH.parent
sys.path.insert(0, str(BENCH))

import registry  # noqa: E402

SUITE_VERSION = "2026-12-06"
OUTPUT_FILES = ("runs.jsonl", "bench2.jsonl", "bench4.jsonl", "bench5.jsonl", "bench6_cap.jsonl")


# ----------------------------------------------------------------------------- the blocks, in run order
@dataclass
class Block:
    id: str            # what --stages takes
    group: str         # "speed" or "quality"
    file: str          # output file in results/<key>/
    legacy: tuple      # (row block name(s), filter) used for the time estimate from the paper's rows
    needs: tuple = ()  # "spec", "tools", "thinking_on", "llama.cpp"
    what: str = ""


B2, B4, B5, R1 = "bench2.jsonl", "bench4.jsonl", "bench5.jsonl", "runs.jsonl"
BLOCKS = [
    Block("bench2.decode_repeat", "speed", B2, ("decode_repeat",), what="10 identical short answers: decode speed and spread"),
    Block("bench2.decode_length", "speed", B2, ("decode_length",), what="decode speed at 128/512/1024-token answers"),
    Block("bench2.prefill_sizes", "speed", B2, ("prefill_sizes",), what="prompt processing 0.5k-16k tokens, TTFT"),
    Block("bench2.prefix_cache", "speed", B2, ("prefix_cache",), what="same 8k prompt twice: cold vs warm"),
    Block("bench2.tools", "quality", B2, ("tools",), ("tools",), "20 tool-call scenarios x3"),
    Block("bench2.quality", "quality", B2, ("quality",), what="8 everyday tasks x2 (3 auto-checked + JSON extraction)"),
    Block("bench2.thinking", "quality", B2, ("thinking",), what="2 reasoning tasks, thinking off vs on"),
    Block("bench2.engine", "speed", B2, ("engine",), ("llama.cpp",), "flash attention on, eval batch 512 vs 2048 (SDK load)"),
    Block("bench3.mtp_prefill", "speed", B2, ("mtp_prefill",), ("spec",), "speculative decoding on/off: decode and prefill, ABBA"),
    Block("bench3.mtp_tune", "speed", B2, ("mtp_tune",), ("spec",), "draft length 1-4 and a 0.75 gate, prose vs code"),
    Block("bench3.prefix_reuse", "speed", B2, ("prefix_reuse",), what="long system prompt reused: identical vs new question"),
    Block("bench3.kv_quant", "speed", B2, ("kv_quant",), ("llama.cpp",), "KV cache f16 vs q8_0 at 16k"),
    Block("bench3.batch", "speed", B2, ("batch",), ("llama.cpp",), "eval batch 256 vs 1024"),
    Block("bench3.ctx", "speed", B2, ("ctx",), what="context 4k/48k/64k/64k+q8 KV: memory and speed (SDK load)"),
    Block("bench3.offload", "speed", B2, ("offload",), ("llama.cpp",), "GPU ratio 0.85, KV cache on CPU"),
    Block("bench3.sustained", "speed", B2, ("sustained",), what="20 long answers back to back: thermal drift"),
    Block("first.decode", "speed", R1, ("first_decode",), what="first-pass decode x5 (paper's section 1)"),
    Block("first.prefill", "speed", R1, ("first_prefill",), what="first-pass prefill 4k/16k/32k chars"),
    Block("first.tools", "quality", R1, ("first_tools",), ("tools",), "first-pass tool calls 5x2"),
    Block("first.thinking", "quality", R1, ("first_thinking",), ("thinking_on",), "first-pass lesson plan with thinking x2"),
    Block("first.spec_off", "speed", R1, ("first_decode",), ("spec",), "first-pass decode x5 with speculative decoding off"),
    Block("bench2.memory", "speed", B2, ("memory",), ("llama.cpp",), "mmap vs RAM, ctx 32k/16k/8k, KV q8 (SDK load)"),
    Block("bench4.llamabench", "speed", B4, ("llamabench",), what="pp512/pp2048/tg128/tg512, llama-bench style"),
    Block("bench4.determinism", "speed", B4, ("determinism",), what="temperature 0 x5: identical outputs?"),
    Block("bench4.gsm8k", "quality", B4, ("gsm8k",), what="GSM8K 150 (thinking off) + 30 (thinking on)"),
    Block("bench4.mmlu", "quality", B4, ("mmlu",), what="MMLU 250, one letter"),
    Block("bench4.mmlu_ru", "quality", B4, ("mmlu_ru",), what="Global-MMLU-ru 150, one letter"),
    Block("bench4.ifeval_ru", "quality", B4, ("ifeval_ru",), what="20 verifiable Russian instructions x2"),
    Block("bench4.humaneval", "quality", B4, ("humaneval",), what="HumanEval 60, pass@1 by running the tests"),
    Block("bench4.niah", "quality", B4, ("niah",), what="needle in a haystack 2k-24k"),
    Block("bench4.mmlu_pro", "quality", B4, ("mmlu_pro",), what="MMLU-Pro 150 (off) + 30 (thinking on)"),
    Block("bench4.tools_multiturn", "quality", B4, ("tools_multiturn",), ("tools",), "second turn after a tool result, x3"),
    Block("bench4.structured", "quality", B4, ("structured",), what="JSON extraction: json_schema vs free text, 8+8"),
    Block("bench4.parallel", "speed", B4, ("parallel",), what="--parallel 2: two requests at once vs one"),
    Block("extra.fa_off", "speed", B2, ("engine_fa_off",), ("llama.cpp",), "flash attention off vs on at 32k (OOM on the 27B)"),
    Block("extra.load_path", "speed", B2, ("load_path",), what="lms CLI load (1 slot) vs SDK load (4 slots), ABBA"),
    Block("extra.ctx_cli", "speed", B2, ("ctx_boundary_cli",), what="largest context the CLI load can fill to 85%"),
    Block("bench5.power", "speed", B5, ("power",), what="watts, J/token, temperatures (macmon), everyday load"),
    Block("bench5.power_spec_off", "speed", B5, ("power",), ("spec",), "the same with speculative decoding off"),
    Block("bench5.mgsm", "quality", B5, ("mgsm",), what="MGSM 150 problems in English and Russian (paired)"),
    Block("bench6.cap_rerun", "quality", "bench6_cap.jsonl", ("*bench6*",), what="re-ask answers cut by the length cap"),
]
BY_ID = {b.id: b for b in BLOCKS}
PRESETS = {"all": [b.id for b in BLOCKS], "speed": [b.id for b in BLOCKS if b.group == "speed"],
           "quality": [b.id for b in BLOCKS if b.group == "quality"],
           # short speed set for another power condition (battery, Low Power Mode): switch the mode yourself, then
           # run with --append; every row records power source and mode (pmset), the analysis splits by them
           "power_mode": ["first.decode", "first.prefill", "bench2.decode_repeat", "bench2.prefill_sizes",
                          "bench5.power"]}


def resolve(spec: str) -> list[str]:
    ids: list[str] = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        if part in PRESETS:
            ids += PRESETS[part]
            continue
        hit = [b.id for b in BLOCKS if b.id == part or b.id.split(".", 1)[1] == part]
        if len(hit) != 1:
            raise SystemExit(f"unknown or ambiguous block '{part}'" + (f": {hit}" if hit else "") + " (see --list)")
        ids += hit
    order = [b.id for b in BLOCKS]
    return sorted(set(ids), key=order.index)


# ----------------------------------------------------------------------------- helpers
def log(**kw) -> None:
    print(json.dumps({"at": time.strftime("%H:%M:%S"), **kw}, ensure_ascii=False), flush=True)


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fingerprint() -> dict[str, str]:
    """Hashes of everything that decides what is asked: scripts, registry, data subsets, the prefill filler text."""
    files = sorted(BENCH.glob("*.py")) + [BENCH / "models.toml"] + sorted((HERE / "data").glob("*.jsonl"))
    import bench2
    filler = HERE.parents[1] / "docs" / "HARNESS_PLAN.md"
    out = {str(f.relative_to(HERE)): sha_file(f) for f in files if f.is_file()}
    out["filler:" + str(filler)] = hashlib.sha256(bench2.FILLER.encode()).hexdigest()
    return out


def environment() -> dict:
    def sh(*c: str) -> str:
        try:
            return subprocess.run(c, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    plist = Path("/Applications/LM Studio.app/Contents/Info.plist")
    lm = sh("defaults", "read", str(plist.with_suffix("")), "CFBundleShortVersionString") if plist.exists() else ""
    return {"macos": sh("sw_vers", "-productVersion"), "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
            "ram_gb": round(int(sh("sysctl", "-n", "hw.memsize") or 0) / 2**30), "lm_studio": lm,
            "wired_limit_mb": sh("sysctl", "-n", "iogpu.wired_limit_mb"), "python": platform.python_version(),
            "suite_version": SUITE_VERSION}


def backend() -> str | None:
    """llama.cpp/MLX runtime of the running model server, from its path (as results/environment.txt)."""
    out = subprocess.run(["pgrep", "-fl", "backends/"], capture_output=True, text=True).stdout
    for tok in out.split():
        if "/backends/" in tok:
            return tok.split("/backends/")[1].split("/")[0]
    return None


# ----------------------------------------------------------------------------- time estimate from the paper's rows
def legacy_minutes() -> dict[str, dict[str, float]]:
    """Measured minutes per block for each reference model (sum of request wall times; loads not included)."""
    out: dict[str, dict[str, float]] = {}
    for key, m in registry.load_all().items():
        if not m.raw.get("reference") or not m.raw.get("legacy_results"):
            continue
        d = HERE / m.raw["legacy_results"]
        rows = []
        for f in OUTPUT_FILES:
            p = d / f
            if p.exists():
                for line in p.read_text().splitlines():
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("model", key) == key:
                        r["_file"] = f
                        rows.append(r)
        per: dict[str, float] = {}
        for b in BLOCKS:
            names = b.legacy
            if names == ("*bench6*",):
                sel = [r for r in rows if r["_file"] == "bench6_cap.jsonl"]
            else:
                sel = [r for r in rows if (r.get("block") or "first_" + str(r.get("phase"))) in names
                       and r["_file"] == b.file]
                if b.id == "bench5.power_spec_off":
                    sel = [r for r in sel if r.get("mtp") == "off"]
                elif b.id == "bench5.power":
                    sel = [r for r in sel if r.get("mtp") != "off" or key != "qwen3.8-27b"]
                elif b.id == "first.spec_off":
                    sel = [r for r in sel if r.get("variant") == "mtp_off"]
                elif b.id == "first.decode":
                    sel = [r for r in sel if r.get("variant") != "mtp_off"]
            if sel:
                per[b.id] = sum(r.get("wall_s") or 0 for r in sel) / 60
        out[key] = per
    return out


def estimate(m: registry.Model, ids: list[str]) -> dict[str, float | None]:
    """Minutes per block: the model's own past rows if it is a reference model, else a linear interpolation in
    active parameters between the two reference models (rough: MoE prefill and thinking length do not scale so)."""
    ref = legacy_minutes()
    if m.key in ref and ref[m.key]:
        own = ref[m.key]
    else:
        own = {}
    refs = sorted(((registry.get(k).active_b, v) for k, v in ref.items()), key=lambda x: x[0])
    est: dict[str, float | None] = {}
    for i in ids:
        if i in own:
            est[i] = own[i]
            continue
        pts = [(a, v[i]) for a, v in refs if i in v]
        if not pts:
            est[i] = None
        elif len(pts) == 1:
            est[i] = pts[0][1] * m.active_b / pts[0][0]
        else:
            (a0, t0), (a1, t1) = pts[0], pts[-1]
            t = t0 + (m.active_b - a0) / (a1 - a0) * (t1 - t0)
            est[i] = max(t, 0.4 * min(t0, t1))
    return est


# ----------------------------------------------------------------------------- the runner
class Runner:
    """Configures the paper's bench modules for one registry entry (generalises run_9b.py) and runs blocks."""

    def __init__(self, m: registry.Model, out: Path, run_id: str, dry: bool) -> None:
        import bench
        import bench2
        import bench3
        import bench4
        self.m, self.out, self.run_id, self.dry = m, out, run_id, dry
        self.spec_ok: bool | None = None if m.spec != "none" else False  # known after probe_spec()
        self.errors: list[dict] = []
        out.mkdir(parents=True, exist_ok=True)
        self.mods = types.SimpleNamespace(bench=bench, bench2=bench2, bench3=bench3, bench4=bench4)

        # model identity, file size for the bandwidth column, output files
        bench2.MODEL = bench3.MODEL = bench.MODEL = m.key
        bench2.MODEL_BYTES = m.bw_bytes
        bench2.OUT, bench.OUT = out / "bench2.jsonl", out / "runs.jsonl"

        # sampling and thinking switch, in place (bench3/4/5/6 imported these dicts by name)
        S, T, TPL = m.raw["sampling"], m.raw["thinking"], m.raw["template"]
        for d, base, mode in ((bench2.NON_THINKING, S["non_thinking"], "off"), (bench2.THINKING, S["thinking"], "on"),
                              (bench.NON_THINKING, S["non_thinking"], "off"), (bench.THINKING, S["thinking"], "on")):
            d.clear()
            d.update(base)
            d["_thinking"] = mode
        bench2.THINK.update({"off": dict(T["off"]), "on": dict(T["on"]), "off_prompt_suffix": T["off_prompt_suffix"],
                             "answer_cap_floor": int(T["answer_cap_floor"]), "system_role": bool(TPL["system_role"]),
                             "strip_think": bool(TPL["strip_think"])})
        bench2.THINK_RUNS = {"toggle": ("off", "on"), "never": ("off",), "always": ("on",)}[m.thinking_mode]
        bench4.JSON_SCHEMA = bool(TPL["json_schema"])

        # every row: model, whether speculative decoding really works, its kind, run id
        orig_record, orig_first = bench2.record, bench.record

        def record(block, meta, data, probe, extra=None):
            return orig_record(block, {**self.row_meta(), **meta}, data, probe, extra)

        def first_record(phase, extra, data, wall):
            return orig_first(phase, {**self.row_meta(), **extra}, data, wall)
        bench2.record = bench3.record = record
        bench.record = first_record

        # every load goes through the registry
        bench2.lms_load = bench3.lms_load = self.load_default
        bench3.lms_load_flags = self.load_flags
        bench4.reload = bench.reload = lambda mtp, parallel=1: self.load_flags(*self.spec_switch(mtp), parallel=parallel)

    # ------------------------------------------------------------------ rows and loads
    def row_meta(self) -> dict:
        return {"model": self.m.key, "mtp_available": self.spec_ok, "spec": self.m.spec, "run_id": self.run_id}

    def lms(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(self.mods.bench2.LMS), *args], capture_output=True, text=True)

    def spec_switch(self, on: bool) -> list[str]:
        """The paper's MTP flags as markers; load_flags() turns them into this model's own flags."""
        if not self.spec_ok and self.spec_ok is not None:
            return []
        return ["--speculative-draft-mtp" if on else "--no-speculative-draft-mtp"]

    def load_flags(self, *flags: str, ctx: int | None = None, parallel: int = 1) -> float:
        extra: list[str] = []
        for f in flags:
            if f == "--speculative-draft-mtp":
                extra += self.m.spec_flags(True)
            elif f == "--no-speculative-draft-mtp":
                extra += self.m.spec_flags(False)
            else:
                extra.append(f)
        self.lms("unload", "--all")
        t0 = time.time()
        r = self.lms(*self.m.load_args(ctx=ctx, parallel=parallel, spec_on=None, extra=extra))
        if r.returncode != 0 and extra:
            log(load_failed=extra, stderr=r.stderr[-400:], retry="without the extra flags")
            r = self.lms(*self.m.load_args(ctx=ctx, parallel=parallel, spec_on=None))
        if r.returncode != 0:
            raise RuntimeError(f"cannot load {self.m.key}: {r.stderr[-400:]}")
        time.sleep(3)
        return round(time.time() - t0, 1)

    def load_default(self, ctx: int | None = None) -> None:
        self.load_flags(*self.spec_switch(True), ctx=ctx)

    def probe_spec(self) -> None:
        """Declared speculative decoding: load with it and check that drafts are proposed (run_9b.py's MTP probe).
        A model that loads but proposes no drafts runs every block without it, and its rows say mtp_available=false."""
        b2 = self.mods.bench2
        if self.m.spec == "none":
            self.load_flags()
            self.spec_ok = False
            return
        self.spec_ok = None
        self.load_flags("--speculative-draft-mtp")
        data, _ = b2.call(b2.chat(b2.LESSON, max_tokens=200))
        drafts = (data.get("usage") or {}).get("total_draft_tokens_count") or 0
        self.spec_ok = drafts > 0
        log(spec_probe=self.m.spec, works=self.spec_ok, draft_tokens=drafts)
        if not self.spec_ok:
            self.load_flags()

    # ------------------------------------------------------------------ which blocks apply
    def skip_reason(self, b: Block) -> str | None:
        TPL = self.m.raw["template"]
        for need in b.needs:
            if need == "spec" and not self.spec_ok:
                return "no speculative decoding for this model" if self.m.spec == "none" else "speculative decoding proposed no drafts"
            if need == "tools" and not TPL["tools"]:
                return "template.tools = false"
            if need == "thinking_on" and "on" not in self.mods.bench2.THINK_RUNS:
                return "thinking.mode = never"
            if need == "llama.cpp" and self.m.engine != "llama.cpp":
                return f"llama.cpp load option, engine is {self.m.engine}"
        return None

    def run_block(self, b: Block, cap_hours: float) -> None:
        bench, bench2, bench3, bench4 = (self.mods.bench, self.mods.bench2, self.mods.bench3, self.mods.bench4)
        bench2.OUT = self.out / b.file
        mod, name = b.id.split(".", 1)
        bench2.CURRENT_BLOCK = name
        random.seed(42 if mod in ("bench4", "bench5") else None)  # bench4/5 ran with seed 42 (NIAH offsets)
        if mod == "bench2":
            bench2.BLOCKS[name]()
        elif mod == "bench3":
            bench3.BLOCKS[name]()
        elif mod == "bench4":
            bench4.SPEC_MODES = (True, False) if self.spec_ok else (False,)
            bench4.BLOCKS[name]()
        elif mod == "first":
            bench2.CURRENT_BLOCK = {"decode": "", "prefill": "", "tools": "tools", "thinking": "thinking",
                                    "spec_off": ""}[name]
            label = "mtp_on" if self.spec_ok else "no_mtp"
            if name == "decode":
                self.load_default()
                bench.phase_decode(5, label)
            elif name == "prefill":
                bench.phase_prefill({4000: 3, 16000: 3, 32000: 2})
            elif name == "tools":
                bench.phase_tools(2)
            elif name == "thinking":
                bench.phase_thinking(2)
            elif name == "spec_off":
                bench.reload(mtp=False)
                bench.phase_decode(5, "mtp_off")
                self.load_default()
        elif b.id == "extra.fa_off":
            bench2.sdk_variants({
                "FA_on_batch512": dict(context_length=32768, flash_attention=True, eval_batch_size=512),
                "FA_off_batch512": dict(context_length=32768, flash_attention=False, eval_batch_size=512),
            }, "engine_fa_off")
        elif b.id == "extra.load_path":
            runpy.run_path(str(BENCH / "slots_test.py"), run_name="slots_test")
        elif b.id == "extra.ctx_cli":
            saved = sys.argv
            sys.argv = ["ctx_boundary_cli.py", ",".join(str(k) for k in self.m.raw["load"]["ctx_probe_k"])]
            try:
                runpy.run_path(str(BENCH / "ctx_boundary_cli.py"), run_name="ctx_cli")
            finally:
                sys.argv = saved
        elif mod == "bench5":
            self.run_bench5(name)
        elif b.id == "bench6.cap_rerun":
            self.run_bench6(cap_hours)
        else:
            raise ValueError(b.id)

    def run_bench5(self, name: str) -> None:
        import bench5
        b2 = self.mods.bench2
        on = bool(self.spec_ok) and name != "power_spec_off"
        bench5.MTP = "on" if on else "off"
        if bench5.PW is None:
            bench5.PW = bench5.Power()
        self.mods.bench4.reload(on)
        b2.call(b2.chat("Привет", max_tokens=8))  # warm-up after load, not recorded (as bench5.main)
        b2.CURRENT_BLOCK = "mgsm" if name == "mgsm" else "power"
        bench5.BLOCKS["mgsm" if name == "mgsm" else "power"]()
        if name == "power_spec_off":
            self.load_default()

    def run_bench6(self, cap_hours: float) -> None:
        import bench6  # imported only here: it raises the HTTP timeout to 2 h for everything after it
        key, o = self.m.key, self.out
        bench6.MODELS = {key: (self.m.bw_bytes, bool(self.spec_ok), [o / "bench4.jsonl", o / "bench5.jsonl"],
                               o / "bench6_cap.jsonl")}
        bench6.CTX = int(self.m.raw["load"]["context"])
        bench6.load_args = lambda model: self.m.load_args(spec_on=True if self.spec_ok else None)
        if self.dry:
            bench6.lid_closed = lambda: False
        saved = sys.argv
        sys.argv = ["bench6.py", "--model", key, "--hours", str(cap_hours)]
        try:
            bench6.main()
        finally:
            sys.argv = saved


# ----------------------------------------------------------------------------- schema check (dry run)
OPTIONAL = {"error", "kind", "note", "served_ctx", "load_s", "prefill_tps", "effective_bw_gbs", "chip_j_per_token",
            "sys_j_per_token", "server_footprint_gb", "server_mapped_file_gb", "gpu_util_mean", "first_call",
            "second_calls", "reasoning_chars", "gpu_temp_before_c", "gpu_temp_max_c"}


def schema_check(out: Path) -> list[str]:
    """Compare field names per (file, block) of the dry-run rows with the paper's rows (both reference models).
    A field the paper has and the dry run lacks is a problem, unless it depends on what happened (OPTIONAL)."""
    ref: dict[tuple, set] = {}
    for key, m in registry.load_all().items():
        if not m.raw.get("legacy_results"):
            continue
        for f in OUTPUT_FILES:
            p = HERE / m.raw["legacy_results"] / f
            if p.exists():
                for line in p.read_text().splitlines():
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("model", key) == key:
                        ref.setdefault((f, r.get("block") or "first_" + str(r.get("phase"))), set()).update(r)
    probs, seen = [], 0
    for f in OUTPUT_FILES:
        p = out / f
        if not p.exists():
            continue
        got: dict[str, set] = {}
        for line in p.read_text().splitlines():
            r = json.loads(line)
            got.setdefault(r.get("block") or "first_" + str(r.get("phase")), set()).update(r)
        for blk, keys in got.items():
            want = ref.get((f, blk))
            seen += 1
            if want is None:
                probs.append(f"{f}/{blk}: no rows of this block in the paper's data to compare with")
                continue
            missing = want - keys - OPTIONAL
            if missing:
                probs.append(f"{f}/{blk}: fields missing vs the paper: {sorted(missing)}")
    if not seen:
        probs.append("no rows were written")
    return probs


# ----------------------------------------------------------------------------- main
def list_all() -> None:
    print("Models (bench/models.toml):")
    for k, m in registry.load_all().items():
        s = m.summary()
        print(f"  {k:24s} {s['name']:22s} {s['arch']:5s} {s['params_b']}B/{s['active_params_b']}B active  "
              f"{s['quant']:10s} {s['bytes'] / 1e9:5.2f} GB  spec={s['spec']}  thinking={s['thinking']}")
    print("\nBlocks (--stages takes ids, the part after the dot, or speed / quality / all):")
    for b in BLOCKS:
        need = f"  [needs {', '.join(b.needs)}]" if b.needs else ""
        print(f"  {b.id:24s} {b.group:7s} -> {b.file:16s} {b.what}{need}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="key from bench/models.toml")
    ap.add_argument("--list", action="store_true", help="list models and blocks")
    ap.add_argument("--stages", default="all", help="speed | quality | all | block ids, comma-separated")
    ap.add_argument("--skip", default="", help="block ids to leave out")
    ap.add_argument("--dry-run", action="store_true", help="no LM Studio: fake server, rows to a temp folder")
    ap.add_argument("--check", action="store_true", help="only check the registry entry (and sha256) and exit")
    ap.add_argument("--out", default=None, help="output folder (default results/<key>/; dry run: a temp folder)")
    ap.add_argument("--append", action="store_true", help="allow writing into a folder that already has rows")
    ap.add_argument("--cap-hours", type=float, default=6.0, help="time limit of the cap re-run stage")
    ap.add_argument("--blackbox", action="store_true", help="also run blackbox.py --brake for the whole run")
    ap.add_argument("--registry", default=None, help="another models.toml (for tests)")
    a = ap.parse_args()
    if a.registry:
        registry.TOML = Path(a.registry).resolve()
    if a.list or not a.model:
        list_all()
        return
    m = registry.get(a.model)
    probs = m.problems(sha=a.check)
    if a.check:
        print("OK" if not probs else "\n".join("PROBLEM: " + p for p in probs))
        print("lms", " ".join(m.load_args()))
        return
    ids = [i for i in resolve(a.stages) if i not in (resolve(a.skip) if a.skip else [])]
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    est = estimate(m, ids)

    if a.dry_run:
        out = Path(a.out) if a.out else Path(tempfile.gettempdir()) / "llm-suite-dryrun" / f"{m.key}-{run_id}"
        if (HERE / "results") in out.resolve().parents or out.resolve() == HERE / "results":
            raise SystemExit("a dry run never writes under results/: choose another --out")
        import dryrun
        fake = dryrun.install(out / "dryrun_log.jsonl",
                              no_mtp=set() if m.spec == "mtp" else {m.key})
    else:
        out = Path(a.out) if a.out else m.results_dir
        if probs:
            raise SystemExit("registry entry has problems:\n  " + "\n  ".join(probs))
        sdk_blocks = {"bench2.engine", "bench2.memory", "bench3.kv_quant", "bench3.batch", "bench3.ctx", "bench3.offload",
                      "extra.fa_off", "extra.load_path"}
        if sdk_blocks & set(ids):
            try:
                import lmstudio  # noqa: F401
            except ImportError:
                raise SystemExit("these blocks load models through the LM Studio SDK: run with "
                                 "`uv run -q --with lmstudio python bench/suite.py ...`, or --skip them")
        if {"bench5.power", "bench5.power_spec_off", "bench5.mgsm", "bench6.cap_rerun"} & set(ids):
            import shutil
            if not shutil.which("macmon"):
                raise SystemExit("bench5/bench6 read power and GPU temperature with macmon "
                                 "(brew install vladkens/tap/macmon), or --skip bench5.power,bench5.power_spec_off,"
                                 "bench5.mgsm,bench6.cap_rerun")
        have = [f for f in OUTPUT_FILES if (out / f).exists()]
        if have and not a.append:
            raise SystemExit(f"{out.relative_to(HERE) if HERE in out.parents else out} already has {have}; "
                             "pass --append to add this run's rows (they carry run_id), or --out for another folder")
        fake = None

    r = Runner(m, out, run_id, a.dry_run)
    known = sum(v for v in est.values() if v)
    log(model=m.key, out=str(out), run_id=run_id, dry_run=a.dry_run, blocks=len(ids),
        estimate_hours=round(known / 60, 1), registry_problems=probs or None)
    manifest = out / "suite_runs.jsonl"
    start = {"event": "start", "run_id": run_id, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "dry_run": a.dry_run,
             "model": {"key": m.key, **m.raw}, "blocks": ids, "argv": sys.argv[1:], "env": environment(),
             "inputs": fingerprint(), "estimate_min": {k: round(v, 1) if v else None for k, v in est.items()}}
    with manifest.open("a") as f:
        f.write(json.dumps(start, ensure_ascii=False) + "\n")
    fp = out / "input_fingerprint.txt"
    if not fp.exists():
        fp.write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n" +
                      "".join(f"{h}  {p}\n" for p, h in start["inputs"].items()))

    box = None
    if a.blackbox and not a.dry_run:
        box = subprocess.Popen([sys.executable, str(BENCH / "blackbox.py"), "--brake"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
    done, skipped, stopped = [], {}, None
    import bench2
    try:
        if not a.dry_run:
            subprocess.run([str(bench2.LMS), "server", "start"], capture_output=True)  # not running after a reboot
        r.probe_spec()
        be = None if a.dry_run else backend()
        if be:
            log(backend=be)
        for i in ids:
            b = BY_ID[i]
            why = r.skip_reason(b)
            if why:
                skipped[i] = why
                log(skipped=i, reason=why)
                continue
            log(block_start=i, estimate_min=round(est[i], 1) if est.get(i) else None)
            t0 = time.time()
            try:
                r.run_block(b, a.cap_hours)
                done.append(i)
                log(block_end=i, minutes=round((time.time() - t0) / 60, 1))
            except bench2.Unsafe:
                raise
            except Exception as e:  # e.g. Metal OOM in one load variant: log it, reload the everyday load, go on
                err = {"block": i, "error": f"{type(e).__name__}: {str(e)[:500]}"}
                r.errors.append(err)
                log(block_error=i, error=err["error"])
                try:
                    r.load_default()
                except Exception as e2:
                    log(reload_error=repr(e2)[:300])
    except bench2.Unsafe as e:
        stopped = str(e)
        log(stopped=stopped)
    finally:
        try:
            r.lms("unload", "--all")  # leave the Mac idle
        except Exception:
            pass
        if box:
            box.terminate()
        import bench5
        if bench5.PW is not None:
            bench5.PW.close()
        end = {"event": "end", "run_id": run_id, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "done": done,
               "skipped": skipped, "errors": r.errors, "stopped": stopped, "spec_works": r.spec_ok,
               "backend": None if a.dry_run else backend()}
        if fake:
            end["fake"] = {"requests": fake.n_requests, "loads": fake.n_loads, "real_probes": fake.real_probes}
        with manifest.open("a") as f:
            f.write(json.dumps(end, ensure_ascii=False) + "\n")

    if not a.dry_run:
        res = subprocess.run([sys.executable, str(BENCH / "audit_loads.py"), str(out.relative_to(HERE))],
                             capture_output=True, text=True, cwd=HERE) if HERE in out.parents else None
        if res is not None:
            print(res.stdout[-2000:], res.stderr[-1000:], flush=True)
        log(end=m.key, done=len(done), skipped=len(skipped), errors=len(r.errors), out=str(out))
        return

    # dry run report
    probs_schema = schema_check(out)
    print("\n=== dry run:", m.key, "===")
    print(f"output (temp):  {out}")
    print(f"requests: {fake.n_requests}   model loads: {fake.n_loads}   real system probes: {fake.real_probes}")
    print(f"blocks run: {len(done)}   skipped: {len(skipped)}   errors: {len(r.errors)}")
    for k, v in skipped.items():
        print(f"  skipped {k}: {v}")
    for e in r.errors:
        print(f"  ERROR {e['block']}: {e['error']}")
    print("\nTime estimate for a real run (minutes of requests, loads not included):")
    for i in ids:
        if i in skipped:
            continue
        v = est.get(i)
        print(f"  {i:26s} {('%6.0f' % v) if v else '     ?'}")
    print(f"  {'total':26s} {known / 60:6.1f} h  (+ cap re-run is capped at --cap-hours {a.cap_hours})")
    print("\nSchema check against the paper's rows:", "OK" if not probs_schema else "")
    for p in probs_schema:
        print("  " + p)
    if registry_problems := probs:
        print("\nRegistry entry:", *("  " + p for p in registry_problems), sep="\n")
    sys.exit(1 if (r.errors or [p for p in probs_schema if "missing" in p]) else 0)


if __name__ == "__main__":
    main()
