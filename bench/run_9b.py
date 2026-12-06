#!/usr/bin/env python3
"""Run the same benchmark suite as for Qwen3.8-27B on a second model (default: Qwen3.5-9B Q4_K_M).

Kept as the exact script of the paper's 9B run. For any other model use bench/suite.py <key> (registry:
bench/models.toml), which generalises this file.

Reuses bench.py, bench2.py, bench3.py and bench4.py unchanged: only the model key, the model size
(for the bandwidth estimate) and the output folder are swapped at import time. Every row gets a
"model" field. Output goes to results/<model>/ so the 27B files are never touched.

MTP: the 27B GGUF ships MTP layers; a smaller model may not. Before the MTP blocks the script loads
the model with MTP on and checks whether any draft tokens were proposed. If none, the MTP blocks are
skipped (logged as "skipped") and every load uses the plain configuration.

Order mirrors run_all.sh + run_extra.sh:
  bench2  decode_repeat, decode_length, prefill_sizes, prefix_cache, tools, quality, thinking, engine
  bench3  mtp_prefill*, mtp_tune*, prefix_reuse, kv_quant, batch, ctx, offload, sustained   (*MTP only)
  bench   decode, prefill, tools, thinking, mtp_off*
  bench2  memory
  bench4  all blocks (llamabench ... parallel)
  fa_off  flash attention on/off at 32k (OOMed on the 27B)
  load_path  slots_test.py: CLI vs SDK load path
  ctx_cli  ctx_boundary_cli.py 48,64,96,128: largest usable context with the CLI load
At the end the default model (qwen3.8-27b, MTP on, ctx 32k) is loaded back.

Run:  caffeinate -is uv run -q --with lmstudio python run_9b.py [--model qwen3.5-9b --model-bytes 5680522464]
"""
from __future__ import annotations

import argparse
import json
import runpy
import subprocess
import time
import types
from pathlib import Path

import bench
import bench2
import bench3
import bench4

HERE = Path(__file__).resolve().parents[1]  # repository root (this script lives in bench/)
DEFAULT_MODEL = "qwen3.8-27b"


def log(**kw) -> None:
    print(json.dumps({"at": time.strftime("%H:%M:%S"), **kw}, ensure_ascii=False), flush=True)


def lms(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(bench2.LMS), *args], capture_output=True, text=True)


def loaded_keys() -> list[str]:
    r = lms("ps", "--json")
    try:
        return [m.get("modelKey") or m.get("identifier") or "" for m in json.loads(r.stdout)]
    except Exception:
        return []


class Runner:
    def __init__(self, model: str, model_bytes: int, out: Path) -> None:
        self.model, self.out = model, out
        self.mtp: bool | None = None
        out.mkdir(parents=True, exist_ok=True)
        bench2.MODEL, bench2.MODEL_BYTES = model, model_bytes
        bench3.MODEL = model
        bench.MODEL = model
        bench2.OUT = out / "bench2.jsonl"
        bench.OUT = out / "runs.jsonl"
        orig_record = bench2.record

        def record(block, meta, data, probe, extra=None):
            return orig_record(block, {"model": model, "mtp_available": self.mtp, **meta}, data, probe, extra)
        bench2.record = bench3.record = record
        orig_bench_record = bench.record

        def bench_record(phase, extra, data, wall):
            return orig_bench_record(phase, {"model": model, "mtp_available": self.mtp, **extra}, data, wall)
        bench.record = bench_record
        bench2.lms_load = bench3.lms_load = self.load_default
        bench3.lms_load_flags = self.load_flags
        bench4.reload = bench.reload = lambda mtp, parallel=1: self.load_flags(*self.mtp_flag(mtp), parallel=parallel)

    def mtp_flag(self, on: bool) -> list[str]:
        if self.mtp is False:
            return []
        return ["--speculative-draft-mtp" if on else "--no-speculative-draft-mtp"]

    def load_flags(self, *flags: str, ctx: int = 32768, parallel: int = 1) -> float:
        lms("unload", "--all")
        t0 = time.time()
        r = lms("load", self.model, "-c", str(ctx), "--gpu", "max", "--parallel", str(parallel), *flags, "-y")
        if r.returncode != 0 and flags:
            log(load_failed=list(flags), stderr=r.stderr[-400:], retry="no flags")
            r = lms("load", self.model, "-c", str(ctx), "--gpu", "max", "--parallel", str(parallel), "-y")
        if r.returncode != 0:
            raise RuntimeError(f"cannot load {self.model}: {r.stderr[-400:]}")
        time.sleep(3)
        return round(time.time() - t0, 1)

    def load_default(self, ctx: int = 32768) -> None:
        self.load_flags(*self.mtp_flag(True), ctx=ctx)

    def probe_mtp(self) -> bool:
        self.mtp = None
        self.load_flags("--speculative-draft-mtp")
        data, _ = bench2.call(bench2.chat(bench2.LESSON, max_tokens=200))
        drafts = (data.get("usage") or {}).get("total_draft_tokens_count") or 0
        self.mtp = drafts > 0
        log(mtp_probe=self.mtp, draft_tokens=drafts, loaded=loaded_keys())
        return self.mtp

    def stage(self, name: str, fn) -> None:
        log(stage_start=name)
        try:
            fn()
            log(stage_end=name)
        except bench2.Unsafe as e:
            log(stage_stopped=name, reason=str(e))
            raise
        except Exception as e:  # keep going with the next stage, but leave a trace
            log(stage_error=name, error=repr(e)[:500])

    def blocks(self, mod, names: list[str]):
        def run() -> None:
            for n in names:
                log(block_start=f"{mod.__name__}.{n}")
                try:
                    mod.BLOCKS[n]()
                    log(block_end=f"{mod.__name__}.{n}")
                except bench2.Unsafe:
                    raise
                except Exception as e:  # e.g. Metal OOM in one load variant: log it, reload default, go on
                    log(block_error=f"{mod.__name__}.{n}", error=repr(e)[:500])
                    try:
                        self.load_default()
                    except Exception as e2:
                        log(reload_error=repr(e2)[:300])
        return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--model-bytes", type=int, default=5_680_522_464)
    ap.add_argument("--stages", default="bench2,bench3,bench,memory,bench4,fa_off,load_path,ctx_cli")
    ap.add_argument("--ctx-sizes", default="48,64,96,128", help="ctx_cli stage sizes in k tokens")
    a = ap.parse_args()
    out = HERE / "results" / a.model
    r = Runner(a.model, a.model_bytes, out)
    stages = a.stages.split(",")
    log(start=a.model, out=str(out.relative_to(HERE)), stages=stages, **bench2.mem())
    try:
        try:
            mtp = r.probe_mtp()
        except bench2.Unsafe:
            raise
        except Exception as e:
            log(probe_error=repr(e)[:500])
            raise
        if "bench2" in stages:
            r.stage("bench2", r.blocks(bench2, ["decode_repeat", "decode_length", "prefill_sizes", "prefix_cache",
                                               "tools", "quality", "thinking", "engine"]))
        if "bench3" in stages:
            b3 = (["mtp_prefill", "mtp_tune"] if mtp else []) + ["prefix_reuse", "kv_quant", "batch", "ctx",
                                                                 "offload", "sustained"]
            if not mtp:
                log(skipped=["bench3.mtp_prefill", "bench3.mtp_tune"], reason="model proposes no MTP drafts")
            r.stage("bench3", r.blocks(bench3, b3))
        if "bench" in stages:
            phases = ["decode", "prefill", "tools", "thinking"] + (["mtp_off"] if mtp else [])

            def run_bench() -> None:
                random_seed_and_run(phases, "mtp_on" if mtp else "no_mtp")
            r.stage("bench", run_bench)
        if "memory" in stages:
            r.stage("memory", r.blocks(bench2, ["memory"]))
        if "bench4" in stages:
            bench2.OUT = out / "bench4.jsonl"
            import random
            random.seed(42)
            r.stage("bench4", r.blocks(bench4, list(bench4.BLOCKS)))
        if "fa_off" in stages:
            # Extra point the 27B could not give (FA off at 32k ran its GPU out of memory): does the 9B fit,
            # and what does FA cost/save? ABBA via sdk_variants; an OOM is logged as block_error, run goes on.
            bench2.OUT = out / "bench2.jsonl"
            fa = types.ModuleType("fa")
            fa.BLOCKS = {"engine_fa_off": lambda: bench2.sdk_variants({
                "FA_on_batch512": dict(context_length=32768, flash_attention=True, eval_batch_size=512),
                "FA_off_batch512": dict(context_length=32768, flash_attention=False, eval_batch_size=512),
            }, "engine_fa_off")}
            r.stage("fa_off", r.blocks(fa, ["engine_fa_off"]))
        if "load_path" in stages:
            # slots_test.py: lms CLI (n_slots=1) vs SDK load (n_slots=4) at 32k, ABBA, warm-up row (FINDINGS #7).
            # Runs after the patches above, so it uses this model, this output folder and the "model" field.
            bench2.OUT = out / "bench2.jsonl"
            r.stage("load_path", lambda: runpy.run_path(str(Path(__file__).resolve().parent / "slots_test.py"), run_name="slots_test"))
        if "ctx_cli" in stages:
            # ctx_boundary_cli.py: largest context that loads AND holds an 85%-full prompt via `lms load --parallel 1`.
            # The 27B topped out at 48k; the 9B is tried well beyond that.
            bench2.OUT = out / "bench2.jsonl"

            def ctx_cli() -> None:
                import sys
                saved = sys.argv
                sys.argv = ["ctx_boundary_cli.py", a.ctx_sizes]
                try:
                    runpy.run_path(str(Path(__file__).resolve().parent / "ctx_boundary_cli.py"), run_name="ctx_cli")
                finally:
                    sys.argv = saved
            r.stage("ctx_cli", ctx_cli)
    except bench2.Unsafe as e:
        log(stopped=str(e))
    finally:
        r.mtp = None
        r.model = DEFAULT_MODEL
        try:
            r.load_flags("--speculative-draft-mtp")
        except Exception as e:
            log(restore_error=repr(e)[:300])
        log(end=a.model, restored=loaded_keys(), **bench2.mem())


def random_seed_and_run(phases: list[str], label: str) -> None:
    """bench.main() without argparse: same phase order and sizes as bench.py."""
    import random
    random.seed()
    if "decode" in phases:
        bench.reload(mtp=True)
        bench.phase_decode(5, label)
    if "prefill" in phases:
        bench.phase_prefill({4000: 3, 16000: 3, 32000: 2})
    if "tools" in phases:
        bench.phase_tools(2)
    if "thinking" in phases:
        bench.phase_thinking(2)
    if "mtp_off" in phases:
        bench.reload(mtp=False)
        bench.phase_decode(5, "mtp_off")
        bench.reload(mtp=True)


if __name__ == "__main__":
    main()
