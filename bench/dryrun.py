#!/usr/bin/env python3
"""Dry run: a stand-in for LM Studio, macmon and the clock, so the whole suite runs in a minute without loading anything.

What is replaced (only inside the dry-run process):
  - HTTP to the LM Studio server: a fake answer is built from the request (plausible usage/stats fields, tool calls
    when tools are offered, JSON when a schema is asked, draft-token counts when speculative decoding is "loaded").
    The server URL is also pointed at an unreachable host, so a request that slipped past the fake would fail, not
    reach LM Studio.
  - the `lms` CLI (load / unload / ps / server start) and the `lmstudio` Python SDK: they act on a fake list of
    loaded models, so the suite's own checks (served context, parallel slots) run as in a real run.
  - macmon (power, temperatures) and the system probes that are slow to call thousands of times (memory_pressure,
    vm_stat, ioreg, footprint, pmset): fixed values. Each real probe is called once at the start to show it works.
  - time.sleep: returns at once.
Everything else (prompt building, scoring, HumanEval test execution, JSONL writing) is the real code.

Also usable for the original scripts, to see exactly which requests and loads they would make:
    python3 bench/dryrun.py bench4.py --blocks gsm8k        # rows -> $TMPDIR/llm-suite-dryrun/legacy/, log of requests
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import runpy
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.request
from pathlib import Path

BENCH = Path(__file__).resolve().parent
FAKE_LMS = Path("/dryrun/bin/lms")
FAKE_URL = "http://dryrun.invalid:1234/api/v0/chat/completions"
_real_run = subprocess.run
_real_sleep = time.sleep


class FakeLMStudio:
    """Loaded-model state shared by the fake CLI, the fake SDK and the fake server."""

    def __init__(self, log_path: Path, no_mtp: set[str] = frozenset()) -> None:
        self.loaded: list[dict] = []
        self.no_mtp = set(no_mtp)
        self.log_path = log_path
        self.n_requests = 0
        self.n_loads = 0
        self.lock = threading.Lock()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_f = log_path.open("a")

    def log(self, **kw) -> None:
        with self.lock:
            self.log_f.write(json.dumps({"t": round(time.time(), 3), **kw}, ensure_ascii=False) + "\n")
            self.log_f.flush()

    # ------------------------------------------------------------------ lms CLI
    def lms(self, args: list[str]) -> tuple[int, str, str]:
        self.log(lms=args)
        if not args:
            return 0, "", ""
        cmd = args[0]
        if cmd == "unload":
            self.loaded = []
            return 0, "", ""
        if cmd == "ps":
            return 0, json.dumps([{"modelKey": m["key"], "identifier": m["key"], "contextLength": m["ctx"],
                                   "parallel": m["parallel"]} for m in self.loaded]), ""
        if cmd == "load":
            key = args[1]
            ctx = int(args[args.index("-c") + 1]) if "-c" in args else 4096
            par = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 4
            mtp = "--speculative-draft-mtp" in args
            if mtp and key in self.no_mtp:
                return 1, "", "Error: MTP speculative decoding requires a GGUF model with a bundled supported MTP head.\n"
            self.n_loads += 1
            self.loaded = [{"key": key, "ctx": ctx, "parallel": par,
                            "spec": mtp or "--speculative-draft-simple" in args}]
            return 0, f"Model loaded: {key}\n", ""
        return 0, "", ""  # server start, version, ...

    # ------------------------------------------------------------------ server
    def answer(self, body: dict) -> dict:
        with self.lock:
            self.n_requests += 1
        msgs = body.get("messages") or []
        text = " ".join(str(m.get("content") or "") for m in msgs)
        prompt_tokens = max(1, int(len(text) / 2.75))
        cap = int(body.get("max_tokens") or 600)
        h = int(hashlib.md5(text[-300:].encode()).hexdigest(), 16)
        cut = h % 9 == 0  # about one answer in nine hits the cap, so the cap re-run stage has work to do
        n_out = cap if cut else min(cap, 40 + h % 30)
        thinking = body.get("reasoning_effort") != "none"
        msg: dict = {"role": "assistant", "content": ""}
        last = msgs[-1] if msgs else {}
        if body.get("tools") and last.get("role") == "user" and h % 5:
            fn = body["tools"][h % len(body["tools"])]["function"]
            msg["tool_calls"] = [{"id": f"call_{h % 10**6}", "type": "function",
                                  "function": {"name": fn["name"], "arguments": json.dumps({"query": "dry run"})}}]
        elif body.get("response_format"):
            msg["content"] = json.dumps({"tasks": [{"task": f"t{i}", "owner": "A", "due": "2026-12-05"} for i in range(5)]})
        else:
            letter = "ABCD"[h % 4]
            msg["content"] = (f"Dry run.\n```python\ndef f():\n    return {h % 10}\n```\nAnswer: {h % 100}\n"
                              f"Ответ: {h % 100}\n{letter}")
        if thinking:
            msg["reasoning_content"] = "dry-run reasoning " * 5
        loaded = self.loaded[0] if self.loaded else {}
        draft = {}
        if loaded.get("spec"):
            draft = {"total_draft_tokens_count": n_out // 2, "accepted_draft_tokens_count": n_out // 3}
        ttft = round(prompt_tokens / 500 + 0.05, 4)
        tps = 20.0 + h % 7
        self.log(request={k: v for k, v in body.items() if k != "messages"}, prompt_chars=len(text),
                 n_messages=len(msgs), loaded=loaded.get("key"))
        return {"id": f"dry-{h % 10**8}", "object": "chat.completion", "model": body.get("model"),
                "choices": [{"index": 0, "message": msg, "finish_reason": "length" if cut else
                             ("tool_calls" if msg.get("tool_calls") else "stop")}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n_out, "total_tokens": prompt_tokens + n_out,
                          "completion_tokens_details": {"reasoning_tokens": 25 if thinking else 0}, **draft},
                "stats": {"time_to_first_token": ttft, "tokens_per_second": tps, "generation_time": round(n_out / tps, 3)}}


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class FakePower:
    """bench5.Power without macmon: fixed watts and temperatures."""

    def __init__(self, interval_ms: int = 500) -> None:
        self.lock = threading.Lock()
        self.samples = [(time.time() + k, {"gpu_temp_c": 55.0}) for k in range(-3, 1)]

    def window(self, t0: float, t1: float) -> dict:
        return {"power_samples": 4, "chip_w": 25.0, "gpu_w": 20.0, "cpu_w": 3.0, "ram_w": 1.0, "sys_w": 35.0,
                "cpu_temp_c": 55.0, "gpu_temp_c": 55.0, "fan_rpm": 0.0, "gpu_freq_mhz": 1500.0, "gpu_temp_max_c": 56.0}

    def close(self) -> None:
        pass


def _fake_sdk(fake: FakeLMStudio) -> types.ModuleType:
    mod = types.ModuleType("lmstudio")

    class LlmLoadModelConfig:
        def __init__(self, **kw) -> None:
            self.kw = kw

    class _Handle:
        def __init__(self, m: dict) -> None:
            self.m = m

        def get_context_length(self) -> int:
            return self.m["ctx"]

        def unload(self) -> None:
            fake.log(sdk="unload", key=self.m["key"])
            fake.loaded = [x for x in fake.loaded if x is not self.m]

    class _LLM:
        def list_loaded(self):
            return [_Handle(m) for m in fake.loaded]

        def load_new_instance(self, key: str, config: LlmLoadModelConfig | None = None):
            kw = config.kw if config else {}
            fake.log(sdk="load", key=key, config={k: v for k, v in kw.items()})
            fake.n_loads += 1
            fake.loaded = [{"key": key, "ctx": kw.get("context_length") or 4096, "parallel": 4, "spec": False}]
            return _Handle(fake.loaded[0])

    class Client:
        def __init__(self, *a, **k) -> None:
            self.llm = _LLM()

        def __enter__(self):
            return self

        def __exit__(self, *a) -> None:
            pass

    mod.Client, mod.LlmLoadModelConfig = Client, LlmLoadModelConfig
    return mod


RESULTS = BENCH.parent / "results"


def _no_results_writes() -> None:
    """Safety net: in a dry run nothing may be written under results/ (fake rows next to real ones)."""
    import builtins
    real_path_open, real_open = Path.open, builtins.open

    def check(path, mode) -> None:
        if any(c in str(mode) for c in "wax+"):
            p = Path(path).resolve()
            if p == RESULTS or RESULTS in p.parents:
                raise RuntimeError(f"dry run tried to write under results/: {p}")

    def path_open(self, mode="r", *a, **kw):
        check(self, mode)
        return real_path_open(self, mode, *a, **kw)

    def open_(file, mode="r", *a, **kw):
        if isinstance(file, (str, os.PathLike)):
            check(file, mode)
        return real_open(file, mode, *a, **kw)

    Path.open, builtins.open = path_open, open_


def install(log_path: Path, no_mtp: set[str] = frozenset()) -> FakeLMStudio:
    """Patch everything listed in the module docstring. Call before importing the bench modules' work starts."""
    sys.path.insert(0, str(BENCH))
    _no_results_writes()
    fake = FakeLMStudio(log_path, no_mtp)
    import bench2  # noqa: E402  (imported here so the real probes can be tried once)

    real_probe = {}
    for name in ("mem", "vm", "gpu_util", "footprint"):
        try:
            v = getattr(bench2, name)()
            real_probe[name] = "ok" if v is not None else "none"
        except Exception as e:  # a probe that fails here would fail in a real run too: say so
            real_probe[name] = f"FAILED: {type(e).__name__}: {e}"
    fake.log(real_probes=real_probe)
    fake.real_probes = real_probe

    def urlopen(req, timeout=None, **kw):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "dryrun.invalid" not in url and ":1234" not in url:
            raise RuntimeError(f"dry run: no network ({url})")
        body = json.loads(req.data.decode())
        return _Resp(json.dumps(fake.answer(body)).encode())

    def run(cmd, *a, **kw):
        if isinstance(cmd, (list, tuple)) and cmd and (str(cmd[0]).endswith("lms") or str(cmd[0]) == str(FAKE_LMS)):
            code, out, err = fake.lms([str(x) for x in cmd[1:]])
            if not kw.get("text") and not kw.get("universal_newlines"):
                out, err = out.encode(), err.encode()
            return subprocess.CompletedProcess(cmd, code, out, err)
        return _real_run(cmd, *a, **kw)

    urllib.request.urlopen = urlopen
    subprocess.run = run
    time.sleep = lambda s: None
    sys.modules["lmstudio"] = _fake_sdk(fake)

    bench2.URL, bench2.LMS = FAKE_URL, FAKE_LMS
    bench2.mem = lambda: {"mem_free_pct": 40, "swap_used_mb": 1000.0, "disk_free_gb": 100, "power_ac": True,
                          "battery_pct": 100, "power_mode": 2, "thermal_warning": False}
    bench2.power = lambda: {"power_ac": True, "battery_pct": 100, "power_mode": 2, "thermal_warning": False}
    bench2.vm = lambda: {"Pageins": 0, "Swapins": 0, "Swapouts": 0}
    bench2.gpu_util = lambda: 95
    bench2.footprint = lambda: {"server_footprint_gb": 10.0, "server_mapped_file_gb": 0.1}
    import bench  # noqa: E402
    bench.URL = FAKE_URL
    bench.LMS_CANDIDATES = [FAKE_LMS]
    bench.lms = lambda: str(FAKE_LMS)
    bench.mem_snapshot = lambda: {"mem_free_pct": 40, "swap_used_mb": 1000.0}
    import bench5  # noqa: E402
    bench5.Power = FakePower
    return fake


LEGACY = ("bench.py", "bench2.py", "bench3.py", "bench4.py", "bench5.py")  # scripts whose main() can be redirected


def main() -> None:
    """python3 bench/dryrun.py <script.py> [its args]: run an original bench script's main() against the fakes.
    Only the scripts in LEGACY: the others (bench6, slots_test, ctx_boundary_cli, run_9b) choose result paths
    themselves; run them through `suite.py <model> --dry-run` instead."""
    if len(sys.argv) < 2 or Path(sys.argv[1]).name not in LEGACY:
        raise SystemExit(f"usage: python3 bench/dryrun.py {{{','.join(LEGACY)}}} [args]")
    name = Path(sys.argv[1]).name
    out = Path(tempfile.gettempdir()) / "llm-suite-dryrun" / "legacy"
    fake = install(out / "dryrun_log.jsonl", no_mtp={"qwen3.5-9b"})
    import importlib
    import bench, bench2  # noqa: E401,E402
    mod = importlib.import_module(name[:-3])  # bench4 sets bench2.OUT at import: redirect after it
    bench2.OUT = out / ("bench4.jsonl" if name == "bench4.py" else "bench2.jsonl")
    bench.OUT = out / "runs.jsonl"
    sys.argv = [name] + sys.argv[2:] + (["--out", str(out / "bench5.jsonl")] if name == "bench5.py" else [])
    random.seed(0)
    mod.main()
    print(json.dumps({"dry_run": name, "requests": fake.n_requests, "loads": fake.n_loads, "out": str(out)}))


if __name__ == "__main__":
    main()
