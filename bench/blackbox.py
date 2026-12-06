#!/usr/bin/env python3
"""Flight recorder for long benchmark runs: one JSON line every 10 s, flushed to disk, whether or not a test is running.

Why: on 3 Dec at ~18:25 the Mac went down hard (no panic report, no thermal warning, the system log just stops) while
no benchmark was running and the 27B model sat loaded in memory. Nothing recorded temperatures or memory at that
moment, so the cause could not be told apart (heat or memory/swap freeze). This file makes the next one diagnosable.

Each line: time; GPU/CPU temperature, fan, chip/system watts (macmon, no sudo); free RAM, swap, memory pressure;
power source, battery, energy mode, thermal warning (pmset); lid state; load average; which benchmark scripts run.
Output: results/blackbox.jsonl (append; fsync after every line, so a hard power-off loses at most one sample).

Optional emergency brake (--brake, off by default): if the GPU stays at or above --brake-gpu-c for 3 samples in a row,
or free RAM is at or below 3 % with swap above 25 GB, it runs `lms unload --all` once (stops generation, frees the
model's memory) and logs the event. Benchmarks then fail their current request and their own guards take over.

Run:  nice -n 10 python3 blackbox.py [--interval 10] [--brake --brake-gpu-c 102]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import bench2

HERE = Path(__file__).resolve().parents[1]  # repository root (this script lives in bench/)
OUT = HERE / "results" / "blackbox.jsonl"
SCRIPTS = ("bench.py", "bench2.py", "bench3.py", "bench4.py", "bench5.py", "bench6.py", "run_9b.py", "suite.py",
           "ctx_boundary_cli.py", "slots_test.py", "jupyter-nbconvert")


def lid_closed() -> bool:
    out = subprocess.run(["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"], capture_output=True, text=True).stdout
    return '"AppleClamshellState" = Yes' in out


def running_scripts() -> list[str]:
    out = subprocess.run(["ps", "-Ao", "command="], capture_output=True, text=True).stdout
    return sorted({s for line in out.splitlines() for s in SCRIPTS if s in line and "blackbox.py" not in line})


def pressure() -> int | None:
    """kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical."""
    r = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True)
    return int(r.stdout) if r.stdout.strip().isdigit() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=10, help="seconds between samples")
    ap.add_argument("--brake", action="store_true", help="unload the model in an emergency (off by default)")
    ap.add_argument("--brake-gpu-c", type=float, default=102.0)
    a = ap.parse_args()
    mac = subprocess.Popen(["macmon", "pipe", "-i", str(a.interval * 1000)], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True)
    hot_streak, braked = 0, False
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("a") as f:
        f.write(json.dumps({"ts": time.strftime("%FT%T"), "event": "start", "pid": os.getpid(),
                            "brake": a.brake, "brake_gpu_c": a.brake_gpu_c}) + "\n")
        f.flush(); os.fsync(f.fileno())
        for line in mac.stdout:  # one line per interval; macmon averages over it
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t = d.get("temp") or {}
            fans = d.get("fans") or []
            r = {"ts": time.strftime("%FT%T"),
                 "gpu_temp_c": t.get("gpu_temp_avg"), "cpu_temp_c": t.get("cpu_temp_avg"),
                 "fan_rpm": round(sum(x.get("rpm", 0) for x in fans) / len(fans)) if fans else None,
                 "chip_w": d.get("all_power"), "gpu_w": d.get("gpu_power"), "sys_w": d.get("sys_power"),
                 **bench2.mem(), "vm_pressure": pressure(), "lid_closed": lid_closed(),
                 "load1": round(os.getloadavg()[0], 1), "running": running_scripts()}
            hot = (r["gpu_temp_c"] or 0) >= a.brake_gpu_c
            hot_streak = hot_streak + 1 if hot else 0
            starving = (r.get("mem_free_pct") or 100) <= 3 and (r.get("swap_used_mb") or 0) > 25_000
            if a.brake and not braked and (hot_streak >= 3 or starving):
                subprocess.run([str(bench2.LMS), "unload", "--all"], capture_output=True)
                braked = True
                r["event"] = f"brake: lms unload --all ({'GPU hot' if hot_streak >= 3 else 'memory'})"
            elif braked and not hot and not starving:
                braked = False  # re-arm once things are back to normal
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())


if __name__ == "__main__":
    main()
