#!/usr/bin/env python3
"""Power/energy (macmon) and MGSM English-vs-Russian, run the same way for every model.

Blocks
  power  model loaded but idle 30 s, then 3 x 600-token generations and 2 x 8k-token prompts. Every request carries
         the mean power of the samples taken while it ran (chip, GPU, CPU, RAM, whole system), temperatures, fan speed,
         and energy per generated token.
  mgsm   150 MGSM problems (the first 250 GSM8K test problems, translated by humans; fixed seed 42), each asked in
         English and in Russian with the same instruction as GSM8K (700-token cap, thinking off). The order of the two
         languages alternates by problem to balance drift. Paired design -> McNemar.

macmon (https://github.com/vladkens/macmon, Homebrew) samples Apple's power counters without sudo; it runs as one
background process for the whole script and its own CPU cost is about 1%.

Run:  python3 bench5.py --model qwen3.8-27b --mtp on  --out results/bench5.jsonl
      python3 bench5.py --model qwen3.5-9b  --mtp off --out results/qwen3.5-9b/bench5.jsonl
"""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import bench2
import bench4
from bench2 import NON_THINKING, Unsafe, chat, filler, mem, nonce

HERE = Path(__file__).resolve().parents[1]  # repository root (this script lives in bench/)


class Power:
    """One `macmon pipe` process; keeps (time, sample) pairs so each request can average its own window."""

    def __init__(self, interval_ms: int = 500) -> None:
        self.samples: list[tuple[float, dict]] = []
        self.lock = threading.Lock()
        self.proc = subprocess.Popen(["macmon", "pipe", "-i", str(interval_ms)], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            s = {"chip_w": d.get("all_power"), "gpu_w": d.get("gpu_power"), "cpu_w": d.get("cpu_power"),
                 "ram_w": d.get("ram_power"), "sys_w": d.get("sys_power"),
                 "cpu_temp_c": (d.get("temp") or {}).get("cpu_temp_avg"),
                 "gpu_temp_c": (d.get("temp") or {}).get("gpu_temp_avg"),
                 "fan_rpm": sum(f.get("rpm", 0) for f in d.get("fans") or []) / max(len(d.get("fans") or []), 1),
                 "gpu_freq_mhz": d.get("gpu_freq_mhz")}
            with self.lock:
                self.samples.append((time.time(), s))

    def window(self, t0: float, t1: float) -> dict:
        with self.lock:
            xs = [s for t, s in self.samples if t0 <= t <= t1]
        out = {"power_samples": len(xs)}
        for k in ("chip_w", "gpu_w", "cpu_w", "ram_w", "sys_w", "cpu_temp_c", "gpu_temp_c", "fan_rpm", "gpu_freq_mhz"):
            v = [s[k] for s in xs if s.get(k) is not None]
            out[k] = round(sum(v) / len(v), 2) if v else None
        out["gpu_temp_max_c"] = max((s["gpu_temp_c"] for s in xs if s.get("gpu_temp_c")), default=None)
        return out

    def close(self) -> None:
        self.proc.terminate()


PW: Power | None = None
MTP = "on"


def call(body: dict) -> tuple[dict, dict]:
    t0 = time.time()
    data, p = bench2.call(body)
    t1 = time.time()
    p.update(PW.window(t0, t1))
    toks = (data.get("usage") or {}).get("completion_tokens") or 0
    if p.get("chip_w") and toks:
        p["chip_j_per_token"] = round(p["chip_w"] * (t1 - t0) / toks, 3)
    if p.get("sys_w") and toks:
        p["sys_j_per_token"] = round(p["sys_w"] * (t1 - t0) / toks, 3)
    return data, p


def rec(block: str, meta: dict, data: dict, probe: dict, extra: dict | None = None) -> dict:
    return bench4.rec(block, {"mtp": MTP, **meta}, data, probe, extra)


def b_power() -> None:
    time.sleep(10)
    t0 = time.time()
    time.sleep(30)
    idle = PW.window(t0, time.time())
    rec("power", {"kind": "idle_loaded", "wall_s": 30.0},
               {"usage": {}, "choices": [{"message": {"content": ""}, "finish_reason": None}]}, idle)
    for i in range(3):
        data, p = call(chat(bench4.LONG, max_tokens=600))
        rec("power", {"kind": "decode", "i": i}, data, p)
    for i in range(2):
        data, p = call(chat("Одним словом: о чём текст?", sys_prompt=nonce() + filler(8192), max_tokens=8))
        rec("power", {"kind": "prefill", "i": i}, data, p)


INSTR = {"en": "\n\nSolve step by step. End with a line 'Answer: <number>'.",
         "ru": "\n\nРеши по шагам. В конце напиши строку 'Ответ: <число>'."}


def b_mgsm() -> None:
    for j, q in enumerate(bench4.load_set("mgsm")):
        for lang in (("en", "ru") if j % 2 == 0 else ("ru", "en")):
            data, p = call(chat(q[f"question_{lang}"] + INSTR[lang], mode=NON_THINKING, max_tokens=700))
            pred = bench4.last_number(bench4.text_of(data))
            gold = str(q["answer"])
            rec("mgsm", {"q": q["id"], "lang": lang, "thinking": "off"}, data, p,
                       {"gold": gold, "pred": pred, "auto_ok": bench4.same_number(pred, gold)})


BLOCKS = {"power": b_power, "mgsm": b_mgsm}


def main() -> None:
    global PW, MTP
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default="power,mgsm")
    ap.add_argument("--model", default=bench2.MODEL)
    ap.add_argument("--model-bytes", type=int, default=bench2.MODEL_BYTES)
    ap.add_argument("--mtp", choices=("on", "off"), default="on")
    ap.add_argument("--out", default="results/bench5.jsonl")
    a = ap.parse_args()
    bench2.MODEL, bench2.MODEL_BYTES = a.model, a.model_bytes
    bench2.OUT = HERE / a.out
    bench2.OUT.parent.mkdir(parents=True, exist_ok=True)
    MTP = a.mtp
    PW = Power()
    print(json.dumps({"start": time.strftime("%H:%M:%S"), "model": a.model, "mtp": a.mtp, **mem()}), flush=True)
    try:
        bench4.reload(a.mtp == "on")
        bench2.call(chat("Привет", max_tokens=8))  # warm-up after load, not recorded
        for n in a.blocks.split(","):
            print(json.dumps({"block_start": n, "at": time.strftime("%H:%M:%S")}), flush=True)
            try:
                BLOCKS[n]()
            except Unsafe:
                raise
            except Exception as e:
                print(json.dumps({"block_error": n, "error": f"{type(e).__name__}: {str(e)[:300]}"}), flush=True)
                bench4.reload(a.mtp == "on")
    except Unsafe as e:
        print(json.dumps({"stopped": str(e)}), flush=True)
    finally:
        PW.close()
        print(json.dumps({"end": time.strftime("%H:%M:%S"), **mem()}), flush=True)


if __name__ == "__main__":
    main()
