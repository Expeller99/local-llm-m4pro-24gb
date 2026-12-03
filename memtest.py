#!/usr/bin/env python3
"""Hypothesis test: is Qwen3.8-27B slow on a 24 GB Mac because of memory pressure?

For each load configuration it reloads the model through the LM Studio SDK,
runs the same decode and prefill workloads, and records alongside each run:
  - page-in / swap-in / swap-out rates from vm_stat during the request,
  - llama-server footprint split into dirty memory vs. mmapped (evictable) file,
  - free memory % and swap used.

Run:  uv run --with lmstudio python memtest.py
Writes results/memtest.jsonl.
"""
from __future__ import annotations

import json
import random
import re
import string
import subprocess
import time
import urllib.request
from pathlib import Path

import lmstudio as lms
from lmstudio import LlmLoadModelConfig

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "memtest.jsonl"
URL = "http://localhost:1234/api/v0/chat/completions"
MODEL = "qwen3.8-27b"
LESSON = ("Составь краткий план урока экономики для 10 класса на 40 минут по теме "
          "«Спрос и предложение»: цель, 4 этапа с минутами, одно задание для класса. Без лишнего.")
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}

GB27 = 14_352_911_264
# name -> (LM Studio model key, load config, GGUF size in bytes)
SUITES = {
    "memory": {
        # LM Studio defaults: weights mmapped from the GGUF file (clean, evictable pages).
        "A_default_mmap": (MODEL, dict(context_length=32768, try_mmap=True, keep_model_in_memory=True), GB27),
        # Weights copied into process memory instead of mmapped.
        "B_no_mmap": (MODEL, dict(context_length=32768, try_mmap=False, keep_model_in_memory=True), GB27),
        # B plus a smaller footprint: 16k context and 8-bit KV cache.
        "C_no_mmap_ctx16k_kvq8": (MODEL, dict(context_length=16384, try_mmap=False, keep_model_in_memory=True,
                                              llama_k_cache_quantization_type="q8_0",
                                              llama_v_cache_quantization_type="q8_0"), GB27),
    },
    # Same architecture (qwen35), ~6x smaller: no memory pressure. Separates
    # "kernels/quant format are slow" from "memory pressure makes it slow".
    "controls": {
        "D_4b_iq4xs": ("QWEN4B_IQ4XS", dict(context_length=32768), 2_480_000_000),
        "E_4b_q4km": ("QWEN4B_Q4KM", dict(context_length=32768), 2_740_000_000),
    },
}


def vm() -> dict[str, int]:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    vals = {}
    for key in ("Pageins", "Swapins", "Swapouts"):
        m = re.search(rf"{key}:\s+(\d+)", out)
        vals[key] = int(m.group(1)) if m else 0
    return vals


def mem() -> dict:
    snap = {}
    mp = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage:\s*(\d+)%", mp)
    if m:
        snap["mem_free_pct"] = int(m.group(1))
    sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", sw)
    if m:
        snap["swap_used_mb"] = float(m.group(1))
    return snap


def footprint() -> dict:
    pids = subprocess.run(["pgrep", "-f", "backends/llama.cpp.*llama-server"],
                          capture_output=True, text=True).stdout.split()
    if not pids:
        return {}
    out = subprocess.run(["footprint", "-p", pids[-1]], capture_output=True, text=True).stdout
    res = {}
    m = re.search(r"Footprint:\s*([\d.]+)\s*(MB|GB)", out)
    if m:
        res["phys_footprint_gb"] = float(m.group(1)) / (1024 if m.group(2) == "MB" else 1)
    m = re.search(r"([\d.]+)\s*(KB|MB|GB|B)\s+([\d.]+)\s*(KB|MB|GB|B)\s+\S+\s+\S+\s+\d+\s+mapped file", out)
    if m:
        unit = {"B": 1 / 2**30, "KB": 1 / 2**20, "MB": 1 / 2**10, "GB": 1}
        res["mapped_file_clean_gb"] = float(m.group(3)) * unit[m.group(4)]
    return res


class Unsafe(RuntimeError):
    pass


def guard() -> None:
    """Stop before a request if the Mac is close to running out of RAM, swap or disk."""
    m = mem()
    free_disk_gb = int(subprocess.run(["df", "-g", "/System/Volumes/Data"], capture_output=True,
                                      text=True).stdout.splitlines()[-1].split()[3])
    if m.get("mem_free_pct", 100) < 3 or m.get("swap_used_mb", 0) > 30000 or free_disk_gb < 25:
        raise Unsafe(f"safety stop: {m}, disk free {free_disk_gb} GB")


def call(body: dict) -> tuple[dict, float, dict]:
    guard()
    v0 = vm()
    t0 = time.time()
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.loads(r.read())
    wall = time.time() - t0
    v1 = vm()
    rates = {f"{k.lower()}_per_s": round((v1[k] - v0[k]) / wall, 1) for k in v0}
    rates["pagein_mb_per_s"] = round(rates["pageins_per_s"] * 16 / 1024, 1)
    return data, wall, rates


def nonce() -> str:
    return "[run " + "".join(random.choices(string.ascii_lowercase, k=12)) + "] "


def run(variant: str, kind: str, i: int, body: dict) -> None:
    size = body.pop("_size")
    data, wall, rates = call(body)
    s, u = data.get("stats", {}), data.get("usage", {})
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "variant": variant, "kind": kind, "i": i,
           "wall_s": round(wall, 2), "decode_tps": s.get("tokens_per_second"),
           "ttft_s": s.get("time_to_first_token"), "prompt_tokens": u.get("prompt_tokens"),
           "completion_tokens": u.get("completion_tokens"), **rates, **mem(), **footprint()}
    row["model"] = body["model"]
    row["model_bytes"] = size
    if row["decode_tps"]:
        # Each generated token streams (roughly) all weights once: achieved bandwidth.
        row["effective_bw_gbs"] = round(size * row["decode_tps"] / 1e9, 1)
    if row["ttft_s"] and row["prompt_tokens"]:
        row["prefill_tps"] = round(row["prompt_tokens"] / row["ttft_s"], 2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=list(SUITES), default="memory")
    ap.add_argument("--keys", default="", help="override model keys, e.g. QWEN4B_IQ4XS=qwen3.5-4b@iq4_xs")
    a = ap.parse_args()
    keys = dict(kv.split("=", 1) for kv in a.keys.split(",") if kv)
    filler = (HERE.parents[1] / "docs" / "HARNESS_PLAN.md").read_text()[:4000]
    with lms.Client() as client:
        for name, (key, cfg, size) in SUITES[a.suite].items():
            key = keys.get(key, key)
            for m in client.llm.list_loaded():
                m.unload()
            time.sleep(3)
            t0 = time.time()
            client.llm.load_new_instance(key, config=LlmLoadModelConfig(gpu={"ratio": 1.0}, **cfg))
            load_s = round(time.time() - t0, 1)
            print(json.dumps({"variant": name, "model": key, "load_s": load_s, **footprint(), **mem()}), flush=True)
            time.sleep(5)
            for i in range(3):
                run(name, "decode", i, {"model": key, "_size": size, "max_tokens": 300, "reasoning_effort": "none",
                                        **SAMPLING, "messages": [{"role": "user", "content": nonce() + LESSON}]})
            for i in range(2):
                run(name, "prefill", i, {"model": key, "_size": size, "max_tokens": 8, "reasoning_effort": "none",
                                         **SAMPLING, "messages": [
                                             {"role": "system", "content": nonce() + filler},
                                             {"role": "user", "content": "Одним словом: о чём текст?"}]})


if __name__ == "__main__":
    main()
