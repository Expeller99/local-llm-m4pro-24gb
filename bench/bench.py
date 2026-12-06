#!/usr/bin/env python3
"""Repeatable benchmark of a local LLM served by LM Studio on a Mac.

Measures decode speed, prompt-processing (prefill) speed, tool-calling
reliability and thinking-mode cost. Writes one JSON line per run to
results/runs.jsonl, with a memory snapshot of the machine at that moment.

Usage:  python3 bench.py [--phases decode,prefill,tools,thinking,mtp_off]
Needs:  LM Studio server on http://localhost:1234 with the model loaded.
Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import random
import string
import subprocess
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # repository root (this script lives in bench/)
OUT = HERE / "results" / "runs.jsonl"
URL = "http://localhost:1234/api/v0/chat/completions"
MODEL = "qwen3.8-27b"
LMS_CANDIDATES = [Path.home() / ".lmstudio/bin/lms",
                  Path("/Applications/LM Studio.app/Contents/Resources/app/.webpack/lms")]

# Author-recommended sampling for Qwen3.8 non-thinking mode (model card). "_thinking" is the marker that
# bench2.prepare() swaps for the model's thinking switch (default: reasoning_effort "none" when off).
NON_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5, "_thinking": "off"}
THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0, "_thinking": "on"}

LESSON = ("Составь краткий план урока экономики для 10 класса на 40 минут по теме "
          "«Спрос и предложение»: цель, 4 этапа с минутами, одно задание для класса. Без лишнего.")

TOOLS = [{"type": "function", "function": {
    "name": "denai_create_task", "description": "Создать задачу в DenAI",
    "parameters": {"type": "object", "properties": {
        "title": {"type": "string"},
        "due": {"type": "string", "description": "Дата в формате ISO 8601"},
        "important": {"type": "boolean"}},
        "required": ["title"]}}},
    {"type": "function", "function": {
        "name": "memory_search", "description": "Найти факты в личной памяти пользователя",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}}]

# (prompt, expected tool, required arg that must be non-empty)
TOOL_CASES = [
    ("Поставь задачу: подготовить план урока по спросу и предложению к 5 декабря 2026, важная.", "denai_create_task", "title"),
    ("Напомни мне задачей купить подарок маме до 20 декабря.", "denai_create_task", "title"),
    ("Что я говорил про любимый формат конспектов? Посмотри в памяти.", "memory_search", "query"),
    ("Создай задачу «проверить домашку 10Б» на завтра, не срочно.", "denai_create_task", "title"),
    ("Найди в моей памяти, какие курсы ВШЭ у меня сейчас идут.", "memory_search", "query"),
]

FILLER_SRC = (HERE.parents[1] / "docs" / "HARNESS_PLAN.md")


def lms() -> str:
    for p in LMS_CANDIDATES:
        if p.exists():
            return str(p)
    raise SystemExit("lms CLI not found")


def mem_snapshot() -> dict:
    snap = {}
    try:
        mp = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout
        line = [l for l in mp.splitlines() if "free percentage" in l][-1]
        snap["mem_free_pct"] = int(line.rsplit(":", 1)[1].strip().rstrip("%"))
    except Exception:
        pass
    try:
        sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        used = sw.split("used = ")[1].split("M")[0]
        snap["swap_used_mb"] = float(used)
    except Exception:
        pass
    return snap


def call(body: dict, timeout: int = 1200) -> tuple[dict, float]:
    from bench2 import guard, prepare, unthink  # same safety stop as the extended suite (RAM, swap, disk, battery)
    guard()
    req = urllib.request.Request(URL, data=json.dumps(prepare(body)).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = unthink(json.loads(r.read()))
    return data, time.time() - t0


def nonce() -> str:
    # Unique prefix so LM Studio cannot reuse a cached prompt prefix between runs.
    return "[run " + "".join(random.choices(string.ascii_lowercase, k=12)) + "] "


def record(phase: str, extra: dict, data: dict, wall: float) -> None:
    stats = data.get("stats", {})
    usage = data.get("usage", {})
    msg = data["choices"][0]["message"]
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "phase": phase, **extra,
        "wall_s": round(wall, 2),
        "ttft_s": stats.get("time_to_first_token"),
        "decode_tps": stats.get("tokens_per_second"),
        "gen_s": stats.get("generation_time"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "draft_total": usage.get("total_draft_tokens_count"),
        "draft_accepted": usage.get("accepted_draft_tokens_count"),
        "finish": data["choices"][0].get("finish_reason"),
        "content": (msg.get("content") or "")[:4000],
        "tool_calls": msg.get("tool_calls"),
        **mem_snapshot(), **__import__("bench2").power(),
    }
    if row["ttft_s"] and row["prompt_tokens"]:
        row["prefill_tps"] = round(row["prompt_tokens"] / row["ttft_s"], 2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    short = {k: row.get(k) for k in ("phase", "decode_tps", "prefill_tps", "ttft_s", "prompt_tokens",
                                       "completion_tokens", "mem_free_pct", "swap_used_mb")}
    print(json.dumps({**extra, **short}, ensure_ascii=False), flush=True)


def phase_decode(n: int, label: str) -> None:
    for i in range(n):
        body = {"model": MODEL, "messages": [{"role": "user", "content": nonce() + LESSON}],
                "max_tokens": 400, **NON_THINKING}
        data, wall = call(body)
        record("decode", {"variant": label, "i": i}, data, wall)


def phase_prefill(sizes: dict[int, int]) -> None:
    src = FILLER_SRC.read_text()
    for chars, n in sizes.items():
        text = (src * (chars // len(src) + 1))[:chars]
        for i in range(n):
            body = {"model": MODEL, "max_tokens": 16, **NON_THINKING,
                    "messages": [{"role": "system", "content": nonce() + text},
                                 {"role": "user", "content": "Ответь одним словом: о чём этот текст?"}]}
            data, wall = call(body)
            record("prefill", {"target_chars": chars, "i": i}, data, wall)


def phase_tools(rounds: int) -> None:
    for r in range(rounds):
        for j, (prompt, tool, arg) in enumerate(TOOL_CASES):
            body = {"model": MODEL, "max_tokens": 300, **NON_THINKING,
                    "tools": TOOLS, "messages": [{"role": "user", "content": nonce() + prompt}]}
            data, wall = call(body)
            calls = data["choices"][0]["message"].get("tool_calls") or []
            ok_name = bool(calls) and calls[0]["function"]["name"] == tool
            try:
                args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
                ok_json = True
            except Exception:
                args, ok_json = {}, False
            ok_arg = bool(str(args.get(arg, "")).strip())
            record("tools", {"case": j, "round": r, "expected": tool,
                             "ok_name": ok_name, "ok_json": ok_json, "ok_arg": ok_arg,
                             "ok": ok_name and ok_json and ok_arg}, data, wall)


def phase_thinking(n: int) -> None:
    for i in range(n):
        body = {"model": MODEL, "messages": [{"role": "user", "content": nonce() + LESSON}],
                "max_tokens": 4000, **THINKING}
        data, wall = call(body)
        record("thinking", {"i": i}, data, wall)


def reload(mtp: bool) -> None:
    flag = "--speculative-draft-mtp" if mtp else "--no-speculative-draft-mtp"
    subprocess.run([lms(), "unload", "--all"], capture_output=True)
    subprocess.run([lms(), "load", MODEL, "-c", "32768", "--gpu", "max", "--parallel", "1", flag, "-y"],
                   capture_output=True)
    time.sleep(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="decode,prefill,tools,thinking,mtp_off")
    a = ap.parse_args()
    phases = a.phases.split(",")
    random.seed()
    if "decode" in phases:
        reload(mtp=True)
        phase_decode(5, "mtp_on")
    if "prefill" in phases:
        phase_prefill({4000: 3, 16000: 3, 32000: 2})
    if "tools" in phases:
        phase_tools(2)
    if "thinking" in phases:
        phase_thinking(2)
    if "mtp_off" in phases:
        reload(mtp=False)
        phase_decode(5, "mtp_off")
        reload(mtp=True)  # leave the faster setting loaded


if __name__ == "__main__":
    main()
