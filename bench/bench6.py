#!/usr/bin/env python3
"""Answer-length cap: re-run only the answers that hit the token cap, with a much larger cap.

Why only those. The cap (max_tokens) does not change how an answer is generated, only where it is cut. An answer
that ended on its own under the old cap would come out the same under a larger one, so the old row stays valid.

Why not a plain re-run of the cut ones. Answers are sampled (temperature 0.7 / 1.0). A fresh answer to a cut item
may happen to be short; keeping it would swap a hard "long" case for an easy one and bias the score upward. So a
new answer is accepted only if it is also longer than the old cap, i.e. it is a draw from the same
"would have been cut" condition (rejection sampling, up to MAX_TRIES draws). A rejected draw is still written
(accepted=false) so nothing is hidden. Items with no accepted draw are reported as unresolved.

Same conditions as the original runs: the same prompts and scoring code (bench4/bench5), the same sampling
settings, the same load (CLI, ctx 32768, --gpu max, --parallel 1; 27B with MTP, 9B without), served context
checked after every load. Runs only on AC power (waits otherwise). New caps: 8192 tokens without thinking,
30000 with thinking (the load's 32k context minus the prompt; Qwen suggests up to 32k for benchmarks).

Order: block by block, both models per block, so a block that finishes is always paired.
Stops starting new draws after --deadline.

Writes results/bench6_cap.jsonl and results/qwen3.5-9b/bench6_cap.jsonl; old files are only read.
Gentle mode: pauses when the GPU is hot, rests after every request, waits for memory, runs on battery only above 50 %,
never with the lid closed, and unloads the model at the end (see the constants below).

Run:  caffeinate -is uv run -q --with lmstudio python bench6.py --deadline 22:45 [--start-at HH:MM] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import bench2
import bench4
import bench5
from bench2 import NON_THINKING, THINKING, TRANSCRIPT, Unsafe, chat

HERE = Path(__file__).resolve().parents[1]  # repository root (this script lives in bench/)
RES = HERE / "results"
MAX_TRIES = 3  # 4 until 19:05 on 3 Dec; 3 after, to reach more items on battery (either is exact rejection sampling)
CAP_PLAIN, CAP_THINK = 8192, 16384  # thinking cap 16384 (not 30000): bounds one continuous GPU run to ~15 min

# Gentle mode (added 3 Dec after the Mac stalled hot at the end of a long day of benchmarks). Accuracy does not depend on
# speed, so the run can pause as often as needed without changing the result.
HOT_GPU_C, COOL_GPU_C = 85.0, 65.0        # pause before a request if the GPU is above HOT, resume when below COOL
REST_FRAC, REST_MIN_S, REST_MAX_S = 0.25, 10, 120  # after each request rest a quarter of its duration (10 s .. 2 min);
#                                                   was 0.5/20/300 until 19:05 (idle rest burns battery; heat is held by HOT/COOL)
BATTERY_FLOOR = 20                         # on battery: run while charge >= 20 % (was 50 % until 19:05), then wait for AC
MEM_FREE_MIN, SWAP_MAX_MB = 5, 20000       # stricter than the global guard (3 %, 30 GB). Was 10 % until 19:48: with the
#                                          27B loaded free RAM sits at ~8 %, so 10 % blocked the run for 30 min.
#                                          Swap was 12 GB until 22:55: macOS does not shrink swap when idle, so the run
#                                          waited 20:52-22:55 for nothing; 20 GB still leaves 10 GB below the global stop

MODELS = {  # key: (bytes, mtp, old result files, new output file)
    "qwen3.8-27b": (14_352_911_264, True, [RES / "bench4.jsonl", RES / "bench5.jsonl"], RES / "bench6_cap.jsonl"),
    "qwen3.5-9b": (5_680_522_464, False, [RES / "qwen3.5-9b/bench4.jsonl", RES / "qwen3.5-9b/bench5.jsonl"],
                   RES / "qwen3.5-9b/bench6_cap.jsonl"),
}
# (block, thinking) in run order. From 19:05: gsm8k/on (already started) is finished first, then the cheap non-thinking
# sets (old cap 700-800), and the long thinking MMLU-Pro last: the most items per joule on battery. Both models per set.
ORDER = [("gsm8k", "on"), ("gsm8k", "off"), ("mgsm", "off"), ("humaneval", None), ("structured", None),
         ("mmlu_pro", "on")]
OLD_CAP = {("gsm8k", "on"): 3500, ("mmlu_pro", "on"): 4000, ("humaneval", None): 800, ("gsm8k", "off"): 700,
           ("mgsm", "off"): 700, ("structured", None): 700}

# long thinking answers can take > 40 min on the 27B; bench2.call has a 2400 s timeout
_urlopen = urllib.request.urlopen
urllib.request.urlopen = lambda req, timeout=None, **kw: _urlopen(req, timeout=7200, **kw)


def log(**kw) -> None:
    print(json.dumps({"at": time.strftime("%H:%M:%S"), **kw}, ensure_ascii=False), flush=True)


# ----------------------------------------------------------------------------- items: same prompts and scoring as the original blocks
def item_key(r: dict) -> tuple:
    b = r["block"]
    if b == "mgsm":
        return (b, r["q"], r["lang"])
    if b == "structured":
        return (b, r["i"])
    return (b, r.get("q"), r.get("thinking"))


def build(r: dict, cap: int) -> tuple[dict, callable]:
    """Request body and scorer for the item of old row r, exactly as bench4/bench5 built them."""
    b = r["block"]
    if b == "gsm8k":
        q = bench4.load_set("gsm8k")[r["q"]]
        gold = q["answer"].split("####")[-1].strip().replace(",", "")
        mode = THINKING if r["thinking"] == "on" else NON_THINKING
        body = chat(q["question"] + "\n\nSolve step by step. End with a line 'Answer: <number>'.", mode=mode, max_tokens=cap)

        def score(d):
            pred = bench4.last_number(bench4.text_of(d))
            return {"gold": gold, "pred": pred, "auto_ok": bench4.same_number(pred, gold)}
        return body, score
    if b == "mgsm":
        q = next(x for x in bench4.load_set("mgsm") if x["id"] == r["q"])
        lang, gold = r["lang"], str(q["answer"])
        body = chat(q[f"question_{lang}"] + bench5.INSTR[lang], mode=NON_THINKING, max_tokens=cap)

        def score(d):
            pred = bench4.last_number(bench4.text_of(d))
            return {"gold": gold, "pred": pred, "auto_ok": bench4.same_number(pred, gold)}
        return body, score
    if b == "mmlu_pro":
        import re
        q = bench4.load_set("mmlu_pro")[r["q"]]
        opts = "\n".join(f"{bench4.LETTERS10[k]}. {o}" for k, o in enumerate(q["options"]))
        tail = "Think it through, then end with a line 'Answer: <letter>'."
        body = chat(f"{q['question']}\n\n{opts}\n\n{tail}", mode=THINKING, max_tokens=cap)

        def score(d):
            t = bench4.text_of(d)
            m = re.search(r"Answer\s*[:：]\s*\**\s*([A-J])\b", t) or re.search(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", t.strip())
            pred = m.group(1) if m else None
            return {"gold": q["answer"], "pred": pred, "auto_ok": pred == q["answer"]}
        return body, score
    if b == "humaneval":
        q = bench4.load_set("humaneval")[r["q"]]
        prompt = ("Complete this Python function. Return the full function (with imports) in one ```python block, "
                  "no explanations.\n\n```python\n" + q["prompt"] + "```")
        body = chat(prompt, max_tokens=cap)

        def score(d):
            code = bench4.extract_code(bench4.text_of(d))
            if f"def {q['entry_point']}" not in code:
                code = q["prompt"] + code
            else:
                imports = "\n".join(l for l in q["prompt"].splitlines() if l.startswith(("import ", "from ")))
                code = imports + "\n" + code
            return {"auto_ok": bench4.run_tests(code, q["test"], q["entry_point"])}
        return body, score
    if b == "structured":
        import re
        body = chat("Из расшифровки выпиши все задачи: task, owner, due. Только JSON.\n\n" + TRANSCRIPT, max_tokens=cap)
        if r["i"] % 2 == 0 and bench4.JSON_SCHEMA:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "tasks", "strict": True, "schema": bench4.TASKS_SCHEMA}}

        def score(d):
            t = bench4.text_of(d)
            m = re.search(r"[\[{].*[\]}]", t, re.S)
            try:
                obj = json.loads(m.group(0)) if m else None
            except Exception:
                obj = None
            arr = obj.get("tasks") if isinstance(obj, dict) else obj
            ok = isinstance(arr, list) and 4 <= len(arr) <= 6 and all(isinstance(x, dict) and "task" in x for x in arr)
            return {"auto_ok": ok, "valid_json": obj is not None}
        return body, score
    raise ValueError(b)


def cut_items(model: str) -> dict[tuple, list[dict]]:
    """Old rows that hit the cap, per (block, thinking). Only the original runs: 27B MGSM rows with MTP on."""
    out: dict[tuple, list[dict]] = {k: [] for k in ORDER}
    seen: set = set()
    for f in MODELS[model][2]:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            bt = (r.get("block"), "off" if r.get("block") == "mgsm" else r.get("thinking"))
            if bt not in out or r.get("error") or r.get("finish") != "length":
                continue
            if r["block"] == "mgsm" and r.get("mtp") != ("on" if MODELS[model][1] else "off"):
                continue
            k = item_key(r)
            if k not in seen:
                seen.add(k)
                out[bt].append(r)
    return out


# ----------------------------------------------------------------------------- run
CTX = 32768  # context of the original runs; bench/suite.py sets the model's own from bench/models.toml


def load_args(model: str) -> list[str]:
    """`lms` arguments of the original load: 27B as bench4.reload(True); 9B as run_9b.py (no MTP flag at all).
    bench/suite.py replaces this with the registry's everyday load of the model under test."""
    flags = ["--speculative-draft-mtp"] if MODELS[model][1] else []
    return ["load", model, "-c", str(CTX), "--gpu", "max", "--parallel", "1", *flags, "-y"]


def load(model: str) -> None:
    bench2.MODEL, bench2.MODEL_BYTES = model, MODELS[model][0]
    bench2.OUT = MODELS[model][3]
    subprocess.run([str(bench2.LMS), "server", "start"], capture_output=True)  # not running after a reboot
    subprocess.run([str(bench2.LMS), "unload", "--all"], capture_output=True)
    subprocess.run([str(bench2.LMS), *load_args(model)], capture_output=True)
    time.sleep(3)
    ps = json.loads(subprocess.run([str(bench2.LMS), "ps", "--json"], capture_output=True, text=True).stdout or "[]")
    got = [(m.get("modelKey"), m.get("contextLength"), m.get("parallel")) for m in ps]
    log(loaded=got)
    if len(got) != 1 or got[0][1] != CTX or (got[0][2] not in (1, None)):
        raise RuntimeError(f"unexpected load {got}")
    bench2.call(chat("Привет", max_tokens=8))  # warm-up, not recorded


SWAP_LIMIT = SWAP_MAX_MB  # set at start: swap at start + 6 GB, at most 26 GB (macOS keeps swap once used, so a fixed
#                          ceiling can lock the run forever: 20:52-22:55 on 3 Dec)
PW = None  # bench5.Power: one macmon process sampling temperatures every 2 s


def gpu_temp() -> float | None:
    with PW.lock:
        xs = [s["gpu_temp_c"] for t, s in PW.samples[-3:] if s.get("gpu_temp_c")]
    return max(xs) if xs else None


def lid_closed() -> bool:
    out = subprocess.run(["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"], capture_output=True, text=True).stdout
    return '"AppleClamshellState" = Yes' in out


def ready(deadline: float) -> bool:
    """Wait until it is safe and gentle to send the next request; False if the deadline passes while waiting."""
    hot = False
    while time.time() < deadline:
        m, t = bench2.mem(), gpu_temp()
        why = None
        if lid_closed():
            why = "lid closed"
        elif m.get("power_ac") is False and (m.get("battery_pct") or 0) < BATTERY_FLOOR:
            why = f"battery {m.get('battery_pct')}% < {BATTERY_FLOOR}%, waiting for the charger"
        elif m.get("mem_free_pct", 100) < MEM_FREE_MIN or m.get("swap_used_mb", 0) > SWAP_LIMIT:
            why = f"memory: free {m.get('mem_free_pct')}%, swap {m.get('swap_used_mb')} MB"
        elif t is not None and (t > HOT_GPU_C or (hot and t > COOL_GPU_C)):
            hot, why = True, f"GPU {t:.0f} C, cooling down to {COOL_GPU_C:.0f} C"
        if why is None:
            return True
        log(waiting=why)
        time.sleep(30)
    return False


def rest(wall_s: float) -> float:
    r = min(REST_MAX_S, max(REST_MIN_S, REST_FRAC * wall_s))
    time.sleep(r)
    return r


def at(hhmm: str) -> float:
    h, m = map(int, hhmm.split(":"))
    t = time.localtime()
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, h, m, 0, 0, 0, -1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-at", default=None)
    ap.add_argument("--deadline", default="23:15")
    ap.add_argument("--hours", type=float, default=None, help="stop after this many hours (overrides --deadline)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", choices=list(MODELS), default=None, help="run only this model (default: both, per set)")
    a = ap.parse_args()
    deadline = time.time() + a.hours * 3600 if a.hours else at(a.deadline)
    plan = {m: cut_items(m) for m in MODELS}
    log(plan={m: {f"{b}/{t}": len(v) for (b, t), v in p.items()} for m, p in plan.items()})
    if a.dry_run:
        return
    if a.start_at:
        while time.time() < at(a.start_at):
            time.sleep(30)
    global PW, SWAP_LIMIT
    SWAP_LIMIT = min(26000, max(SWAP_MAX_MB, bench2.mem().get("swap_used_mb", 0) + 6000))
    PW = bench5.Power(interval_ms=2000)
    time.sleep(5)
    log(start=True, gpu_c=gpu_temp(), swap_limit_mb=SWAP_LIMIT, **bench2.mem())
    # resume: items already accepted or tried MAX_TRIES times in an earlier start are skipped, others continue their tries
    done: dict[tuple, list] = {}
    for model in MODELS:
        f = MODELS[model][3]
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip():
                    x = json.loads(line)
                    d = done.setdefault((model, x["old_ts"], tuple(x["item"])), [False, 0])
                    d[0] |= bool(x.get("accepted"))
                    d[1] += 1
    current = None
    try:
        for bt in ORDER:
            for model in ([a.model] if a.model else MODELS):
                items = plan[model][bt]
                if not items:
                    continue
                new_cap = CAP_THINK if bt[1] == "on" else CAP_PLAIN
                for r in items:
                    acc0, tried0 = done.get((model, r.get("ts"), tuple(item_key(r))), [False, 0])
                    if acc0 or tried0 >= MAX_TRIES:
                        continue
                    if time.time() > deadline:
                        log(deadline_reached=True, left_from=f"{model} {bt}")
                        return
                    if current != model:
                        subprocess.run([str(bench2.LMS), "unload", "--all"], capture_output=True)
                        if not ready(deadline):
                            log(deadline_reached=True, left_from=f"{model} {bt}")
                            return
                        load(model)
                        current = model
                    for k in range(tried0, MAX_TRIES):
                        if time.time() > deadline or not ready(deadline):
                            break
                        t_before = gpu_temp()
                        body, score = build(r, new_cap)
                        data, p = bench2.call(body)
                        p["gpu_temp_before_c"] = t_before
                        p["gpu_temp_max_c"] = max((s["gpu_temp_c"] for t, s in PW.samples if t >= time.time() - p["wall_s"]
                                                   and s.get("gpu_temp_c")), default=None)
                        toks = (data.get("usage") or {}).get("completion_tokens") or 0
                        accepted = toks > OLD_CAP[bt]
                        meta = {"model": model, "mtp": "on" if MODELS[model][1] else "off", "config": "cap_rerun",
                                "item": list(item_key(r)), "q": r.get("q", r.get("i")), "thinking": bt[1],
                                "lang": r.get("lang"), "cap_old": OLD_CAP[bt], "cap_new": new_cap, "try": k,
                                "accepted": accepted, "old_auto_ok": r.get("auto_ok"), "old_ts": r.get("ts")}
                        bench2.record(bt[0], meta, data, p, score(data))
                        rested = rest(p["wall_s"])
                        log(rested_s=round(rested), gpu_c=gpu_temp())
                        if accepted:
                            break
    except Unsafe as e:
        log(stopped=str(e))
    finally:
        # Leave the Mac idle: no model kept in memory (a loaded 27B holds ~14 GB and pushed the system into swap)
        subprocess.run([str(bench2.LMS), "unload", "--all"], capture_output=True)
        if PW:
            PW.close()
        log(end=True, **bench2.mem())


if __name__ == "__main__":
    main()
