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
Run:  caffeinate -is uv run -q --with lmstudio python bench6.py --start-at 18:30 --deadline 23:15 [--dry-run]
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

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
MAX_TRIES = 4
CAP_PLAIN, CAP_THINK = 8192, 30000

MODELS = {  # key: (bytes, mtp, old result files, new output file)
    "qwen3.8-27b": (14_352_911_264, True, [RES / "bench4.jsonl", RES / "bench5.jsonl"], RES / "bench6_cap.jsonl"),
    "qwen3.5-9b": (5_680_522_464, False, [RES / "qwen3.5-9b/bench4.jsonl", RES / "qwen3.5-9b/bench5.jsonl"],
                   RES / "qwen3.5-9b/bench6_cap.jsonl"),
}
# (block, thinking) in run order: thinking blocks first, where the cap cut the most answers
ORDER = [("gsm8k", "on"), ("mmlu_pro", "on"), ("humaneval", None), ("gsm8k", "off"), ("mgsm", "off"),
         ("structured", None)]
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
        if r["i"] % 2 == 0:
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
def load(model: str) -> None:
    bench2.MODEL, bench2.MODEL_BYTES = model, MODELS[model][0]
    bench2.OUT = MODELS[model][3]
    # the exact flags of the original runs: 27B as bench4.reload(True); 9B as run_9b.py (no MTP flag at all)
    flags = ["--speculative-draft-mtp"] if MODELS[model][1] else []
    subprocess.run([str(bench2.LMS), "unload", "--all"], capture_output=True)
    subprocess.run([str(bench2.LMS), "load", model, "-c", "32768", "--gpu", "max", "--parallel", "1", *flags, "-y"],
                   capture_output=True)
    time.sleep(3)
    ps = json.loads(subprocess.run([str(bench2.LMS), "ps", "--json"], capture_output=True, text=True).stdout or "[]")
    got = [(m.get("modelKey"), m.get("contextLength"), m.get("parallel")) for m in ps]
    log(loaded=got)
    if len(got) != 1 or got[0][1] != 32768 or (got[0][2] not in (1, None)):
        raise RuntimeError(f"unexpected load {got}")
    bench2.call(chat("Привет", max_tokens=8))  # warm-up, not recorded


def wait_ac(deadline: float) -> bool:
    while time.time() < deadline:
        if bench2.mem().get("power_ac") is not False:
            return True
        log(waiting="on battery, paused until AC")
        time.sleep(60)
    return False


def at(hhmm: str) -> float:
    h, m = map(int, hhmm.split(":"))
    t = time.localtime()
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, h, m, 0, 0, 0, -1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-at", default=None)
    ap.add_argument("--deadline", default="23:15")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    deadline = at(a.deadline)
    plan = {m: cut_items(m) for m in MODELS}
    log(plan={m: {f"{b}/{t}": len(v) for (b, t), v in p.items()} for m, p in plan.items()})
    if a.dry_run:
        return
    if a.start_at:
        while time.time() < at(a.start_at):
            time.sleep(30)
    log(start=True, **bench2.mem())
    current = None
    try:
        for bt in ORDER:
            for model in MODELS:
                items = plan[model][bt]
                if not items:
                    continue
                new_cap = CAP_THINK if bt[1] == "on" else CAP_PLAIN
                for r in items:
                    if time.time() > deadline:
                        log(deadline_reached=True, left_from=f"{model} {bt}")
                        return
                    if current != model:
                        load(model)
                        current = model
                    for k in range(MAX_TRIES):
                        if time.time() > deadline or not wait_ac(deadline):
                            break
                        body, score = build(r, new_cap)
                        data, p = bench2.call(body)
                        toks = (data.get("usage") or {}).get("completion_tokens") or 0
                        accepted = toks > OLD_CAP[bt]
                        meta = {"model": model, "mtp": "on" if MODELS[model][1] else "off", "config": "cap_rerun",
                                "item": list(item_key(r)), "q": r.get("q", r.get("i")), "thinking": bt[1],
                                "lang": r.get("lang"), "cap_old": OLD_CAP[bt], "cap_new": new_cap, "try": k,
                                "accepted": accepted, "old_auto_ok": r.get("auto_ok"), "old_ts": r.get("ts")}
                        bench2.record(bt[0], meta, data, p, score(data))
                        if accepted:
                            break
    except Unsafe as e:
        log(stopped=str(e))
    finally:
        bench2.MODEL, bench2.MODEL_BYTES = "qwen3.8-27b", MODELS["qwen3.8-27b"][0]
        bench2.lms_load()
        log(end=True, **bench2.mem())


if __name__ == "__main__":
    main()
