#!/usr/bin/env python3
"""Standard benchmarks, the ones model cards and leaderboards report, on small fixed subsets.

Speed
  llamabench   llama-bench methodology: warm-up, then pp512 / pp2048 (prompt processing) and
               tg128 / tg512 (generation), 5 repeats each, MTP on and off
  determinism  temperature 0, same prompt x5: identical outputs? (and is MTP lossless?)
Quality (fixed seed-42 subsets from data/, same questions for every model)
  gsm8k        grade-school math word problems, exact match on the final number (150, thinking off;
               first 30 again with thinking on)
  mmlu         multiple-choice knowledge, English (250: 50 each of macro/micro economics, HS math, CS, world history)
  mmlu_ru      the same subjects in Russian (150, CohereLabs/Global-MMLU)
  ifeval_ru    IFEval-style verifiable instructions written in Russian (20, programmatic checks)
  humaneval    code generation, pass@1: generated function is executed against the official tests (60)
  niah         needle in a haystack: a fact hidden at 10/50/90% depth of 2k-16k token contexts (+24k)

Run:  python3 bench4.py --blocks all [--model qwen3.8-27b --model-bytes 14352911264]
Writes results/bench4.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import bench2
from bench2 import LESSON, NON_THINKING, THINKING, TODAY, TOOLS, TRANSCRIPT, Unsafe, call, chat, filler, mem, nonce

HERE = Path(__file__).resolve().parents[1]  # repository root (this script lives in bench/)
DATA = HERE / "data"
bench2.OUT = HERE / "results" / "bench4.jsonl"


_LOCK = threading.Lock()


def rec(block: str, meta: dict, data: dict, probe: dict, extra: dict | None = None) -> dict:
    with _LOCK:  # the parallel block records from two threads
        return bench2.record(block, {"model": bench2.MODEL, **meta}, data, probe, extra)


def text_of(data: dict) -> str:
    return data["choices"][0]["message"].get("content") or ""


def load_set(name: str) -> list[dict]:
    f = DATA / f"{name}.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


SPEC_MODES = (True, False)  # speculative decoding on and off; bench/suite.py sets (False,) for a model without it


def reload(mtp: bool, parallel: int = 1) -> None:
    subprocess.run([str(bench2.LMS), "unload", "--all"], capture_output=True)
    subprocess.run([str(bench2.LMS), "load", bench2.MODEL, "-c", "32768", "--gpu", "max", "--parallel", str(parallel),
                    "--speculative-draft-mtp" if mtp else "--no-speculative-draft-mtp", "-y"], capture_output=True)
    time.sleep(3)


# ----------------------------------------------------------------------------- speed
LONG = "Напиши подробное эссе о роли центрального банка в экономике. Не останавливайся, пиши долго."


def b_llamabench() -> None:
    for mtp in SPEC_MODES:
        reload(mtp)
        call(chat("Привет", max_tokens=8))  # warm-up, not recorded
        tag = "on" if mtp else "off"
        for n_tok, reps in ((512, 5), (2048, 5)):
            for i in range(reps):
                data, p = call(chat("Ответь одной буквой: А.", sys_prompt=nonce() + filler(n_tok), max_tokens=1))
                rec("llamabench", {"test": f"pp{n_tok}", "mtp": tag, "i": i}, data, p)
        for n_tok, reps in ((128, 5), (512, 3)):
            for i in range(reps):
                data, p = call(chat(LONG, max_tokens=n_tok))
                rec("llamabench", {"test": f"tg{n_tok}", "mtp": tag, "i": i}, data, p)
    reload(True)


def b_determinism() -> None:
    greedy = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "seed": 1, "_thinking": "off"}  # off = reasoning_effort none
    for mtp in SPEC_MODES:
        reload(mtp)
        for i in range(5):
            data, p = call(chat(LESSON, mode=greedy, max_tokens=200, fresh=False))
            rec("determinism", {"mtp": "on" if mtp else "off", "i": i}, data, p,
                {"output_md5": hashlib.md5(text_of(data).encode()).hexdigest()})
    reload(True)


# ----------------------------------------------------------------------------- quality
def last_number(t: str) -> str | None:
    m = re.search(r"(?:Answer|Ответ)\s*[:：]\s*\$?\s*(-?[\d,]*\.?\d+)", t, re.I)
    nums = [m.group(1)] if m else re.findall(r"-?\d[\d,]*\.?\d*", t)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def same_number(a: str | None, b: str) -> bool:
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def b_gsm8k() -> None:
    qs = load_set("gsm8k")
    for mode_name, mode, cap, items in (("off", NON_THINKING, 700, qs), ("on", THINKING, 3500, qs[:30])):
        if mode_name not in bench2.THINK_RUNS:
            continue
        for j, q in enumerate(items):
            gold = q["answer"].split("####")[-1].strip().replace(",", "")
            prompt = q["question"] + "\n\nSolve step by step. End with a line 'Answer: <number>'."
            data, p = call(chat(prompt, mode=mode, max_tokens=cap))
            pred = last_number(text_of(data))
            rec("gsm8k", {"q": j, "thinking": mode_name}, data, p,
                {"gold": gold, "pred": pred, "auto_ok": same_number(pred, gold)})


# Latin letters as asked. Cyrillic: А/В/С are look-alikes of A/B/C; Б and Г can only be ordinal (2nd, 4th).
# В is ambiguous (look-alike of B vs ordinal 3rd = C): mapped to B and flagged, the raw letter is stored.
LETTER = {"A": "A", "B": "B", "C": "C", "D": "D", "А": "A", "В": "B", "С": "C", "Б": "B", "Г": "D"}


def b_mmlu(name: str = "mmlu") -> None:
    ru = name == "mmlu_ru"
    for j, q in enumerate(load_set(name)):
        opts = "\n".join(f"{'ABCD'[k]}. {c}" for k, c in enumerate(q["choices"]))
        tail = ("Ответь одной латинской буквой (A, B, C или D), без пояснений." if ru else
                "Answer with a single letter (A, B, C or D) and nothing else.")
        data, p = call(chat(f"{q['question']}\n\n{opts}\n\n{tail}", max_tokens=5))
        t = text_of(data).strip()
        # a standalone letter only: "Answer: C" must give C, not the A of "Answer"
        m = re.search(r"(?<![A-Za-zА-Яа-яЁё])([ABCDАВСБГ])(?![A-Za-zА-Яа-яЁё])", t)
        raw = m.group(1) if m else None
        pred = LETTER.get(raw) if raw else None
        rec(name, {"q": j, "subject": q["subject"]}, data, p,
            {"gold": "ABCD"[q["answer"]], "pred": pred, "raw_letter": raw,
             "cyrillic_letter": bool(raw and raw not in "ABCD"), "auto_ok": pred == "ABCD"[q["answer"]]})


def b_mmlu_ru() -> None:
    b_mmlu("mmlu_ru")


def words(t: str) -> list[str]:
    return re.findall(r"\w+", t)


IFEVAL = [
    ("Опиши инфляцию ровно в трёх предложениях.", lambda t: len([s for s in re.split(r"[.!?]+", t) if s.strip()]) == 3),
    ("Напиши определение спроса не длиннее 25 слов.", lambda t: 0 < len(words(t)) <= 25),
    ("Перечисли 5 факторов спроса маркированным списком, каждый пункт начинается с «- ».",
     lambda t: len(re.findall(r"^\s*- ", t, re.M)) == 5),
    ("Ответь только строчными буквами: что такое рынок?", lambda t: t.strip() != "" and t == t.lower()),
    ("Объясни, что такое налог, и не используй ни одной запятой.", lambda t: "," not in t and len(t) > 20),
    ("Верни JSON-объект с ключами term и definition для термина «дефицит». Только JSON.",
     lambda t: (lambda m: bool(m) and (lambda d: isinstance(d, dict) and {"term", "definition"} <= set(d))(json.loads(m.group(0))))(re.search(r"\{.*\}", t, re.S))),
    ("Напиши два абзаца про безработицу, раздели их строкой ***.", lambda t: t.count("***") == 1 and all(p.strip() for p in t.split("***"))),
    ("Закончи ответ ровно фразой «Есть вопросы?». Тема: что такое ВВП.", lambda t: t.strip().endswith("Есть вопросы?")),
    ("Используй слово «равновесие» не меньше трёх раз, объясняя рынок.", lambda t: t.lower().count("равновеси") >= 3),
    ("Напиши заголовок урока про деньги в двойных угловых скобках, например <<Заголовок>>, и одно предложение под ним.",
     lambda t: bool(re.search(r"<<[^<>]+>>", t))),
    ("Ответь ЗАГЛАВНЫМИ БУКВАМИ: зачем нужны банки?", lambda t: t.strip() != "" and t == t.upper()),
    ("Напиши ответ, в котором ровно 4 пункта нумерованного списка: этапы урока.",
     lambda t: len(re.findall(r"^\s*\d+[.)]\s", t, re.M)) == 4),
    ("Объясни эластичность, не используя слово «цена».", lambda t: "цен" not in t.lower() and len(t) > 20),
    ("Начни ответ словом «Итак» и объясни, что такое прибыль.", lambda t: t.strip().startswith("Итак")),
    ("Напиши ответ минимум из 120 слов про роль государства в экономике.", lambda t: len(words(t)) >= 120),
    ("Выдели жирным (markdown **…**) ровно два термина в объяснении конкуренции.", lambda t: len(re.findall(r"\*\*[^*]+\*\*", t)) == 2),
    ("Приведи ответ в виде таблицы markdown с колонками «Термин» и «Пример»: 3 строки про виды рынков.",
     lambda t: len([l for l in t.splitlines() if l.strip().startswith("|")]) >= 5 and "Термин" in t),
    ("Ответь на английском языке: what is opportunity cost? Не используй русские буквы.", lambda t: not re.search(r"[А-Яа-яЁё]", t) and len(t) > 10),
    ("Напиши ответ, где каждое предложение заканчивается восклицательным знаком: почему важно копить?",
     lambda t: (lambda ss: len(ss) > 0 and all(s.rstrip().endswith("!") for s in ss))([s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()])),
    ("Добавь в конце постскриптум, начинающийся с «P.S.». Тема: зачем изучать экономику.", lambda t: "P.S." in t.split("\n")[-1] or bool(re.search(r"P\.S\.[^\n]*$", t.strip()))),
]


def b_ifeval_ru() -> None:
    for r in range(2):
        for j, (prompt, check) in enumerate(IFEVAL):
            data, p = call(chat(prompt, max_tokens=500))
            t = text_of(data)
            try:
                ok = bool(check(t))
            except Exception:
                ok = False
            rec("ifeval_ru", {"q": j, "round": r}, data, p, {"auto_ok": ok})


def extract_code(t: str) -> str:
    m = re.findall(r"```(?:python)?\n(.*?)```", t, re.S)
    return max(m, key=len) if m else t


def run_tests(code: str, test: str, entry: str) -> bool:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "prog.py"
        f.write_text(code + "\n\n" + test + f"\n\ncheck({entry})\n")
        try:
            r = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True, timeout=15)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def b_humaneval() -> None:
    for j, q in enumerate(load_set("humaneval")):
        prompt = ("Complete this Python function. Return the full function (with imports) in one ```python block, "
                  "no explanations.\n\n```python\n" + q["prompt"] + "```")
        data, p = call(chat(prompt, max_tokens=800))
        code = extract_code(text_of(data))
        if f"def {q['entry_point']}" not in code:
            code = q["prompt"] + code
        else:  # keep the task's own imports (typing.List etc.) even if the model dropped them
            imports = "\n".join(l for l in q["prompt"].splitlines() if l.startswith(("import ", "from ")))
            code = imports + "\n" + code
        rec("humaneval", {"q": j, "task_id": q["task_id"]}, data, p,
            {"auto_ok": run_tests(code, q["test"], q["entry_point"])})


def b_niah() -> None:
    needle = "Важный факт: секретный код кабинета экономики — 7319-ЛИСА."
    question = "Какой секретный код кабинета экономики? Ответь только кодом."
    plan = [(n, d) for n in (2000, 4000, 8000, 16000) for d in (0.1, 0.5, 0.9)] + [(24000, 0.5)]
    for n_tok, depth in plan:
        hay = filler(n_tok, offset=random.randint(0, 5000))
        cut = int(len(hay) * depth)
        cut = hay.rfind("\n", 0, cut) + 1 or cut
        ctx = nonce() + hay[:cut] + "\n" + needle + "\n" + hay[cut:]
        data, p = call(chat(question, sys_prompt=ctx, max_tokens=20))
        rec("niah", {"target_tokens": n_tok, "depth": depth}, data, p, {"auto_ok": "7319" in text_of(data)})


# ----------------------------------------------------------------------------- added after peer review
LETTERS10 = "ABCDEFGHIJ"


def b_mmlu_pro() -> None:
    """MMLU-Pro (10 options). Thinking off on all 150; thinking on for the first 30 (official scores use thinking)."""
    qs = load_set("mmlu_pro")
    pat = r"(?<![A-Za-z])([A-J])(?![A-Za-z])"
    for mode_name, mode, cap, items in (("off", NON_THINKING, 8, qs), ("on", THINKING, 4000, qs[:30])):
        if mode_name not in bench2.THINK_RUNS:
            continue
        for j, q in enumerate(items):
            opts = "\n".join(f"{LETTERS10[k]}. {o}" for k, o in enumerate(q["options"]))
            tail = ("Answer with a single letter and nothing else." if mode_name == "off"
                    else "Think it through, then end with a line 'Answer: <letter>'.")
            data, p = call(chat(f"{q['question']}\n\n{opts}\n\n{tail}", mode=mode, max_tokens=cap))
            t = text_of(data)
            m = re.search(r"Answer\s*[:：]\s*\**\s*([A-J])\b", t) or re.search(pat, t.strip())
            pred = m.group(1) if m else None
            rec("mmlu_pro", {"q": j, "subject": q["category"], "thinking": mode_name}, data, p,
                {"gold": q["answer"], "pred": pred, "auto_ok": pred == q["answer"]})


SYS_TOOLS = TODAY + "Ты ассистент. Используй инструменты, когда это нужно."
# (user prompt, tool result to send back, check on the follow-up turn, kind)
MULTI = [
    ("Поставь задачу: распечатать тесты к пятнице.", {"id": 42, "status": "created"},
     lambda d, calls: not calls and bool(text_of(d).strip()), "final_after_result"),
    ("Что я говорил про любимый формат конспектов? Посмотри в памяти.",
     {"results": ["Любимый формат конспектов: таблица и три примера из жизни"]},
     lambda d, calls: not calls and "таблиц" in text_of(d).lower(), "uses_result"),
    ("Сколько будет 17.5% от 2340?", {"value": 409.5},
     lambda d, calls: not calls and bool(re.search(r"409[.,]5", text_of(d))), "uses_result"),
    ("Найди в памяти, как зовут моего научного руководителя.", {"results": []},
     lambda d, calls: len(calls) <= 1 and (not calls or calls[0]["function"]["name"] != "denai_create_task"), "empty_result_no_loop"),
    ("Поставь задачу сдать отчёт к понедельнику.", {"error": "invalid 'due': use ISO date YYYY-MM-DD"},
     lambda d, calls: bool(calls) and bool(re.search(r"2026-12-07", calls[0]["function"]["arguments"])), "fixes_after_error"),
    ("Добавь в календарь созвон в субботу в 18:30.", {"error": "invalid 'start': use ISO 8601 like 2026-12-05T18:30"},
     lambda d, calls: bool(calls) and "2026-12-05T18:30" in calls[0]["function"]["arguments"], "fixes_after_error"),
]


def b_tools_multiturn() -> None:
    """Second turn of tool use: does the model use the result, stop calling, and repair arguments after an error?"""
    for r in range(3):
        for j, (prompt, result, check, kind) in enumerate(MULTI):
            msgs = [{"role": "system", "content": SYS_TOOLS}, {"role": "user", "content": nonce() + prompt}]
            body = {"model": bench2.MODEL, "messages": msgs, "max_tokens": 400, "tools": TOOLS, **NON_THINKING}
            d1, p1 = call(body)
            first = d1["choices"][0]["message"].get("tool_calls") or []
            if not first:
                rec("tools_multiturn", {"case": j, "round": r, "kind": kind, "turn": 1}, d1, p1,
                    {"auto_ok": False, "note": "no first tool call"})
                continue
            tc = first[0]
            msgs += [{"role": "assistant", "content": "", "tool_calls": [tc]},
                     {"role": "tool", "tool_call_id": tc.get("id", "call_0"), "content": json.dumps(result, ensure_ascii=False)}]
            d2, p2 = call({**body, "messages": msgs})
            calls = d2["choices"][0]["message"].get("tool_calls") or []
            try:
                ok = bool(check(d2, calls))
            except Exception:
                ok = False
            rec("tools_multiturn", {"case": j, "round": r, "kind": kind, "turn": 2}, d2, p2,
                {"auto_ok": ok, "first_call": tc["function"], "second_calls": [c["function"] for c in calls]})


TASKS_SCHEMA = {"type": "object", "properties": {"tasks": {"type": "array", "items": {
    "type": "object", "properties": {"task": {"type": "string"}, "owner": {"type": "string"}, "due": {"type": "string"}},
    "required": ["task", "owner", "due"]}}}, "required": ["tasks"]}


JSON_SCHEMA = True  # False for a model/engine without constrained output: every request is then free text


def b_structured() -> None:
    """Task extraction: JSON-schema constrained output vs free text asking for JSON (alternating, 8 each)."""
    prompt = "Из расшифровки выпиши все задачи: task, owner, due. Только JSON.\n\n" + TRANSCRIPT
    for i in range(16):
        constrained = i % 2 == 0 and JSON_SCHEMA
        body = chat(prompt, max_tokens=700)
        if constrained:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "tasks", "strict": True, "schema": TASKS_SCHEMA}}
        data, p = call(body)
        t = text_of(data)
        m = re.search(r"[\[{].*[\]}]", t, re.S)
        try:
            obj = json.loads(m.group(0)) if m else None
        except Exception:
            obj = None
        arr = obj.get("tasks") if isinstance(obj, dict) else obj
        ok = isinstance(arr, list) and 4 <= len(arr) <= 6 and all(isinstance(x, dict) and "task" in x for x in arr)
        rec("structured", {"i": i, "mode": "json_schema" if constrained else "free_text"}, data, p,
            {"auto_ok": ok, "valid_json": obj is not None, "n_tasks": len(arr) if isinstance(arr, list) else None})


def b_parallel() -> None:
    """--parallel 2 (e.g. Telegram + cron): per-request speed and total throughput, vs single requests on the same load."""
    reload(True, parallel=2)
    call(chat("Привет", max_tokens=8))
    for i in range(3):
        data, p = call(chat(LESSON, max_tokens=300))
        rec("parallel", {"mode": "single", "i": i}, data, p)
    for i in range(3):
        out: list = []
        t0 = time.time()
        ths = [threading.Thread(target=lambda k=k: out.append((k, *call(chat(LESSON, max_tokens=300))))) for k in range(2)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        wall = time.time() - t0
        tokens = sum(d["usage"]["completion_tokens"] for _, d, _ in out)
        for k, d, p in out:
            rec("parallel", {"mode": "pair", "i": i, "slot": k}, d, p,
                {"pair_wall_s": round(wall, 2), "pair_tokens": tokens, "pair_throughput_tps": round(tokens / wall, 2)})
    reload(True)


BLOCKS = {"llamabench": b_llamabench, "determinism": b_determinism, "gsm8k": b_gsm8k, "mmlu": b_mmlu,
          "mmlu_ru": b_mmlu_ru, "ifeval_ru": b_ifeval_ru, "humaneval": b_humaneval, "niah": b_niah,
          "mmlu_pro": b_mmlu_pro, "tools_multiturn": b_tools_multiturn, "structured": b_structured,
          "parallel": b_parallel}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default="all")
    ap.add_argument("--model", default=bench2.MODEL)
    ap.add_argument("--model-bytes", type=int, default=bench2.MODEL_BYTES)
    a = ap.parse_args()
    bench2.MODEL, bench2.MODEL_BYTES = a.model, a.model_bytes
    names = list(BLOCKS) if a.blocks == "all" else a.blocks.split(",")
    random.seed(42)
    print(json.dumps({"start": time.strftime("%H:%M:%S"), "model": a.model, "blocks": names, **mem()}), flush=True)
    try:
        reload(True)
        for n in names:
            print(json.dumps({"block_start": n, "at": time.strftime("%H:%M:%S")}), flush=True)
            try:
                BLOCKS[n]()
            except Unsafe:
                raise
            except Exception as e:  # one failing block must not cancel the rest of the run
                print(json.dumps({"block_error": n, "error": f"{type(e).__name__}: {str(e)[:300]}"}), flush=True)
                reload(True)
    except Unsafe as e:
        print(json.dumps({"stopped": str(e)}), flush=True)
    finally:
        reload(True)
        print(json.dumps({"end": time.strftime("%H:%M:%S"), **mem()}), flush=True)


if __name__ == "__main__":
    main()
