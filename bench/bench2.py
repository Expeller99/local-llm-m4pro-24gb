#!/usr/bin/env python3
"""Extended benchmark of Qwen3.8-27B (LM Studio, llama.cpp/Metal) on a 24 GB M4 Pro.

Blocks (run all, or pick with --blocks a,b,c):
  decode_repeat   10 identical short tasks: speed and its variance
  decode_length   speed vs. answer length (128 / 512 / 1024 tokens)
  prefill_sizes   prompt-processing speed for 0.5k ... 16k tokens
  prefix_cache    same long prompt twice: how much the prefix cache saves
  tools           20 tool-calling scenarios x 3 (incl. "no tool needed", parallel calls)
  quality         8 realistic tasks x 2, auto-checked where an answer is known
  thinking        tasks with a known answer, thinking off vs on: accuracy vs time
  memory          mmap vs weights-in-RAM, context 32k/16k/8k, KV f16/q8
  engine          flash attention on/off, eval batch 512 vs 2048

Every request records: wall time, TTFT, decode/prefill tok/s, page-in and swap
rates during the request, mean GPU utilisation during the request, free RAM %,
swap used and the llama-server footprint. A safety guard stops the run when
free RAM < 3 %, swap > 30 GB or free disk < 25 GB.

Run (memory/engine blocks need the LM Studio SDK):
  uv run --with lmstudio python bench2.py --blocks all
Output: results/bench2.jsonl (one JSON object per request).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import string
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # repository root (this script lives in bench/)
OUT = HERE / "results" / "bench2.jsonl"
URL = "http://localhost:1234/api/v0/chat/completions"
MODEL = "qwen3.8-27b"
MODEL_BYTES = 14_352_911_264
LMS = next((p for p in [Path.home() / ".lmstudio/bin/lms",
                        Path("/Applications/LM Studio.app/Contents/Resources/app/.webpack/lms")] if p.exists()),
           Path("lms"))  # not installed: fails only when a load is attempted (a dry run never gets there)
FILLER = (HERE.parents[1] / "docs" / "HARNESS_PLAN.md").read_text()
CHARS_PER_TOKEN = 2.75  # measured on this document: 4000 chars -> 1480 tokens

# Sampling per mode. "_thinking" is a marker, not an API field: prepare() removes it and puts in the model's own
# switch from THINK (for Qwen in LM Studio: reasoning_effort "none" to switch thinking off). bench/suite.py rewrites
# these dicts in place from bench/models.toml; the defaults below are the paper's Qwen settings.
NON_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5, "_thinking": "off"}
THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0, "_thinking": "on"}
THINK = {"off": {"reasoning_effort": "none"}, "on": {}, "off_prompt_suffix": "", "answer_cap_floor": 0,
         "system_role": True, "strip_think": False}
THINK_RUNS = ("off", "on")  # which modes the blocks with an off/on loop run ("never" -> off only, "always" -> on only)
SCORED = {"tools", "quality", "thinking", "gsm8k", "mmlu", "mmlu_ru", "ifeval_ru", "humaneval", "niah", "mmlu_pro",
          "tools_multiturn", "structured", "mgsm"}  # blocks whose answers are scored (answer_cap_floor applies)
CURRENT_BLOCK = ""  # set by bench/suite.py before each block

LESSON = ("Составь краткий план урока экономики для 10 класса на 40 минут по теме "
          "«Спрос и предложение»: цель, 4 этапа с минутами, одно задание для класса. Без лишнего.")


# ----------------------------------------------------------------------------- system probes
class Unsafe(RuntimeError):
    pass


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def mem() -> dict:
    snap = {}
    m = re.search(r"free percentage:\s*(\d+)%", sh("memory_pressure"))
    if m:
        snap["mem_free_pct"] = int(m.group(1))
    m = re.search(r"used = ([\d.]+)M", sh("sysctl", "-n", "vm.swapusage"))
    if m:
        snap["swap_used_mb"] = float(m.group(1))
    snap["disk_free_gb"] = int(sh("df", "-g", "/System/Volumes/Data").splitlines()[-1].split()[3])
    snap.update(power())
    return snap


def power() -> dict:
    """Power source, battery charge and the macOS power mode of the active profile (0 auto, 1 low, 2 high)."""
    batt = sh("pmset", "-g", "batt")
    on_ac = "AC Power" in batt.splitlines()[0] if batt else None
    m = re.search(r"(\d+)%", batt)
    prof = sh("pmset", "-g", "custom")
    sect = prof.split("AC Power:")[1] if on_ac else prof.split("AC Power:")[0]
    pm = re.search(r"powermode\s+(\d)", sect)
    therm = sh("pmset", "-g", "therm")
    return {"power_ac": on_ac, "battery_pct": int(m.group(1)) if m else None,
            "power_mode": int(pm.group(1)) if pm else None,
            "thermal_warning": not ("No thermal warning" in therm and "No performance warning" in therm)}


def guard() -> None:
    m = mem()
    low_batt = m.get("power_ac") is False and (m.get("battery_pct") or 100) < 15
    if m.get("mem_free_pct", 100) < 3 or m.get("swap_used_mb", 0) > 30000 or m["disk_free_gb"] < 25 or low_batt:
        raise Unsafe(f"safety stop: {m}")


def vm() -> dict[str, int]:
    out = sh("vm_stat")
    return {k: int(re.search(rf"{k}:\s+(\d+)", out).group(1)) for k in ("Pageins", "Swapins", "Swapouts")}


def gpu_util() -> int | None:
    m = re.search(r'"Device Utilization %"=(\d+)', sh("ioreg", "-r", "-d", "1", "-c", "IOAccelerator"))
    return int(m.group(1)) if m else None


def footprint() -> dict:
    pids = sh("pgrep", "-f", "backends/llama.cpp.*llama-server").split()
    if not pids:
        return {}
    out = sh("footprint", "-p", pids[-1])
    res = {}
    m = re.search(r"Footprint:\s*([\d.]+)\s*(MB|GB)", out)
    if m:
        res["server_footprint_gb"] = round(float(m.group(1)) / (1024 if m.group(2) == "MB" else 1), 2)
    m = re.search(r"\S+\s+\S+\s+([\d.]+)\s*(KB|MB|GB|B)\s+\S+\s+\S+\s+\d+\s+mapped file", out)
    if m:
        unit = {"B": 1 / 2**30, "KB": 1 / 2**20, "MB": 1 / 2**10, "GB": 1}
        res["server_mapped_file_gb"] = round(float(m.group(1)) * unit[m.group(2)], 2)
    return res


# ----------------------------------------------------------------------------- request + record
def prepare(body: dict) -> dict:
    """Turn a suite request into the model's own request: thinking switch, prompt suffix, cap floor, system role.
    With the defaults it only swaps the marker for reasoning_effort "none", i.e. the paper's exact requests."""
    body = dict(body)
    mode = body.pop("_thinking", None)
    if mode is None:
        return body
    body.update(THINK[mode])
    msgs = [dict(m) for m in body.get("messages", [])]
    if mode == "off" and THINK["off_prompt_suffix"]:
        last = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=None)
        if last is not None:
            msgs[last]["content"] = msgs[last]["content"] + THINK["off_prompt_suffix"]
    if not THINK["system_role"] and msgs and msgs[0].get("role") == "system":
        sys_msg = msgs.pop(0)
        if msgs and msgs[0].get("role") == "user":
            msgs[0]["content"] = sys_msg["content"] + "\n\n" + msgs[0]["content"]
        else:
            msgs.insert(0, {"role": "user", "content": sys_msg["content"]})
    if msgs:
        body["messages"] = msgs
    floor = THINK["answer_cap_floor"]
    if floor and mode == "off" and CURRENT_BLOCK in SCORED and body.get("max_tokens", floor) < floor:
        body["max_tokens"] = floor
    return body


def unthink(data: dict) -> dict:
    """strip_think: a model that returns its reasoning inside the answer as <think>...</think> gets it moved to
    reasoning_content, where an LM Studio reasoning parser would have put it, so scoring sees only the answer."""
    if not THINK["strip_think"]:
        return data
    for ch in data.get("choices") or []:
        msg = ch.get("message") or {}
        t = msg.get("content") or ""
        m = re.match(r"\s*<think>(.*?)(?:</think>|$)(.*)", t, re.S)
        if m:
            msg["reasoning_content"] = (msg.get("reasoning_content") or "") + m.group(1)
            msg["content"] = m.group(2).lstrip()
    return data


def nonce() -> str:
    return "[run " + "".join(random.choices(string.ascii_lowercase, k=12)) + "] "


def filler(tokens: int, offset: int = 0) -> str:
    chars = int(tokens * CHARS_PER_TOKEN)
    src = FILLER * (chars // len(FILLER) + 2)
    return src[offset:offset + chars]


def call(body: dict) -> tuple[dict, dict]:
    guard()
    samples: list[int] = []
    stop = threading.Event()

    def sampler() -> None:
        while not stop.wait(2.0):
            u = gpu_util()
            if u is not None:
                samples.append(u)

    th = threading.Thread(target=sampler, daemon=True)
    v0, t0 = vm(), time.time()
    th.start()
    req = urllib.request.Request(URL, data=json.dumps(prepare(body)).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=2400) as r:
            data = unthink(json.loads(r.read()))
    finally:
        stop.set()
        th.join()
    wall = time.time() - t0
    v1 = vm()
    probe = {f"{k.lower()}_per_s": round((v1[k] - v0[k]) / wall, 1) for k in v0}
    probe["pagein_mb_per_s"] = round(probe["pageins_per_s"] * 16 / 1024, 1)
    probe["swap_mb_per_s"] = round((probe["swapins_per_s"] + probe["swapouts_per_s"]) * 16 / 1024, 1)
    probe["gpu_util_mean"] = round(sum(samples) / len(samples), 1) if samples else None
    probe["wall_s"] = round(wall, 2)
    return data, probe


def record(block: str, meta: dict, data: dict, probe: dict, extra: dict | None = None) -> dict:
    s, u = data.get("stats", {}), data.get("usage", {})
    msg = data["choices"][0]["message"]
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "block": block, **meta, **probe,
           "ttft_s": s.get("time_to_first_token"), "decode_tps": s.get("tokens_per_second"),
           "gen_s": s.get("generation_time"), "prompt_tokens": u.get("prompt_tokens"),
           "completion_tokens": u.get("completion_tokens"),
           "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
           "draft_total": u.get("total_draft_tokens_count"),
           "draft_accepted": u.get("accepted_draft_tokens_count"),
           "finish": data["choices"][0].get("finish_reason"),
           "content": (msg.get("content") or "")[:8000],
           "reasoning_chars": len(msg.get("reasoning_content") or ""),
           "tool_calls": msg.get("tool_calls"), **mem(), **footprint(), **(extra or {})}
    if row["decode_tps"]:
        row["effective_bw_gbs"] = round(MODEL_BYTES * row["decode_tps"] / 1e9, 1)
    if row["ttft_s"] and row["prompt_tokens"]:
        row["prefill_tps"] = round(row["prompt_tokens"] / row["ttft_s"], 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    short = {k: row.get(k) for k in ("block", "decode_tps", "prefill_tps", "ttft_s", "prompt_tokens",
                                       "completion_tokens", "gpu_util_mean", "pagein_mb_per_s",
                                       "swap_mb_per_s", "mem_free_pct")}
    print(json.dumps({**meta, **short, **(extra or {})}, ensure_ascii=False), flush=True)
    return row


def chat(user: str, sys_prompt: str | None = None, mode: dict = NON_THINKING, max_tokens: int = 600,
         tools: list | None = None, fresh: bool = True) -> dict:
    msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + \
           [{"role": "user", "content": (nonce() if fresh else "") + user}]
    body = {"model": MODEL, "messages": msgs, "max_tokens": max_tokens, **mode}
    if tools:
        body["tools"] = tools
    return body


def lms_load(ctx: int = 32768) -> None:
    subprocess.run([str(LMS), "unload", "--all"], capture_output=True)
    subprocess.run([str(LMS), "load", MODEL, "-c", str(ctx), "--gpu", "max", "--parallel", "1",
                    "--speculative-draft-mtp", "-y"],
                   capture_output=True)
    time.sleep(3)


# ----------------------------------------------------------------------------- blocks
def b_decode_repeat() -> None:
    for i in range(10):
        data, p = call(chat(LESSON, max_tokens=400))
        record("decode_repeat", {"i": i}, data, p)


def b_decode_length() -> None:
    prompt = ("Напиши очень подробный конспект для 10 класса по теме «Рыночное равновесие»: "
              "определения, примеры из жизни, графики словами, 10 задач с решениями. Пиши максимально длинно.")
    for n in (128, 512, 1024):
        for i in range(3):
            data, p = call(chat(prompt, max_tokens=n))
            record("decode_length", {"max_tokens": n, "i": i}, data, p)


def b_prefill_sizes() -> None:
    plan = {512: 3, 1024: 3, 2048: 3, 4096: 3, 8192: 2, 16384: 2}
    for tok, n in plan.items():
        for i in range(n):
            body = chat("Одним словом: о чём этот текст?", sys_prompt=nonce() + filler(tok), max_tokens=8)
            data, p = call(body)
            record("prefill_sizes", {"target_tokens": tok, "i": i}, data, p)


def b_prefix_cache() -> None:
    for pair in range(3):
        sys_prompt = filler(8192, offset=pair * 997)  # different prefix per pair, identical within pair
        for attempt in ("cold", "warm"):
            body = chat("Одним словом: о чём этот текст?", sys_prompt=sys_prompt, max_tokens=8)
            data, p = call(body)
            record("prefix_cache", {"pair": pair, "attempt": attempt}, data, p)


TOOLS = [
    {"type": "function", "function": {"name": "denai_create_task", "description": "Создать задачу в DenAI",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"},
                    "due": {"type": "string", "description": "Дата ISO 8601, например 2026-12-05"},
                    "important": {"type": "boolean"}}, "required": ["title"]}}},
    {"type": "function", "function": {"name": "memory_search", "description": "Найти факты в личной памяти пользователя",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "calendar_add_event", "description": "Добавить событие в календарь",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"},
                    "start": {"type": "string", "description": "ISO 8601 дата и время"},
                    "duration_min": {"type": "integer"}}, "required": ["title", "start"]}}},
    {"type": "function", "function": {"name": "calculator", "description": "Посчитать арифметическое выражение",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {"name": "web_search", "description": "Поиск в интернете",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]
TODAY = "Сегодня четверг, 3 декабря 2026 года. "

# (prompt, expected tool names in order ([] = no tool), {arg: substring that must appear})
TOOL_CASES = [
    ("Поставь задачу: подготовить план урока по спросу и предложению к 5 декабря, важная.", ["denai_create_task"], {"due": "2026-12-05"}),
    ("Напомни задачей купить подарок маме до 20 декабря.", ["denai_create_task"], {"due": "2026-12-20"}),
    ("Создай задачу «проверить домашку 10Б» на завтра.", ["denai_create_task"], {"due": "2026-12-04"}),
    ("Поставь важную задачу: сдать отчёт по ВШЭ к понедельнику.", ["denai_create_task"], {"due": "2026-12-07"}),
    ("Что я говорил про любимый формат конспектов? Посмотри в памяти.", ["memory_search"], {"query": "конспект"}),
    ("Найди в моей памяти, какие курсы у меня сейчас идут.", ["memory_search"], {"query": "курс"}),
    ("Вспомни, как зовут моего научного руководителя.", ["memory_search"], {"query": "руковод"}),
    ("Добавь в календарь урок экономики завтра в 10:00 на 45 минут.", ["calendar_add_event"], {"start": "2026-12-04T10:00"}),
    ("Запиши в календарь созвон с командой DenAI в субботу в 18:30.", ["calendar_add_event"], {"start": "2026-12-05T18:30"}),
    ("Сколько будет 17.5% от 2340?", ["calculator"], {"expression": "2340"}),
    ("Посчитай (1250 - 380) * 12.", ["calculator"], {"expression": "380"}),
    ("Найди в интернете последние новости про LM Studio.", ["web_search"], {"query": "LM Studio"}),
    ("Поищи в сети, когда выходит следующая версия Qwen.", ["web_search"], {"query": "Qwen"}),
    ("Привет! Как дела?", [], {}),
    ("Объясни простыми словами, что такое эластичность спроса.", [], {}),
    ("Спасибо, это всё на сегодня.", [], {}),
    ("Переведи на английский: «рыночное равновесие».", [], {}),
    ("Создай две задачи: купить мел к пятнице и распечатать тесты к понедельнику.", ["denai_create_task", "denai_create_task"], {}),
    ("Добавь в календарь контрольную в пятницу в 9:00 и поставь задачу подготовить к ней варианты.", ["calendar_add_event", "denai_create_task"], {}),
    ("Посмотри в памяти мой часовой пояс и поставь задачу позвонить бабушке в воскресенье.", ["memory_search", "denai_create_task"], {}),
]


def check_tools(calls: list, expected: list[str], must: dict) -> dict:
    names = [c["function"]["name"] for c in calls]
    ok_json, args_all = True, []
    for c in calls:
        try:
            args_all.append(json.loads(c["function"]["arguments"]))
        except Exception:
            ok_json = False
            args_all.append({})
    if not expected:
        ok_names = not names
    elif len(expected) > 1:
        # multi-step: model may emit all calls at once or only the first step; accept a correct prefix
        ok_names = bool(names) and names == expected[:len(names)]
    else:
        ok_names = names[:1] == expected
    ok_args = all(any(sub.lower() in str(a.get(k, "")).lower() for a in args_all) for k, sub in must.items())
    return {"names": names, "ok_names": ok_names, "ok_json": ok_json, "ok_args": ok_args,
            "complete_multi": names == expected if len(expected) > 1 else None,
            "ok": ok_names and ok_json and ok_args}


def b_tools() -> None:
    for r in range(3):
        for j, (prompt, expected, must) in enumerate(TOOL_CASES):
            data, p = call(chat(prompt, sys_prompt=TODAY + "Ты ассистент. Используй инструменты, когда это нужно.",
                                tools=TOOLS, max_tokens=400))
            res = check_tools(data["choices"][0]["message"].get("tool_calls") or [], expected, must)
            record("tools", {"case": j, "round": r, "expected": expected}, data, p, res)


TRANSCRIPT = (
    "Расшифровка планёрки 2 декабря. Андрей: так, по урокам — нужно до пятницы подготовить контрольную по эластичности "
    "для 10Б. Мария: я возьму раздаточные материалы, распечатаю к четвергу. Андрей: хорошо. Ещё родительское "
    "собрание переносим на 15 декабря, надо разослать объявление родителям сегодня вечером. Мария: и не забыть "
    "заказать проектор в кабинет 204, старый сломался. Андрей: это на мне, до понедельника. Всё, расходимся.")

QUALITY = [
    ("math_equilibrium", "Решите: функция спроса Qd = 100 − 2P, функция предложения Qs = −20 + 4P. "
     "Найдите равновесную цену и равновесное количество. В конце напиши строку «Ответ: P = …, Q = …».",
     lambda t: bool(re.search(r"P\s*=\s*20\b", t)) and bool(re.search(r"Q\s*=\s*60\b", t))),
    ("math_percent", "Цена выросла с 80 до 100 рублей. На сколько процентов? В конце «Ответ: …%».",
     lambda t: bool(re.search(r"Ответ:\s*25\s*%", t))),
    ("math_elasticity", "Цена выросла на 10%, объём спроса упал на 25%. Найдите коэффициент ценовой эластичности "
     "спроса по модулю. В конце «Ответ: …».", lambda t: bool(re.search(r"Ответ:\s*\|?−?-?2[.,]5", t))),
    ("extract_json", "Из расшифровки выпиши все задачи в JSON-массив объектов {\"task\",\"owner\",\"due\"}. "
     "Только JSON, без пояснений.\n\n" + TRANSCRIPT, None),
    ("summary", "Сделай выжимку этой планёрки в 3 пунктах.\n\n" + TRANSCRIPT, None),
    ("lesson_plan", LESSON, None),
    ("explain_teen", "Объясни 15-летнему, почему при росте цены на кофе растёт спрос на чай. 5–6 предложений.", None),
    ("proofread", "Исправь ошибки и верни исправленный текст: «Учитиля сказали што контрольная будит в пятницу, "
     "всем нада подготовится по тиме эластичность.»", None),
]


def check_extract(text: str) -> bool:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return False
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return False
    return isinstance(arr, list) and 4 <= len(arr) <= 6 and all("task" in x for x in arr)


def b_quality() -> None:
    for r in range(2):
        for name, prompt, checker in QUALITY:
            data, p = call(chat(prompt, max_tokens=900))
            text = data["choices"][0]["message"].get("content") or ""
            ok = checker(text) if checker else (check_extract(text) if name == "extract_json" else None)
            record("quality", {"task": name, "round": r}, data, p, {"auto_ok": ok})


REASONING = [
    ("profit_max", "Фирма на совершенно конкурентном рынке: TC = 100 + 10Q + Q², цена P = 50. "
     "Найдите оптимальный выпуск и прибыль. В конце «Ответ: Q = …, прибыль = …».",
     lambda t: bool(re.search(r"Q\s*=\s*20\b", t)) and "300" in t),
    ("tax_incidence", "Спрос Qd = 120 − P, предложение Qs = 2P. Ввели потоварный налог 6 на продавцов. "
     "Найдите новую цену для покупателей. В конце «Ответ: …».",
     lambda t: bool(re.search(r"Ответ:\s*44\b", t))),
]


def b_thinking() -> None:
    for name, prompt, checker in REASONING:
        for mode_name, mode, cap in (("off", NON_THINKING, 900), ("on", THINKING, 2500)):
            if mode_name not in THINK_RUNS:
                continue
            for i in range(3 if mode_name == "off" else 2):
                data, p = call(chat(prompt, mode=mode, max_tokens=cap))
                text = data["choices"][0]["message"].get("content") or ""
                record("thinking", {"task": name, "mode": mode_name, "i": i}, data, p, {"auto_ok": checker(text)})


def sdk_variants(variants: dict, block: str) -> None:
    """Load each configuration and measure it, in two rounds with ABBA order (A B C, then C B A).

    Running variants back to back would confound them with drift (heat, growing swap, page cache);
    the reversed second round balances position. 3 decode + 2 prefill per round = 6 + 4 per variant,
    enough to detect ~1.3 tok/s decode and ~8% prefill differences at 80% power.
    """
    import lmstudio as lms
    from lmstudio import LlmLoadModelConfig
    names = list(variants)
    order = [(1, n) for n in names] + [(2, n) for n in reversed(names)]
    with lms.Client() as client:
        for pos, (rnd, name) in enumerate(order):
            for m in client.llm.list_loaded():
                m.unload()
            time.sleep(3)
            t0 = time.time()
            cfg = dict(variants[name])
            ratio = cfg.pop("gpu_ratio", 1.0)
            meta = {"variant": name, "round": rnd, "position": pos}
            try:
                client.llm.load_new_instance(MODEL, config=LlmLoadModelConfig(gpu={"ratio": ratio}, **cfg))
                meta["load_s"] = round(time.time() - t0, 1)
                time.sleep(5)
                print(json.dumps({**meta, **footprint(), **mem()}), flush=True)
                want = cfg.get("context_length")

                def served() -> int | None:
                    # After a GPU out-of-memory LM Studio silently respawns the model at its default context (8192);
                    # the request then succeeds but measures a different configuration. Check after every request.
                    ctxs = [m.get_context_length() for m in client.llm.list_loaded()]
                    got = ctxs[0] if len(ctxs) == 1 else None
                    if want and got != want:
                        raise RuntimeError(f"served context {ctxs} != requested {want} (silent reload)")
                    return got

                meta["served_ctx"] = served()
                for i in range(3):
                    data, p = call(chat(LESSON, max_tokens=300))
                    served()
                    record(block, {**meta, "kind": "decode", "i": i}, data, p)
                for i in range(2):
                    data, p = call(chat("Одним словом: о чём текст?", sys_prompt=nonce() + filler(2048), max_tokens=8))
                    served()
                    record(block, {**meta, "kind": "prefill", "i": i}, data, p)
            except Unsafe:
                raise
            except Exception as e:  # e.g. Metal out of memory -> HTTP 400/500; record it and go on
                err = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "block": block, **meta, "kind": "error",
                       "error": f"{type(e).__name__}: {str(e)[:300]}", **mem(), **footprint()}
                with OUT.open("a") as f:
                    f.write(json.dumps(err, ensure_ascii=False) + "\n")
                print(json.dumps(err, ensure_ascii=False), flush=True)
                time.sleep(5)
        for m in client.llm.list_loaded():
            m.unload()


def b_memory() -> None:
    sdk_variants({
        "A_mmap_ctx32k": dict(context_length=32768, try_mmap=True, keep_model_in_memory=True),
        "B_ram_ctx32k": dict(context_length=32768, try_mmap=False, keep_model_in_memory=True),
        "C_ram_ctx16k_kvq8": dict(context_length=16384, try_mmap=False, keep_model_in_memory=True,
                                  llama_k_cache_quantization_type="q8_0", llama_v_cache_quantization_type="q8_0"),
        "D_mmap_ctx8k": dict(context_length=8192, try_mmap=True, keep_model_in_memory=True),
    }, "memory")


def b_engine() -> None:
    # Flash attention OFF is not in this list on purpose: at ctx 32k it ran the GPU out of memory on 24 GB
    # (kIOGPUCommandBufferCallbackErrorOutOfMemory, LM Studio log 2026-12-03 05:19:44). See FINDINGS.md.
    sdk_variants({
        "FA_on_batch512": dict(context_length=32768, flash_attention=True, eval_batch_size=512),
        "FA_on_batch2048": dict(context_length=32768, flash_attention=True, eval_batch_size=2048),
    }, "engine")


BLOCKS = {"decode_repeat": b_decode_repeat, "decode_length": b_decode_length, "prefill_sizes": b_prefill_sizes,
          "prefix_cache": b_prefix_cache, "tools": b_tools, "quality": b_quality, "thinking": b_thinking,
          "memory": b_memory, "engine": b_engine}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default="all")
    a = ap.parse_args()
    names = list(BLOCKS) if a.blocks == "all" else a.blocks.split(",")
    random.seed()
    print(json.dumps({"start": time.strftime("%H:%M:%S"), "blocks": names, **mem()}), flush=True)
    try:
        lms_load()
        for n in names:
            print(json.dumps({"block_start": n, "at": time.strftime("%H:%M:%S")}), flush=True)
            try:
                BLOCKS[n]()
            except Unsafe:
                raise
            except Exception as e:  # one failing block must not cancel the rest of the run
                print(json.dumps({"block_error": n, "error": f"{type(e).__name__}: {str(e)[:300]}"}), flush=True)
                lms_load()
    except Unsafe as e:
        print(json.dumps({"stopped": str(e)}), flush=True)
    finally:
        lms_load()  # leave the default configuration loaded
        print(json.dumps({"end": time.strftime("%H:%M:%S"), **mem()}), flush=True)


if __name__ == "__main__":
    main()
