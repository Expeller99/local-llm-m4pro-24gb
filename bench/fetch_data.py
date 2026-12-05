#!/usr/bin/env python3
"""Fetch fixed random subsets of public benchmarks via the Hugging Face datasets-server API.

Subsets are sampled with a fixed seed, so the same questions are used for every model.
Writes data/<name>.jsonl. Licences: GSM8K (MIT), MMLU (MIT), Global-MMLU (Apache-2.0), HumanEval (MIT).
"""
import json
import random
import time
import urllib.parse
import urllib.error
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data"
API = "https://datasets-server.huggingface.co/rows"


def get(url: str) -> dict:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503):
                raise
            time.sleep(10 * (attempt + 1))
        except (TimeoutError, urllib.error.URLError):
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("rate limited: " + url)


def rows(dataset: str, config: str, split: str, total: int) -> list[dict]:
    got = []
    for off in range(0, total, 100):
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                    "offset": off, "length": min(100, total - off)})
        got += [x["row"] for x in get(f"{API}?{q}")["rows"]]
        time.sleep(1.5)
    return got


def size(dataset: str, config: str, split: str) -> int:
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": 0, "length": 1})
    return get(f"{API}?{q}")["num_rows_total"]


def save(name: str, items: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    with (OUT / f"{name}.jsonl").open("w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(name, len(items))


def sample(dataset: str, config: str, split: str, k: int, seed: int = 42) -> list[dict]:
    allr = rows(dataset, config, split, size(dataset, config, split))
    return random.Random(seed).sample(allr, k)


def have(name: str) -> bool:
    return (OUT / f"{name}.jsonl").exists()


def mmlu_subset(dataset: str, subjects: tuple[str, ...], k: int) -> list[dict]:
    out = []
    for subj in subjects:
        for r in sample(dataset, subj, "test", k):
            r["subject"] = subj
            out.append(r)
    return out


if __name__ == "__main__":
    if not have("gsm8k"):
        save("gsm8k", sample("openai/gsm8k", "main", "test", 150))
    if not have("mmlu"):
        save("mmlu", mmlu_subset("cais/mmlu", ("high_school_macroeconomics", "high_school_microeconomics",
                                              "high_school_mathematics", "college_computer_science",
                                              "high_school_world_history"), 50))
    if not have("mmlu_ru"):
        # Russian MMLU: CohereLabs/Global-MMLU config "ru"; all rows of each subject via /filter, 50 sampled.
        ru = []
        for subj in ("high_school_macroeconomics", "high_school_microeconomics", "high_school_mathematics"):
            got, off = [], 0
            while True:
                q = urllib.parse.urlencode({"dataset": "CohereLabs/Global-MMLU", "config": "ru", "split": "test",
                                            "where": f"\"subject\"='{subj}'", "offset": off, "length": 100})
                page = get("https://datasets-server.huggingface.co/filter?" + q)["rows"]
                got += [x["row"] for x in page]
                off += 100
                if len(page) < 100:
                    break
                time.sleep(1.5)
            ru += [{"subject": r["subject"], "question": r["question"], "sample_id": r["sample_id"],
                    "choices": [r["option_a"], r["option_b"], r["option_c"], r["option_d"]],
                    "answer": "ABCD".index(r["answer"])} for r in random.Random(42).sample(got, 50)]
            time.sleep(2)
        save("mmlu_ru", ru)
    if not have("mmlu_pro"):
        # MMLU-Pro (TIGER-Lab, MIT): 10 options; the only knowledge benchmark on the official Qwen3.5-9B card
        # that we can also run. 50 per category, all rows of the category via /filter.
        pro = []
        for cat in ("economics", "math", "computer science"):
            got, off = [], 0
            while True:
                q = urllib.parse.urlencode({"dataset": "TIGER-Lab/MMLU-Pro", "config": "default", "split": "test",
                                            "where": f"\"category\"='{cat}'", "offset": off, "length": 100})
                page = get("https://datasets-server.huggingface.co/filter?" + q)["rows"]
                got += [x["row"] for x in page]
                off += 100
                if len(page) < 100:
                    break
                time.sleep(1.5)
            pro += random.Random(42).sample(got, 50)
            time.sleep(2)
        save("mmlu_pro", pro)
    if not have("mgsm"):
        # MGSM (juletxara/mgsm, CC BY-SA 4.0): the first 250 GSM8K test problems translated by humans. English and
        # Russian versions of the SAME problems -> a paired language comparison (McNemar), unlike MMLU vs Global-MMLU.
        en, ru = rows("juletxara/mgsm", "en", "test", 250), rows("juletxara/mgsm", "ru", "test", 250)
        assert len(en) == len(ru) == 250 and all(a["answer_number"] == b["answer_number"] for a, b in zip(en, ru))
        idx = sorted(random.Random(42).sample(range(250), 150))
        save("mgsm", [{"id": i, "question_en": en[i]["question"], "question_ru": ru[i]["question"],
                       "answer": en[i]["answer_number"]} for i in idx])
    if not have("humaneval"):
        save("humaneval", sample("openai/openai_humaneval", "openai_humaneval", "test", 60))
