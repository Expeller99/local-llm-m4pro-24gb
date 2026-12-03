"""Does the load path matter? lms CLI (--parallel 1 -> n_slots=1) vs LM Studio SDK (no parallel option -> n_slots=4).

Same model, context 32k, flash attention, MTP, all layers on GPU (gpu ratio 1.0, like `--gpu max`;
the SDK default here was 0.92, which slowed decode by ~25% and confounded the first attempt). ABBA order (cli, sdk, sdk, cli), two rounds. After each load the
first request is a warm-up recorded as kind="warmup" (the first request after a reload was 30-40% slower in the
engine block), then 3 decode + 2 prefill requests as in sdk_variants. Rows go to results/bench2.jsonl, block
"load_path".
"""
import json
import time

import bench2
from bench2 import LESSON, call, chat, filler, nonce, record


def sdk_load() -> None:
    import lmstudio as lms
    from lmstudio import LlmLoadModelConfig
    bench2.subprocess.run([str(bench2.LMS), "unload", "--all"], capture_output=True)
    with lms.Client() as c:
        c.llm.load_new_instance(bench2.MODEL, config=LlmLoadModelConfig(gpu={"ratio": 1.0}, context_length=32768, flash_attention=True))


def served() -> list:
    """(context, parallel slots) of every loaded instance, from `lms ps` - catches silent respawns and stray unloads."""
    out = bench2.subprocess.run([str(bench2.LMS), "ps", "--json"], capture_output=True, text=True).stdout
    return [(m.get("contextLength"), m.get("parallel")) for m in json.loads(out)]


def check(path: str) -> list:
    now = served()
    want = [(32768, 1 if path == "cli" else 4)]
    if now != want:
        raise RuntimeError(f"served {now} != expected {want} (silent reload or outside unload)")
    return now


order = [(1, "cli"), (1, "sdk"), (2, "sdk"), (2, "cli")]
for pos, (rnd, path) in enumerate(order):
    t0 = time.time()
    bench2.lms_load(32768) if path == "cli" else sdk_load()
    meta = {"variant": f"{path}_ctx32k", "load_path": path, "round": rnd, "position": pos,
            "load_s": round(time.time() - t0, 1), "served_ctx": 32768}
    check(path)
    time.sleep(5)
    data, p = call(chat(LESSON, max_tokens=300))
    check(path)
    record("load_path", {**meta, "kind": "warmup"}, data, p)
    for i in range(3):
        data, p = call(chat(LESSON, max_tokens=300))
        check(path)
        record("load_path", {**meta, "kind": "decode", "i": i}, data, p)
    for i in range(2):
        data, p = call(chat("Одним словом: о чём текст?", sys_prompt=nonce() + filler(2048), max_tokens=8))
        check(path)
        record("load_path", {**meta, "kind": "prefill", "i": i}, data, p)
bench2.lms_load()
