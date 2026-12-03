"""Largest working context with the everyday load path: `lms load -c N --parallel 1` (n_slots=1), MTP on.

SDK loads (n_slots=4) failed at 36k-48k (FINDINGS #8). Here each size is loaded with the CLI, the served context is
checked with `lms ps`, then: warm-up, 2 decode, 1 prefill of ~2k, and - only if those pass - one long prompt that
fills ~85% of the window, since a window that loads but cannot hold a long document is not usable.
Rows: results/bench2.jsonl, block "ctx_boundary_cli".
"""
import json
import subprocess
import sys
import time

import bench2
from bench2 import LESSON, LMS, MODEL, Unsafe, call, chat, filler, mem, nonce, record


def served() -> list:
    out = subprocess.run([str(LMS), "ps", "--json"], capture_output=True, text=True).stdout
    try:
        return [m.get("contextLength") for m in json.loads(out)]
    except Exception:
        return [out[:200]]


SIZES = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [36, 40, 44, 48]  # in k tokens
for k in SIZES:
    n = k * 1024
    t0 = time.time()
    bench2.lms_load(n)
    meta = {"variant": f"cli_ctx{k}k", "load_path": "cli", "load_s": round(time.time() - t0, 1)}
    try:
        meta["served_ctx"] = served()
        time.sleep(5)
        steps = [("warmup", LESSON, None, 300)] + [("decode", LESSON, None, 300)] * 2 + \
                [("prefill", "Одним словом: о чём текст?", nonce() + filler(2048), 8),
                 ("long_prefill", "Одним словом: о чём текст?", nonce() + filler(int(n * 0.85)), 8)]
        for i, (kind, user, sys_prompt, cap) in enumerate(steps):
            data, p = call(chat(user, sys_prompt=sys_prompt, max_tokens=cap))
            now = served()
            if now != meta["served_ctx"] or now != [n]:
                raise RuntimeError(f"served context {now} != requested {n} (silent reload)")
            record("ctx_boundary_cli", {**meta, "kind": kind, "i": i}, data, p)
    except Unsafe:
        raise
    except Exception as e:
        err = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "block": "ctx_boundary_cli", **meta, "kind": "error",
               "error": f"{type(e).__name__}: {str(e)[:300]}", **mem()}
        with bench2.OUT.open("a") as f:
            f.write(json.dumps(err, ensure_ascii=False) + "\n")
        print(json.dumps(err, ensure_ascii=False), flush=True)
        time.sleep(5)
bench2.lms_load()
