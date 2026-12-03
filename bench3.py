#!/usr/bin/env python3
"""Follow-up tests for hypotheses found in other people's reports (see HYPOTHESES.md, H12-H17).

  mtp_prefill   H12  MTP on vs off: does MTP slow prompt processing on Apple Silicon?
  mtp_tune      H13  MTP draft length 1/2/3/4 and a 0.75 continue-probability gate, prose vs code
  prefix_reuse  H14  long system prompt reused: identical request vs same prefix + new question,
                     at ~1.5k / ~6k / ~11k tokens (llama.cpp keeps hybrid-model checkpoints sparsely)
  kv_quant      H15  KV cache f16 vs q8_0 at the same context (q8 reported to slow prefill on Metal)
  batch         H17  eval batch 256 and 1024 (512 and 2048 are in bench2 'engine')

Shares the request, probes and safety guard with bench2.py and writes to the same
results/bench2.jsonl, so analyze.py reads everything together.
Run:  uv run --with lmstudio python bench3.py --blocks all
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

from bench2 import (LESSON, LMS, MODEL, Unsafe, call, chat, filler, lms_load, mem, nonce, record,
                    sdk_variants)

CODE = ("Напиши на Python функцию, которая читает CSV с колонками date, amount и возвращает сумму "
        "по месяцам в виде словаря. С докстрингом и обработкой пустых строк. Только код.")


def lms_load_flags(*flags: str, ctx: int = 32768) -> float:
    subprocess.run([str(LMS), "unload", "--all"], capture_output=True)
    t0 = time.time()
    subprocess.run([str(LMS), "load", MODEL, "-c", str(ctx), "--gpu", "max", "--parallel", "1", *flags, "-y"],
                   capture_output=True)
    time.sleep(3)
    return round(time.time() - t0, 1)


def b_mtp_prefill() -> None:
    """MTP on/off in ABBA order (on, off, off, on) so drift does not masquerade as an MTP effect."""
    for rnd, mtp in ((1, "on"), (1, "off"), (2, "off"), (2, "on")):
        load_s = lms_load_flags("--speculative-draft-mtp" if mtp == "on" else "--no-speculative-draft-mtp")
        meta = {"mtp": mtp, "round": rnd, "load_s": load_s}
        for i in range(3):
            data, p = call(chat(LESSON, max_tokens=400))
            record("mtp_prefill", {**meta, "target_tokens": 0, "kind": "decode", "i": i}, data, p)
        for tok, n in ((2048, 2), (8192, 1)):
            for i in range(n):
                body = chat("Одним словом: о чём этот текст?", sys_prompt=nonce() + filler(tok), max_tokens=8)
                data, p = call(body)
                record("mtp_prefill", {**meta, "target_tokens": tok, "kind": "prefill", "i": i}, data, p)


def b_mtp_tune() -> None:
    configs = {
        "draft1": ["--speculative-draft-max-tokens", "1"],
        "draft2": ["--speculative-draft-max-tokens", "2"],
        "draft3": ["--speculative-draft-max-tokens", "3"],
        "draft4": ["--speculative-draft-max-tokens", "4"],
        "draft4_p075": ["--speculative-draft-max-tokens", "4", "--speculative-draft-min-continue-probability", "0.75"],
    }
    order = [(1, n) for n in configs] + [(2, n) for n in reversed(list(configs))]  # ABBA
    for rnd, name in order:
        load_s = lms_load_flags("--speculative-draft-mtp", *configs[name])
        for kind, prompt in (("prose", LESSON), ("code", CODE)):
            for i in range(2):
                data, p = call(chat(prompt, max_tokens=300))
                record("mtp_tune", {"config": name, "round": rnd, "kind": kind, "i": i, "load_s": load_s}, data, p)


def b_prefix_reuse() -> None:
    lms_load()
    for tok in (1500, 6000, 11000):
        for rep in range(2):
            sys_prompt = nonce() + filler(tok, offset=rep * 1009)
            steps = (("cold", "Одним словом: о чём этот текст?"),
                     ("identical", "Одним словом: о чём этот текст?"),
                     ("new_question", "Назови один раздел этого текста."))
            for attempt, q in steps:
                data, p = call(chat(q, sys_prompt=sys_prompt, max_tokens=8, fresh=False))
                record("prefix_reuse", {"target_tokens": tok, "rep": rep, "attempt": attempt}, data, p)


def b_kv_quant() -> None:
    sdk_variants({
        "kv_f16_ctx16k": dict(context_length=16384, flash_attention=True),
        "kv_q8_ctx16k": dict(context_length=16384, flash_attention=True,
                             llama_k_cache_quantization_type="q8_0", llama_v_cache_quantization_type="q8_0"),
    }, "kv_quant")


def b_batch() -> None:
    sdk_variants({
        "batch256": dict(context_length=32768, flash_attention=True, eval_batch_size=256),
        "batch1024": dict(context_length=32768, flash_attention=True, eval_batch_size=1024),
    }, "batch")


def b_sustained() -> None:
    """H9/H19: 20 long answers back to back; does speed drift down as the Mac heats up?"""
    lms_load()
    prompt = ("Напиши подробный конспект урока для 10 класса по теме «Инфляция»: определения, причины, "
              "виды, последствия, примеры, 8 задач с решениями.")
    for i in range(20):
        data, p = call(chat(prompt, max_tokens=800))
        record("sustained", {"i": i}, data, p)


def b_offload() -> None:
    """Does moving part of the work off the GPU relieve memory pressure (and at what speed cost)?"""
    sdk_variants({
        "gpu_ratio_0.85": dict(context_length=32768, gpu_ratio=0.85),
        "kv_on_cpu": dict(context_length=32768, offload_kv_cache_to_gpu=False),
    }, "offload")


def b_ctx() -> None:
    """Context length 4k and 64k (8k/16k/32k are in bench2 'memory'): footprint, swap, speed."""
    # 64k ran the GPU out of memory on the first request (FINDINGS.md #3); 48k and 64k with a q8 KV cache
    # locate the limit. A failing variant is recorded as an error row (sdk_variants) and the block goes on.
    sdk_variants({
        "ctx4k": dict(context_length=4096),
        "ctx48k": dict(context_length=49152),
        "ctx64k": dict(context_length=65536),
        "ctx64k_kvq8": dict(context_length=65536, llama_k_cache_quantization_type="q8_0",
                            llama_v_cache_quantization_type="q8_0"),
    }, "ctx")


BLOCKS = {"mtp_prefill": b_mtp_prefill, "mtp_tune": b_mtp_tune, "prefix_reuse": b_prefix_reuse,
          "kv_quant": b_kv_quant, "batch": b_batch, "offload": b_offload, "ctx": b_ctx,
          "sustained": b_sustained}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default="all")
    a = ap.parse_args()
    names = list(BLOCKS) if a.blocks == "all" else a.blocks.split(",")
    print(json.dumps({"start": time.strftime("%H:%M:%S"), "blocks": names, **mem()}), flush=True)
    try:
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
        lms_load()
        print(json.dumps({"end": time.strftime("%H:%M:%S"), **mem()}), flush=True)


if __name__ == "__main__":
    main()
