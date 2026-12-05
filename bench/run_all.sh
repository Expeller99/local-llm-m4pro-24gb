#!/bin/zsh
# Full reproduction in the order of the paper's stages (Section 3.3 of analysis_en.ipynb).
# Before starting: Mac on mains power in High Power mode (pmset -g custom), LM Studio installed, both models downloaded.
# Every script appends one JSON line per request to results/; the notebooks are rebuilt at the end.
set -e
cd "$(dirname "$0")/.."
B=(uv run -q --with lmstudio python)
python3 bench/fetch_data.py                                                   # benchmark subsets, seed 42 -> data/

# Stage 1: speed and load settings, Qwen3.8-27B
python3 bench/bench.py
$B bench/bench2.py --blocks decode_repeat,decode_length,prefill_sizes,prefix_cache,tools,quality,thinking,engine,memory
$B bench/bench3.py --blocks mtp_prefill,mtp_tune,prefix_reuse,kv_quant,batch,ctx,offload,sustained
$B bench/slots_test.py                                                        # CLI (1 slot) vs SDK (4 slots)
$B bench/ctx_boundary_cli.py                                                  # context ceiling

# Stage 2: quality, Qwen3.8-27B
python3 bench/bench4.py --blocks all

# Stage 3: stages 1-2 on Qwen3.5-9B -> results/qwen3.5-9b/
$B bench/run_9b.py --model qwen3.5-9b

# Stage 4: energy and MGSM English/Russian, both models
$B bench/bench5.py --model qwen3.5-9b --model-bytes 5680522464 --mtp off --out results/qwen3.5-9b/bench5.jsonl
$B bench/bench5.py --model qwen3.8-27b --mtp on --out results/bench5.jsonl
$B bench/bench5.py --model qwen3.8-27b --mtp off --blocks power --out results/bench5.jsonl

# Stage 5: re-run of answers cut by the answer-length cap (gentle mode: pauses when the GPU is hot)
$B bench/bench6.py --model qwen3.5-9b --deadline 23:59
$B bench/bench6.py --model qwen3.8-27b --deadline 23:59

# Check every load against LM Studio's log, then build both notebooks
python3 bench/audit_loads.py && python3 bench/audit_loads.py results/qwen3.5-9b
uv run -q --with pandas --with matplotlib --with scipy --with statsmodels --with ipython --with jupyter \
    python analysis/build_paper.py --execute
