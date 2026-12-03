#!/bin/zsh
# Overnight run on AC power. The memory block (weights copied into RAM, heaviest on swap) goes last,
# so a safety stop there cannot cut off the other tests.
cd "$(dirname "$0")"
echo "run_all start $(date +%T)"
uv run -q --with lmstudio python bench2.py --blocks decode_repeat,decode_length,prefill_sizes,prefix_cache,tools,quality,thinking,engine 2>&1 | tee results/bench2_console.log
uv run -q --with lmstudio python bench3.py --blocks mtp_prefill,mtp_tune,prefix_reuse,kv_quant,batch,ctx,offload,sustained 2>&1 | tee results/bench3_console.log
python3 bench.py 2>&1 | tee results/bench_console.log
uv run -q --with lmstudio python bench2.py --blocks memory 2>&1 | tee results/bench2_memory_console.log
python3 analyze.py > /dev/null
echo "run_all end $(date +%T)"
