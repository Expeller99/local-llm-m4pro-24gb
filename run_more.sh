#!/bin/zsh
# Queued after run_extra.sh: the engine block (batch 512 vs 2048, ABBA) cut short by the FA-off GPU OOM,
# and any bench3 block that has fewer rows than planned (crash or skip).
cd "$(dirname "$0")"
while kill -0 93399 2>/dev/null; do sleep 30; done
echo "run_more start $(date +%T)"
uv run -q --with lmstudio python bench2.py --blocks engine 2>&1 | tee results/bench2_engine_rerun_console.log
M=$(python3 missing_blocks.py)
echo "bench3 blocks to rerun: $M"
if [ -n "$M" ]; then uv run -q --with lmstudio python bench3.py --blocks "$M" 2>&1 | tee results/bench3_rerun_console.log; fi
echo "run_more end $(date +%T)"
