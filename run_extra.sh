#!/bin/zsh
# Queued after run_all.sh: clean repeat of the blocks that overlapped the 9B download, then standard benchmarks.
cd "$(dirname "$0")"
while kill -0 77730 2>/dev/null; do sleep 30; done
echo "run_extra start $(date +%T)"
uv run -q --with lmstudio python bench2.py --blocks decode_repeat,decode_length,prefill_sizes 2>&1 | tee results/bench2_rerun_console.log
python3 bench4.py --blocks all 2>&1 | tee results/bench4_console.log
python3 analyze.py > /dev/null
echo "run_extra end $(date +%T)"
