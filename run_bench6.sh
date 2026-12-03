#!/bin/zsh
# Cap re-run (bench6.py) after bench5: starts at 18:30, stops starting new draws at 23:15.
cd "$(dirname "$0")"
while pgrep -f run_bench5.sh >/dev/null || pgrep -f bench5.py >/dev/null; do sleep 30; done
echo "bench6 waiting for 18:30 ($(date +%T))"
uv run -q --with lmstudio python bench6.py --start-at 18:30 --deadline 23:15 2>&1 | tee results/bench6_console.log | tail -3
echo "bench6 end $(date +%T)"
