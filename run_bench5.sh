#!/bin/zsh
# After the 9B suite: power (macmon) + MGSM EN/RU for both models, same conditions.
# 9B (no MTP) first while it is the loaded model, then 27B with MTP (everyday config),
# then 27B without MTP for a like-for-like power/speed comparison with the 9B.
cd "$(dirname "$0")"
while pgrep -f run_9b.py >/dev/null; do sleep 30; done
echo "bench5 start $(date +%T)"
uv run -q --with lmstudio python bench5.py --model qwen3.5-9b --model-bytes 5680522464 --mtp off \
    --out results/qwen3.5-9b/bench5.jsonl 2>&1 | tee results/qwen3.5-9b/bench5_console.log | tail -2
uv run -q --with lmstudio python bench5.py --model qwen3.8-27b --mtp on --out results/bench5.jsonl \
    2>&1 | tee results/bench5_console.log | tail -2
uv run -q --with lmstudio python bench5.py --model qwen3.8-27b --mtp off --blocks power --out results/bench5.jsonl \
    2>&1 | tee -a results/bench5_console.log | tail -2
uv run -q --with lmstudio python -c "import bench2; bench2.lms_load()"
echo "bench5 end $(date +%T)"
