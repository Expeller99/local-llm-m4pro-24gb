#!/bin/zsh
# Run the whole suite for the models in bench/models.toml, then rebuild the notebooks.
#
#   bench/run_all.sh                     every registry model that has no results yet (models already measured are listed and skipped)
#   bench/run_all.sh <key> [<key> ...]   only these models (a model with results needs: bench/suite.py <key> --append)
#   bench/run_all.sh --dry-run [<key>]   the same without LM Studio: fake server, rows to a temp folder, schema check
#   bench/run_all.sh --paper             the paper's original command sequence (27B rows into results/, 9B into results/qwen3.5-9b/)
#
# Before a real run: Mac on mains power in High Power mode (pmset -g custom), LM Studio installed, the models downloaded,
# nothing heavy running. Every request appends one JSON line to results/<key>/; the run stops itself if free RAM, swap,
# disk or battery go out of range, and unloads the model at the end.
set -e
cd "$(dirname "$0")/.."
B=(uv run -q --with lmstudio python)
NB=(uv run -q --with pandas --with matplotlib --with scipy --with statsmodels --with ipython --with jupyter python)

if [[ "$1" == "--paper" ]]; then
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
  $NB analysis/build_paper.py --execute
  exit 0
fi

DRY=()
if [[ "$1" == "--dry-run" ]]; then DRY=(--dry-run); shift; fi

[[ -s data/gsm8k.jsonl ]] || python3 bench/fetch_data.py                       # subsets are fixed (seed 42): fetch once

if (( $# )); then
  KEYS=("$@")
else
  KEYS=()
  for k in $(python3 -c 'import sys; sys.path.insert(0, "bench"); import registry; print(*registry.load_all())'); do
    dir=$(python3 -c "import sys; sys.path.insert(0, 'bench'); import registry; print(registry.get('$k').results_dir)")
    have=("$dir"/*.jsonl(N))                                                    # (N): no error when nothing matches
    if (( ${#DRY} )) || (( ${#have} == 0 )); then
      KEYS+=("$k")
    else
      echo "skip $k: already measured in ${dir#$PWD/} (re-run: bench/suite.py $k --append)"
    fi
  done
fi

for k in "${KEYS[@]}"; do
  echo "=== $k ==="
  if (( ${#DRY} )); then
    python3 bench/suite.py "$k" --dry-run | tail -n 60
  else
    caffeinate -is $B bench/suite.py "$k" --blackbox
  fi
done

# The notebooks read the paper's two models; new models enter them after the N-model analysis
# (planning/universal_suite_ru.md, part 4).
(( ${#DRY} )) || $NB analysis/build_paper.py --execute
