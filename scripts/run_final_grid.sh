#!/usr/bin/env bash
# Final MI-Arena experiment grid: 3 main seeds + 5 ablations x 2 seeds, 3 runs in parallel (2 CPU threads each).
# Resumable: a run whose runs/train/<name>/done.json exists is skipped.
#   nohup scripts/run_final_grid.sh > runs/final_grid.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-$(cd ../segundo_taller && pwd)/.venv/bin/python}"
jobs=()
for s in 42 43 44; do jobs+=("arena_s$s|--seed $s"); done
for s in 42 43; do
  jobs+=("arena_noae_s$s|--seed $s --no-ae")
  jobs+=("arena_noreal_s$s|--seed $s --no-realism")
  jobs+=("arena_linear_s$s|--seed $s --linear")
  jobs+=("arena_frozeneval_s$s|--seed $s --frozen-evaluator")
  jobs+=("arena_shared_s$s|--seed $s --shared-client")
done
run_one() {
  name="${1%%|*}"; args="${1#*|}"
  if [[ -f "runs/train/$name/done.json" ]]; then echo "skip $name"; return; fi
  echo "=== $(date +%H:%M) start $name"
  env -u VIRTUAL_ENV "$PYTHON" -u -m src.train $args --threads 2 --run-name "$name" > "runs/train_$name.log" 2>&1
  echo "=== $(date +%H:%M) end $name ($?)"
}
export -f run_one; export PYTHON
printf '%s\n' "${jobs[@]}" | xargs -P 3 -I{} bash -c 'run_one "$@"' _ {}
echo "=== $(date +%H:%M) grid finished"
