#!/usr/bin/env bash
# One bounded offline PPO run. Pass an absolute Unix deadline so a restart
# never extends the original training window.
set -euo pipefail
umask 077
out=${1:?output directory}
end=${2:?absolute stop time in seconds}
[[ "$end" =~ ^[0-9]+$ ]] || exit 2
remaining=$((end - $(date +%s)))
if (( remaining < 30 )) || [[ -e "$out/STOP" ]]; then exit 0; fi
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
hours=$(LC_ALL=C awk -v sec="$remaining" 'BEGIN { printf "%.8f", sec/3600 }')
resume=()
tune=()
# A third argument starts a new, isolated recovery fine-tune. On restart
# restore its own optimiser and progress, never the seed run's output.
if [[ -n "${3:-}" ]]; then
    tune=(--env-json '{"evidence":true,"focus":0.55}' --eval-env-json '{"focus":0.0}'
          --lr .00012 --eval-every 50)
    resume=(--init-from "$3" --eval-before)
fi
if [[ -n "${4:-}" ]]; then
    [[ "$4" == escape && -n "${3:-}" ]] || exit 2
    # 22% start in contact. Of the rest, focus 30% on near misses and floor hazards.
    tune=(--env-json '{"evidence":true,"focus":0.30,"contact_fraction":0.22,"recovery":true}'
          --contact-eval-envs 1024 --escape-head --lr .00009 --eval-every 75)
fi
if [[ -f "$out/latest.pt" ]]; then resume=(--resume "$out/latest.pt"); fi
exec "${PYTHON:-python3}" -u "$(dirname "$0")/mj_ppo.py" \
    --output "$out" --device cuda:0 --envs 1024 --eval-envs 1024 --eval-steps 200 \
    --seed 4217 --history 3 --hidden 192 --horizon 64 --minibatch 4096 --epochs 4 \
    --hours "$hours" --lr .0002 --eval-every 100 --save-every 30 --log-every 15 \
    "${tune[@]}" "${resume[@]}"
