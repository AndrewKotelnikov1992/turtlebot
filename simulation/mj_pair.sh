#!/usr/bin/env bash
# Two offline arms on one GPU. Equal updates, seed and observation width.
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
out=${1:?output directory}
end=${2:?absolute stop time in seconds}
updates=${3:-3600}
[[ "$end" =~ ^[0-9]+$ && "$updates" =~ ^[1-9][0-9]*$ ]] || exit 2
cd "$out"
test -s seed.pt
exec 9>pair.lock
flock -n 9 || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
python=${PYTHON:-python3}

arm() {
    local name=$1 imu=$2 remaining hours
    [[ ! -e "$name/complete" && ! -e "$name/STOP" ]] || return 0
    remaining=$((end - $(date +%s)))
    (( remaining >= 30 )) || return 0
    hours=$(LC_ALL=C awk -v sec="$remaining" 'BEGIN { printf "%.8f", sec/3600 }')
    local source=(--init-from "$PWD/seed.pt" --eval-before)
    if [[ -s "$name/latest.pt" ]]; then source=(--resume "$PWD/$name/latest.pt"); fi
    "$python" -u "$src/mj_ppo.py" --device cuda:0 --output "$PWD/$name" \
      --envs 1024 --eval-envs 1024 --contact-eval-envs 1024 --eval-steps 200 \
      --seed 4217 --history 3 --hidden 192 --horizon 64 --minibatch 4096 --epochs 4 \
      --env-json '{"evidence":true,"focus":0.30,"contact_fraction":0.20,"recovery":true,"mirror":true,"retry_mix":true,"detour":true,"imu":'"$imu"'}' \
      --escape-head --lr .00007 --eval-every 100 --save-every 40 --log-every 20 \
      --hours "$hours" --updates "$updates" "${source[@]}" >> "$name.log" 2>&1
    # A partial run stopped by signal/deadline is never labelled a full A/B.
    if tail -n 1 "$name/metrics.jsonl" | grep -q '"reason": "updates"'; then
        touch "$name/complete"
    fi
}

arm wheels false &
wheels=$!
arm imu true &
imu=$!
status=0
wait "$wheels" || status=$?
wait "$imu" || status=$?
(( status == 0 )) || exit "$status"
if [[ -f wheels/complete && -f imu/complete && ! -e comparison.json ]]; then
    "$python" "$src/mj_compare.py" seed.pt wheels/best.pt imu/best.pt \
      --retry-trials --output "comparison-$$.tmp" >> compare.log 2>&1
    mv "comparison-$$.tmp" comparison.json
fi
