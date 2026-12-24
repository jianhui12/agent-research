#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
seed=${1:-56}
episodes=${2:-50}
workers=${3:-16}
if (( $# > 3 )) || ! [[ "$seed" =~ ^[0-9]+$ && "$episodes" =~ ^[1-9][0-9]*$ && "$workers" =~ ^[1-9][0-9]*$ ]]; then
    echo "用法: bash scripts/run_timing.sh 种子 每种拓扑任务数 并行进程数" >&2
    exit 2
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
prefix="results/timing_v094_${episodes}_seed${seed}"
mkdir -p results
resume=()
if [[ -f "$prefix.checkpoint.sqlite3" ]]; then
    resume=(--resume)
fi
exec python -u -m dav.benchmark \
    --profiles derived --topologies fanout random_dag \
    --policies risk_joint_zero risk_joint_recover_only risk_joint_defer risk_joint_adaptive \
        timing_rd_value timing_rd_reserve timing_rd_both timing_f_value timing_f_reserve timing_f_both \
    --verification-budgets 5 --recovery-budgets 10 --recovery-semantics transactional \
    --episodes "$episodes" --seed "$seed" --workers "$workers" \
    --trace --progress-interval 20 --output "$prefix.csv" "${resume[@]}"
