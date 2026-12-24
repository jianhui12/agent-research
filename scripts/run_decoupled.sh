#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
seed=${1:-56}
episodes=${2:-50}
workers=${3:-16}
if (( $# > 3 )) || ! [[ "$seed" =~ ^[0-9]+$ && "$episodes" =~ ^[1-9][0-9]*$ && "$workers" =~ ^[1-9][0-9]*$ ]]; then
    echo "用法: bash scripts/run_decoupled.sh 种子 每种拓扑任务数 并行进程数" >&2
    exit 2
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
prefix="results/decoupled_v093_${episodes}_seed${seed}"
mkdir -p results
resume=()
if [[ -f "$prefix.checkpoint.sqlite3" ]]; then
    resume=(--resume)
fi
exec python -u -m dav.benchmark \
    --profiles derived --topologies fanout random_dag \
    --policies joint_v1r1 risk_joint_zero risk_joint_verify_only risk_joint_recover_only \
        risk_joint_within risk_joint_defer risk_joint_within_defer risk_joint_adaptive \
    --verification-budgets 5 --recovery-budgets 10 --recovery-semantics transactional \
    --episodes "$episodes" --seed "$seed" --workers "$workers" \
    --trace --progress-interval 20 --output "$prefix.csv" "${resume[@]}"
