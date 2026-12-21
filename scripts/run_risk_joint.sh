#!/usr/bin/env bash
# Usage: bash scripts/run_risk_joint.sh [seed [episodes_per_topology [workers]]]
set -euo pipefail
cd "$(dirname "$0")/.."
seed=${1:-56}
episodes=${2:-50}
workers=${3:-16}
if (( $# > 3 )) || ! [[ "$seed" =~ ^[0-9]+$ && "$episodes" =~ ^[1-9][0-9]*$ && "$workers" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash scripts/run_risk_joint.sh [seed [episodes_per_topology [workers]]]" >&2
    exit 2
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
prefix="results/risk_joint_v092_${episodes}_seed${seed}"
mkdir -p results
resume=()
if [[ -f "$prefix.checkpoint.sqlite3" ]]; then
    resume=(--resume)
fi
exec python -u -m dav.benchmark \
    --profiles derived --topologies fanout random_dag \
    --policies joint_v1r1 risk_joint_eta01 risk_joint_eta025 risk_joint_eta05 \
        risk_joint_eta10 risk_joint_eps025 risk_joint_eps05 risk_joint_adaptive \
    --verification-budgets 5 --recovery-budgets 10 --recovery-semantics transactional \
    --episodes "$episodes" --seed "$seed" --workers "$workers" \
    --trace --progress-interval 10 --output "$prefix.csv" "${resume[@]}"
