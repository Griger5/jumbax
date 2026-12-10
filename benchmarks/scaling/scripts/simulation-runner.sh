#!/bin/bash

set -e

cpu_account="plgjumbax-cpu"
gpu_account="plgjumbax-gpu"

if (( $# == 0 )); then
    config=benchmarks/scaling/config.ares.json
    strong_ranks=({1..40})
    weak_ranks=(1 2 4 8 16 20 25 32 40 50)
elif [[ $# -eq 1 && "$1" == pilot ]]; then
    config=benchmarks/scaling/config.json
    strong_ranks=(1 2)
    weak_ranks=(1 2)
else
    echo "Usage: $0 [pilot]" >&2
    exit 2
fi

mkdir -p benchmarks/results/scaling

run() {
    local scaling=$1
    local count nodes per_node
    shift

    for count in "$@"; do
        sbatch --account="$cpu_account" --partition=plgrid --nodes="$count" --ntasks="$count" --ntasks-per-node=1 \
            --cpus-per-task=1 --mem=3850M \
            --job-name="scaling_cpu_${scaling}_p${count}" \
            benchmarks/scaling/scripts/sbatch-sim-runner.sh "$config" cpu "$scaling"

        nodes=$(( (count + 7) / 8 ))
        per_node=$(( (count + nodes - 1) / nodes ))
        sbatch --account="$gpu_account" --partition=plgrid-gpu-v100 --nodes="$nodes" --ntasks="$count" \
            --cpus-per-task=4 --mem="$(( 5 * per_node ))G" \
            --ntasks-per-node="$per_node" --gres="gpu:$per_node" --job-name="scaling_gpu_${scaling}_p${count}" \
            benchmarks/scaling/scripts/sbatch-sim-runner.sh "$config" gpu "$scaling"
    done
}

run strong "${strong_ranks[@]}"
run weak "${weak_ranks[@]}"
