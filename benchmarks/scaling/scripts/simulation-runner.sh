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

completed_jobs=$("$VIRTUAL_ENV/bin/python" -m benchmarks.scaling.completed_jobs "$config")

run() {
    local scaling=$1
    local count job_name nodes per_node
    shift

    for count in "$@"; do
        job_name="scaling_cpu_${scaling}_p${count}"
        if grep -Fxq -- "$job_name" <<< "$completed_jobs"; then
            echo "Skipping $job_name (result exists)"
        else
            sbatch --account="$cpu_account" --exclude=ac0001,ac0002,ac0097 --partition=plgrid --nodes="$count" --ntasks="$count" --ntasks-per-node=1 --cpus-per-task=1 --mem="$(( count <= 2 ? 10240 : 7700 ))M" --job-name="$job_name" benchmarks/scaling/scripts/sbatch-sim-runner.sh "$config" cpu "$scaling"
        fi

        job_name="scaling_gpu_${scaling}_p${count}"
        if grep -Fxq -- "$job_name" <<< "$completed_jobs"; then
            echo "Skipping $job_name (result exists)"
        else
            nodes=$(( (count + 7) / 8 ))
            per_node=$(( (count + nodes - 1) / nodes ))
            sbatch --account="$gpu_account" --partition=plgrid-gpu-v100 --nodes="$nodes" --ntasks="$count" --cpus-per-task=4 --mem="$(( 5 * per_node ))G" --ntasks-per-node="$per_node" --gres="gpu:$per_node" --job-name="$job_name" benchmarks/scaling/scripts/sbatch-sim-runner.sh "$config" gpu "$scaling"
        fi
    done
}

run strong "${strong_ranks[@]}"
run weak "${weak_ranks[@]}"
