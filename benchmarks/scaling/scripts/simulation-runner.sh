#!/bin/bash

set -e

cpu_account="plgjumbax-cpu"
gpu_account="plgjumbax-gpu"

cuda_aware=0
if [[ "${1:-}" == cuda-aware ]]; then
    cuda_aware=1
    shift
fi

results_dir=benchmarks/results
gpu_options=()
gpu_mem_gb=5

if (( $# == 0 )); then
    config=benchmarks/scaling/config.ares.json
    strong_ranks=({1..40})
    weak_ranks=(1 2 4 8 16 20 25 32 40 50)
elif [[ $# -eq 1 && "$1" == pilot ]]; then
    config=benchmarks/scaling/config.json
    strong_ranks=(1 2)
    weak_ranks=(1 2)
else
    echo "Usage: $0 [cuda-aware] [pilot]" >&2
    exit 2
fi

if [[ "$cuda_aware" == 1 ]]; then
    if ! ompi_info --parsable --all | grep 'mpi_built_with_cuda_support:value:true$' > /dev/null; then
        echo "Load a CUDA-aware Open MPI build before running cuda-aware." >&2
        exit 2
    fi

    config=benchmarks/scaling/config.ares.json
    results_dir=benchmarks/results/cuda-aware-large
    gpu_options=("--time=${JUMBAX_GPU_WALLTIME:-00:02:00}" "--output=$results_dir/scaling/%x_%j.log")
    gpu_mem_gb=8
    export MPI4JAX_USE_CUDA_MPI=1
    export JUMBAX_RESULTS_DIR="$PWD/$results_dir"

    if [[ "${1:-}" == pilot ]]; then
        strong_ranks=(1 2 8 40)
        weak_ranks=(1 16 50)
    fi
fi

mkdir -p "$results_dir/scaling"

completed_jobs=$("$VIRTUAL_ENV/bin/python" -m benchmarks.scaling.completed_jobs "$config")

run() {
    local scaling=$1
    local count job_name nodes per_node
    shift

    for count in "$@"; do
        if [[ "$cuda_aware" != 1 ]]; then
            job_name="scaling_cpu_${scaling}_p${count}"
            if grep -Fxq -- "$job_name" <<< "$completed_jobs"; then
                echo "Skipping $job_name (result exists)"
            else
                sbatch --account="$cpu_account" --partition=plgrid --nodes="$count" --ntasks="$count" --ntasks-per-node=1 \
                    --cpus-per-task=1 --mem=3850M \
                    --job-name="$job_name" benchmarks/scaling/scripts/sbatch-sim-runner.sh "$config" cpu "$scaling"
            fi
        fi

        job_name="scaling_gpu_${scaling}_p${count}"
        if grep -Fxq -- "$job_name" <<< "$completed_jobs"; then
            echo "Skipping $job_name (result exists)"
        else
            nodes=$(( (count + 7) / 8 ))
            per_node=$(( (count + nodes - 1) / nodes ))
            sbatch --account="$gpu_account" --partition=plgrid-gpu-v100 --nodes="$nodes" --ntasks="$count" \
                --cpus-per-task=4 --mem="$(( gpu_mem_gb * per_node ))G" --ntasks-per-node="$per_node" --gres="gpu:$per_node" --job-name="$job_name" \
                "${gpu_options[@]}" benchmarks/scaling/scripts/sbatch-sim-runner.sh "$config" gpu "$scaling"
        fi
    done
}

run strong "${strong_ranks[@]}"
run weak "${weak_ranks[@]}"