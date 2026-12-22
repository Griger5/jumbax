#!/bin/bash

set -e

cpu_account="plgjumbax-cpu"
gpu_account="plgjumbax-gpu"

sweep=gpu
case "${1:-}" in
    cpu|gpu|cuda-aware)
        sweep=$1
        shift
        ;;
esac

if (( $# > 1 )) || [[ $# -eq 1 && "$1" != pilot ]]; then
    echo "Usage: $0 [cpu|gpu|cuda-aware] [pilot]" >&2
    exit 2
fi

series=$sweep
device=gpu
config=benchmarks/scaling/config.ares.json
pilot=${1:-}
export MPI4JAX_USE_CUDA_MPI=0

case "$sweep" in
    cpu)
        device=cpu
        ;;
    cuda-aware)
        series=gpu_cuda_aware
        export MPI4JAX_USE_CUDA_MPI=1
        ;;
esac

if [[ "$pilot" == pilot ]]; then
    config=benchmarks/scaling/config.json
elif [[ "$device" == gpu ]]; then
    : "${SCRATCH:?Set SCRATCH before submitting the full GPU sweep.}"
fi

if [[ "$sweep" == cuda-aware ]] && ! ompi_info --parsable --all | grep 'mpi_built_with_cuda_support:value:true$' > /dev/null; then
    echo "Load a CUDA-aware Open MPI build before running cuda-aware." >&2
    exit 2
fi

export JUMBAX_RESULTS_DIR="$PWD/benchmarks/results"
mkdir -p benchmarks/results/scaling
completed_jobs=$("$VIRTUAL_ENV/bin/python" -m benchmarks.scaling.completed_jobs "$config" --device "$device")
jobs=$("$VIRTUAL_ENV/bin/python" -m benchmarks.scaling.config jobs "$config" "$device")

while read -r scaling count gpus_per_node; do
    if [[ "$pilot" == pilot ]] && (( count > 2 )); then
        continue
    fi
    if [[ "$sweep" == cuda-aware ]] && (( count > gpus_per_node )); then
        continue
    fi

    job_name="scaling_${series}_${scaling}_p${count}"
    if grep -Fxq -- "$job_name" <<< "$completed_jobs"; then
        echo "Skipping $job_name (result exists)"
    elif [[ "$device" == cpu ]]; then
        sbatch --account="$cpu_account" --partition=plgrid --nodes="$count" --ntasks="$count" --ntasks-per-node=1 \
            --cpus-per-task=1 --mem="$(( count <= 2 ? 10000 : 8000 ))M" --time="$(( count <= 2 ? 20 : 10 ))" \
            --job-name="$job_name" benchmarks/scaling/scripts/sbatch-sim-runner.sh "$config" cpu "$scaling"
    else
        nodes=$(( (count + gpus_per_node - 1) / gpus_per_node ))
        per_node=$(( (count + nodes - 1) / nodes ))
        sbatch --account="$gpu_account" --partition=plgrid-gpu-v100 --nodes="$nodes" --ntasks="$count" \
            --cpus-per-task=4 --mem="$(( 8 * per_node ))G" --time=00:02:00 \
            --ntasks-per-node="$per_node" --gres="gpu:$per_node" --job-name="$job_name" \
            benchmarks/scaling/scripts/sbatch-sim-runner.sh "$config" gpu "$scaling"
    fi
done <<< "$jobs"