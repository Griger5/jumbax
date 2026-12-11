#!/bin/bash

#SBATCH --time=00:20:00
#SBATCH --output=benchmarks/results/scaling/%x_%j.log
#SBATCH --export=ALL

set -e

config=$1
device=$2
scaling=$3

map_by="slot:PE=${SLURM_CPUS_PER_TASK:-1}"
bind_to=core

if [[ "$device" == gpu ]]; then
    map_by=slot
    bind_to=none
fi

exec "${VIRTUAL_ENV:?Activate the Jumbax venv before submitting jobs}/bin/python" -m benchmarks.scaling.main --config "$config" --device "$device" --scaling "$scaling" --ranks "${SLURM_NTASKS:?Missing Slurm task count}" \
    --launcher-arg=--map-by "--launcher-arg=$map_by" --launcher-arg=--bind-to "--launcher-arg=$bind_to"
