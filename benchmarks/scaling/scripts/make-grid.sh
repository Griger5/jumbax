#!/bin/bash

set -e

device=${1:-gpu}
if (( $# > 1 )) || [[ "$device" != cpu && "$device" != gpu ]]; then
    echo "Usage: $0 [cpu|gpu]" >&2
    exit 2
fi

if [[ "$device" == gpu ]]; then
    : "${SCRATCH:?Set SCRATCH before running make-grid.sh}"
fi

grids=$(python -m benchmarks.scaling.config grids benchmarks/scaling/config.ares.json "$device")

while IFS=$'\t' read -r nx ny steps halo n_iters output; do
    [[ -n "$output" ]] || continue
    python benchmarks/common/create_data.py --nx "$nx" --ny "$ny" --steps "$steps" \
        --halo "$halo" --n-iters "$n_iters" --output "$output"
done <<< "$grids"