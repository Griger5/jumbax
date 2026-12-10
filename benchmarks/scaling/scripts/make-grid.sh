#!/bin/bash

set -e

if (( $# )); then
    echo "Usage: $0" >&2
    exit 2
fi

make_grid() {
    local nx=$1 ny=$2
    local output="benchmarks/scaling/data/gaussian2d_${nx}x${ny}_3.nc"

    test -f "$output" || python benchmarks/common/create_data.py \
        --nx "$nx" --ny "$ny" --steps 10 --n-iters 3 --output "$output"
}

make_grid 8192 8192
for ranks in 2 4 8 16 20 25 32 40 50; do
    make_grid "$((1024 * ranks))" 1024
done
