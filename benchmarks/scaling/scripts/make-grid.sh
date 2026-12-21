#!/bin/bash

set -e

if (( $# )); then
    echo "Usage: $0" >&2
    exit 2
fi

make_grid() {
    local nx=$1 ny=$2
    local output_dir=benchmarks/scaling/data

    test -f "$output_dir/gaussian2d_${nx}x${ny}_3.nc" || python benchmarks/common/create_data.py --nx "$nx" --ny "$ny" --steps 36 --n-iters 3 --output-dir "$output_dir"
}

make_grid 16384 16384
for ranks in 1 2 4 8 16 20 25 32 40 50; do
    make_grid "$((2048 * ranks))" 2048
done