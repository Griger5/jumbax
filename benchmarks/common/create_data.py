import argparse
import sys
from pathlib import Path

import numpy as np
import xarray as xr

DATA_DIR = Path(__file__).resolve().parent / "data"

def gaussian_2d(height, width):
    y, x = np.ogrid[:height, :width]
    cy, cx = (height - 1) / 2, (width - 1) / 2
    sigma = min(height, width) / 6

    return np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2), dtype="float32")

def create_gaussian_benchmark(size_x, size_y, steps, halo, n_iters, name, *, output=None):
    psi = gaussian_2d(size_x, size_y)
    Cx = np.full((size_x + 1, size_y), -0.2, dtype="float32")
    Cy = np.full((size_x, size_y + 1), 0.5, dtype="float32")

    ds = xr.Dataset(
        {
            "psi": (("x", "y"), psi),
            "Cx": (("x_u", "y_u"), Cx),
            "Cy": (("x_v", "y_v"), Cy),
        },
        coords={
            "x": np.arange(size_x),
            "y": np.arange(size_y),
            "x_u": np.arange(size_x + 1),
            "y_u": np.arange(size_y),
            "x_v": np.arange(size_x),
            "y_v": np.arange(size_y + 1),
        },
    )

    ds.attrs["steps"] = steps
    ds.attrs["size_x"] = size_x
    ds.attrs["size_y"] = size_y
    ds.attrs["halo"] = halo
    ds.attrs["n_iters"] = n_iters

    output = Path(output) if output is not None else DATA_DIR / f"{name}.nc"
    output.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(output, format="NETCDF4")
    return output

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int)
    parser.add_argument("--ny", type=int)
    parser.add_argument("--start", type=int, help="Smallest square grid in the series")
    parser.add_argument("--end", type=int, help="Largest square grid in the series")
    parser.add_argument("--intermediate", type=int, help="Number of square grid sizes between the bounds (default: up to 9)")
    parser.add_argument("--steps", type=int, default=100, help="Simulation timesteps recorded as solver metadata")
    parser.add_argument("--halo", type=int, default=1, help="Halo width recorded as solver metadata")
    parser.add_argument("--n-iters", type=int, help="Iteration count (default: 1 through 3 for a range, 3 for one grid)")
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument("--output", type=Path, help="Output file path for a single grid")
    output_group.add_argument("--output-dir", type=Path, default=DATA_DIR, help="Directory for automatically named grids")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(sys.argv[1:] or ["--start", "32", "--end", "1024", "--overwrite"])

    if min(args.steps, args.halo) < 1 or (args.n_iters is not None and args.n_iters < 1):
        parser.error("steps, halo and n_iters must be positive")

    if args.start is not None or args.end is not None:
        if args.start is None or args.end is None or not 1 <= args.start <= args.end:
            parser.error("provide both --start and --end with 1 <= start <= end")
        if any(value is not None for value in (args.nx, args.ny, args.output)):
            parser.error("--nx, --ny and --output are for generating a single grid")

        max_intermediate = max(0, args.end - args.start - 1)
        intermediate = min(9, max_intermediate) if args.intermediate is None else args.intermediate
        if not 0 <= intermediate <= max_intermediate:
            parser.error(f"--intermediate must be between 0 and {max_intermediate} for this range")

        count = intermediate + (1 if args.start == args.end else 2)
        sizes = np.logspace(np.log2(args.start), np.log2(args.end), num=count, base=2).astype(int)
        sizes[0], sizes[-1] = args.start, args.end
        for i in range(1, count - 1):
            smallest = sizes[i - 1] + 1
            largest = args.end - (count - 1 - i)
            sizes[i] = min(max(smallest, sizes[i]), largest)

        iterations = range(1, 4) if args.n_iters is None else (args.n_iters,)
        grids = [
            (n, n, n_iters, args.output_dir / f"gaussian2d_{n}_{n_iters}.nc")
            for n_iters in iterations
            for n in sizes
        ]
    else:
        if args.nx is None or args.ny is None:
            parser.error("use --nx and --ny for one grid or --start and --end for a square grid series")
        if args.intermediate is not None:
            parser.error("--intermediate requires --start and --end")

        n_iters = args.n_iters if args.n_iters is not None else 3
        if min(args.nx, args.ny) < 1:
            parser.error("sizes must be positive")

        output = args.output or args.output_dir / f"gaussian2d_{args.nx}x{args.ny}_{n_iters}.nc"
        grids = [(args.nx, args.ny, n_iters, output)]

    if not args.overwrite:
        for _, _, _, output in grids:
            if output.exists():
                raise FileExistsError(output)

    for nx, ny, n_iters, output in grids:
        print(create_gaussian_benchmark(nx, ny, args.steps, args.halo, n_iters, output.stem, output=output))