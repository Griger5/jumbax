import argparse
from pathlib import Path

from benchmarks.scaling.main import grid_path, grid_shape, load_run_config, select_ranks

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", choices=("jobs", "grids"))
    parser.add_argument("config", type=Path)
    parser.add_argument("device", choices=("cpu", "gpu"))
    args = parser.parse_args()

    config = load_run_config(args.config, args.device)
    if args.output == "jobs":
        for mode in ("strong", "weak"):
            for ranks in select_ranks(config, mode, []):
                print(mode, ranks, config.get("gpus_per_node", 8))
        return

    shapes = [grid_shape(config, "strong", 1)]
    shapes.extend(grid_shape(config, "weak", ranks) for ranks in select_ranks(config, "weak", []))
    for nx, ny in dict.fromkeys(shapes):
        path = grid_path(config, nx, ny)
        if not path.is_file():
            print(nx, ny, config["nt"], config["halo"], config["n_iters"], path, sep="\t")

if __name__ == "__main__":
    main()