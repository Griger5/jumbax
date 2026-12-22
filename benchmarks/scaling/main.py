import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]

def resolve_path(path_str: str, base_dir: Path = BASE_DIR) -> Path:
    path = Path(os.path.expandvars(path_str)).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()

def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def load_run_config(path: Path, device: str = "cpu") -> dict:
    path = path.resolve()
    config = load_config(path)
    config.update(config.pop("devices", {}).get(device, {}))
    config["results_dir"] = os.environ.get("JUMBAX_RESULTS_DIR", config["results_dir"])
    for key in ("data_dir", "reuse_data_dir", "results_dir"):
        config[key] = str(resolve_path(config[key], path.parent))
    return config

def result_series(result: dict) -> str:
    if result["device"] == "gpu" and result["rank_results"][0].get("cuda_aware_mpi") == "1":
        return "gpu_cuda_aware"
    return result["device"]

def select_ranks(config: dict, mode: str, ranks: list) -> list:
    configured = config[f"{mode}_ranks"]
    if not configured or any(type(rank) is not int or rank < 1 for rank in configured) or configured != sorted(set(configured)) or configured[0] != 1:
        raise ValueError(f"{mode}_ranks must contain sorted, unique, positive integers starting at 1")
    if ranks and not set(ranks).issubset(configured):
        raise ValueError(f"requested ranks must be in {mode}_ranks")
    return sorted(set(ranks)) if ranks else configured

def grid_shape(config: dict, mode: str, ranks: int) -> tuple:
    if mode == "strong":
        return tuple(config["strong_shape"])

    nx, ny = config["weak_local_shape"]
    return nx * ranks, ny

def grid_path(config: dict, nx: int, ny: int) -> Path:
    iters = config["n_iters"]
    reused = Path(config["reuse_data_dir"]) / f"gaussian2d_{nx}_{iters}.nc"
    if nx == ny and reused.is_file():
        return reused

    return Path(config["data_dir"]) / f"gaussian2d_{nx}x{ny}_{iters}.nc"

def save_results(results: dict, output_path: Path):
    with tempfile.TemporaryDirectory(dir=output_path.parent) as tmp:
        path = Path(tmp) / output_path.name
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, sort_keys=True)
        path.replace(output_path)

def collect_results(case: dict, output_path: Path) -> dict:
    rank_results = []

    for rank in range(case["ranks"]):
        rank_path = output_path.with_name(f"{output_path.stem}_rank{rank}.json")

        with open(rank_path, encoding="utf-8") as f:
            result = json.load(f)

        if result["rank"] != rank or len(result["times"]) != case["repeats"]:
            raise ValueError(f"unexpected rank or repeat count in {rank_path}")

        rank_results.append(result)

    if case["device"] == "gpu":
        assignments = [(r["host"], r["cuda_visible_devices"], r["device"]) for r in rank_results]
        if len(set(assignments)) != len(assignments):
            raise RuntimeError("multiple MPI ranks selected the same GPU")

    rank_times = [[r["times"][repeat] for r in rank_results] for repeat in range(case["repeats"])]
    maxima = [max(times) for times in rank_times]
    best = min(maxima)

    return {
        "scaling": case["scaling"],
        "ranks": case["ranks"],
        "nodes": len({r["host"] for r in rank_results}),
        "device": case["device"],
        "global_shape": case["global_shape"],
        "data_path": case["data_path"],
        "steps": case["steps"],
        "n_iters": case["n_iters"],
        "dtype": case["dtype"],
        "rank_results": rank_results,
        "rank_seconds_by_repeat": rank_times,
        "max_rank_seconds_by_repeat": maxima,
        "best_seconds": best,
        "best_seconds_per_step": best / case["steps"],
        "median_seconds_per_step": statistics.median(maxima) / case["steps"],
    }

def run_worker(command: list, log_path: Path, timeout: int):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    with log_path.open("w") as log, subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as process:
        try:
            code = process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise

    if code:
        output = log_path.read_text(encoding="utf-8", errors="replace").strip()
        if not output:
            output = "No output was captured from the MPI launcher or workers."
        raise RuntimeError(f"MPI worker failed (launcher exit code {code}):\n{output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BASE_DIR / "config.json")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--scaling", choices=("strong", "weak", "all"), default="all")
    parser.add_argument("--ranks", type=int, nargs="+")
    parser.add_argument("--launcher", choices=("mpiexec", "srun"), default="mpiexec")
    parser.add_argument("--launcher-arg", action="append", default=[])
    args = parser.parse_args()

    if any(int(os.environ.get(key, "1")) > 1 for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE")):
        parser.error("Run this driver once with python; it launches MPI itself")

    config = load_run_config(args.config, args.device)
    modes = ["strong", "weak"] if args.scaling == "all" else [args.scaling]
    ranks_by_mode = {mode: select_ranks(config, mode, args.ranks) for mode in modes}

    for key in ("nt", "n_iters", "halo", "warmup", "repeats", "timeout_seconds"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")

    interval_ms = config.get("gpu_sample_interval_ms", 0)
    if type(interval_ms) is not int or interval_ms < 0:
        raise ValueError("gpu_sample_interval_ms must be a nonnegative integer")

    if config["dtype"] not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")

    for key in ("strong_shape", "weak_local_shape"):
        if len(config[key]) != 2 or any(n < config["halo"] for n in config[key]):
            raise ValueError(f"{key} must contain two dimensions >= halo")

    results_dir = Path(config["results_dir"]) / "scaling"
    job_id = os.environ.get("SLURM_JOB_ID")
    results_dir.mkdir(parents=True, exist_ok=True)

    for mode, ranks in ranks_by_mode.items():
        for count in ranks:
            nx, ny = grid_shape(config, mode, count)
            if nx // count < config["halo"]:
                raise ValueError("too many ranks for this grid and halo")

            path = grid_path(config, nx, ny)
            if not path.is_file():
                raise FileNotFoundError(f"{path}; generate it with benchmarks/common/create_data.py")

            case = dict(config)
            case["scaling"] = mode
            case["ranks"] = count
            case["device"] = args.device
            case["global_shape"] = [nx, ny]
            case["data_path"] = str(path)
            case["steps"] = int(config["nt"])

            with tempfile.TemporaryDirectory(prefix=".scaling_", dir=results_dir) as tmp:
                tmp_path = Path(tmp)
                spec_path = tmp_path / "case.json"
                output_path = tmp_path / "result.json"
                log_path = tmp_path / "worker.log"
                save_results(case, spec_path)

                command = [args.launcher, "-n", str(count), *args.launcher_arg, sys.executable, "-m", "benchmarks.scaling.worker", "--spec", str(spec_path), "--output", str(output_path)]
                print(f"Running {mode}_p{count}: {nx} x {ny}", flush=True)
                run_worker(command, log_path, config["timeout_seconds"])

                result = collect_results(case, output_path)

            result["config"] = config
            result["slurm_job_id"] = job_id
            result["python_executable"] = sys.executable
            suffix = f"_{job_id}" if job_id else ""
            result_path = results_dir / f"scaling_{result_series(result)}_{mode}_p{count}{suffix}.json"
            save_results(result, result_path)
            print(f"  {result['best_seconds_per_step']:.6f} s/step. Saved {result_path}", flush=True)
