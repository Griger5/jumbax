"""Merge scaling jobs and compute speedup and efficiency."""

import argparse
from pathlib import Path

from benchmarks.scaling.main import BASE_DIR, load_config, save_results

def execution_environment(result: dict) -> tuple:
    rank = result["rank_results"][0]
    runtime = result.get("python_executable", result.get("jumbax_module"))
    return (bool(result["slurm_job_id"]), runtime, rank["device_kind"], rank["cuda_aware_mpi"], rank["versions"])

def merge_results(paths: list) -> dict:
    merged = {}

    for path in paths:
        result = load_config(path)
        config = result.pop("config")
        modes = merged.setdefault(result["device"], {})
        series = modes.setdefault(result["scaling"], {"config": config, "results": []})
        results = series["results"]

        if config != series["config"] or (results and execution_environment(results[0]) != execution_environment(result)):
            raise ValueError(f"{path} uses a different config or environment. Select files from one sweep per device and scaling mode.")

        results.append(result)

    for modes in merged.values():
        for mode, series in modes.items():
            results = series["results"]
            results.sort(key=lambda result: result["ranks"])
            baseline = min((result["best_seconds"] for result in results if result["ranks"] == 1), default=None)

            for result in results:
                ranks = result["ranks"]
                speedup = None
                if baseline is not None:
                    ratio = baseline / result["best_seconds"]
                    speedup = ratio if mode == "strong" else ranks * ratio

                result["speedup"] = speedup
                result["efficiency"] = speedup / ranks if speedup is not None else None

    return merged

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=BASE_DIR.parent / "results")
    parser.add_argument("files", type=Path, nargs="*")
    args = parser.parse_args()

    paths = args.files or sorted((args.results_dir / "scaling").glob("scaling_*.json"))
    if not paths:
        parser.error(f"no scaling job results in {args.results_dir / 'scaling'}")

    results = merge_results(paths)
    output_path = args.results_dir / "scaling.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(results, output_path)
    print(f"Saved {output_path}")
