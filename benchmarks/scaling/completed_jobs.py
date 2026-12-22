import argparse
import json
import sys
from pathlib import Path

from benchmarks.scaling.main import load_config, load_run_config, result_series

def completed_jobs(config: dict) -> set:
    completed = set()
    results_dir = Path(config["results_dir"]) / "scaling"
    settings = dict(config)
    gpus_per_node = settings.pop("gpus_per_node", 8)

    for path in results_dir.glob("scaling_*.json"):
        try:
            result = load_config(path)
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            continue

        saved_config = result.get("config", {})
        saved_config["results_dir"] = config["results_dir"]
        saved_config.pop("gpus_per_node", None)
        if saved_config != settings:
            continue
        if result.get("python_executable") != sys.executable:
            continue

        job_id = result.get("slurm_job_id")
        if not job_id or not path.stem.endswith(f"_{job_id}") or not result.get("best_seconds"):
            continue

        series = result_series(result)
        ranks = result["ranks"]
        nodes = ranks if series == "cpu" else (ranks + gpus_per_node - 1) // gpus_per_node
        if series == "gpu_cuda_aware":
            nodes = 1
        if result["nodes"] == nodes:
            completed.add(f"scaling_{series}_{result['scaling']}_p{ranks}")

    return completed

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()

    config = load_run_config(args.config, args.device)
    for job_name in sorted(completed_jobs(config)):
        print(job_name)