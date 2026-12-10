import argparse
import json
import sys
from pathlib import Path

from benchmarks.scaling.main import load_config, load_run_config

def completed_jobs(config: dict) -> set:
    completed = set()
    results_dir = Path(config["results_dir"]) / "scaling"

    for path in results_dir.glob("scaling_*.json"):
        try:
            result = load_config(path)
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            continue

        if result.get("config") != config:
            continue
        if result.get("python_executable") != sys.executable:
            continue

        job_name, job_id = path.stem.rsplit("_", 1)
        if job_id and result.get("slurm_job_id") == job_id and "best_seconds" in result:
            completed.add(job_name)

    return completed

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()

    config = load_run_config(args.config)
    for job_name in sorted(completed_jobs(config)):
        print(job_name)