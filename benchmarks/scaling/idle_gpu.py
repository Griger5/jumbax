import argparse
import os
import socket
import time
from pathlib import Path
from statistics import fmean

from benchmarks.scaling.gpu_telemetry import sample_gpu
from benchmarks.scaling.main import BASE_DIR, load_run_config, save_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=60)
    args = parser.parse_args()

    job_id = os.environ.get("SLURM_JOB_ID")
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not job_id or not visible_devices or "," in visible_devices:
        parser.error("run this in a Slurm job with one visible GPU")

    config = load_run_config(BASE_DIR / "config.ares.json", "gpu")
    interval_ms = config["gpu_sample_interval_ms"]
    if args.seconds <= 0 or interval_ms <= 0:
        parser.error("sampling duration and interval must be positive")

    with sample_gpu(0, interval_ms) as telemetry:
        if "error" not in telemetry:
            telemetry["timed_start_unix_s"] = time.time()
            time.sleep(args.seconds)
            telemetry["timed_end_unix_s"] = time.time()

    power_w = [sample["power_w"] for sample in telemetry["samples"] if sample["power_w"] is not None]
    telemetry.update(slurm_job_id=job_id, host=socket.gethostname(), requested_seconds=args.seconds)
    telemetry["mean_power_w"] = fmean(power_w) if power_w else None

    output = Path(config["results_dir"]) / f"scaling/idle_gpu_{job_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_results(telemetry, output)
    print(f"Saved {output}", flush=True)

    if "error" in telemetry or not power_w:
        raise RuntimeError(telemetry.get("error", "nvidia-smi returned no power readings"))
    print(f"Mean idle power {telemetry['mean_power_w']:.2f} W from {len(power_w)} readings")
