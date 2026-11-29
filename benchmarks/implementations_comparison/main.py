import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from tqdm import tqdm

BASE_DIR = Path(__file__).parent
COMMON_DATA_DIR = BASE_DIR.parent / "common" / "data"

def build_test_cases(backends):
    test_cases = []
    for backend_cfg in backends:
        name = backend_cfg["name"]
        backend = backend_cfg["backend"]
        threads_list = backend_cfg.get("threads", [1])
        device = backend_cfg.get("device", "cpu")
        
        for threads in threads_list:
            if backend == "arabas_et_al" or device == "gpu" or threads == "max":
                case_name = name
            else:
                suffix = "serial" if threads == 1 else f"{threads}threads"
                case_name = f"{name}_{suffix}"
                
            test_cases.append({
                "name": case_name,
                "backend": backend,
                "threads": threads,
                "device": device
            })
    return test_cases

def benchmark_subprocess(test_case, data_path, iters, dtype_str):
    cmd = [sys.executable, str(BASE_DIR / "worker.py"), str(data_path), test_case["backend"], str(test_case["threads"]), str(iters), dtype_str, test_case["device"]]

    if test_case["backend"] == "jax" and test_case["device"] == "cpu":
        threads = test_case["threads"]
        if threads != "max":
            core_list = "0" if threads == 1 else f"0-{threads-1}"
            if shutil.which("taskset"):
                cmd = ["taskset", "-c", core_list] + cmd
            else:
                return None, None
            
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{test_case['name']} failed:\n{result.stderr}")

    parsed = json.loads(result.stdout)
    return np.array(parsed["result"]), parsed["times"]

def run_benchmark(config_path: Path):
    with open(config_path) as f:
        config = json.load(f)
        
    iters = int(config.get("iters", 10))
    data_glob = config.get("data", "*.nc")
    dtype_str = config.get("dtype", "float32")
    backends = config.get("backends", [])
    reference_name = config.get("reference_backend", "Arabas_et_al_2014")
    
    results_dir = Path(config.get("results_dir", BASE_DIR.parent / "results"))
    if not results_dir.is_absolute():
        results_dir = BASE_DIR / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    
    data_files = list(COMMON_DATA_DIR.glob(data_glob))
    data_files.sort(key=lambda path: int(path.stem.split("_")[1]))
    if not data_files:
        print(f"No data files found in {COMMON_DATA_DIR} matching {data_glob}")
        return

    test_cases = build_test_cases(backends)
    timing_data = {}
    
    for data_path in tqdm(data_files, position=0):
        ds = xr.open_dataset(data_path)
        metadata = {k: int(ds.attrs[k]) for k in ("size_x", "size_y", "halo", "steps", "n_iters")}
        
        tqdm.write("####################")
        tqdm.write(f"##### {data_path.stem} #####")
        for k, v in metadata.items():
            tqdm.write(f"{k} = {v}")
        tqdm.write("####################")
        
        timing_data[data_path.name] = {"metadata": metadata, "data": {}}
        results = {}
        
        for test_case in tqdm(test_cases, position=1, leave=False):
            if os.environ.get("CI", "false").lower() == "true" and test_case["device"] == "gpu":
                continue
                
            result, time_results = benchmark_subprocess(test_case, data_path, iters, dtype_str)
            
            if result is None:
                continue
                
            name = test_case["name"]
            results[name] = result
            timing_data[data_path.name]["data"][name] = tuple(float(f"{time:.3g}") for time in time_results)
            
            tqdm.write(f"########## {name} ##########")
            tqdm.write(f"Min = {min(time_results):.6f}s")
            tqdm.write(f"Max = {max(time_results):.6f}s")
            tqdm.write(f"Average = {sum(time_results)/len(time_results):.6f}s")
            
        if reference_name in results:
            reference = results[reference_name]
            failures = 0
            for name, res in results.items():
                if not np.allclose(res, reference, atol=5e-2, rtol=1e-5):
                    tqdm.write(f"Result mismatch in \"{name}\".")
                    failures += 1
            if failures:
                raise AssertionError(f"{failures} algorithm{'' if failures == 1 else 's'} did not match the reference result ({reference_name})")

        with open(results_dir / "implementations_comparison.json", "w", encoding="UTF-8") as f:
            json.dump(timing_data, f, sort_keys=True, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE_DIR / "config.json"))
    args = parser.parse_args()
    run_benchmark(Path(args.config))