import argparse
import json
import time
from pathlib import Path

import numpy as np
import xarray as xr
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from jumbax.api.mpdata import setup_mpdata, solve_mpdata
from jumbax.api.cosine import setup_cosine, calculate_cosine
from jumbax.core.common.dtypes import Dtype
from jumbax.core.mpdata.config import BoundaryCondition

BASE_DIR = Path(__file__).resolve().parent

def resolve_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    return BASE_DIR / path

def load_case(config: dict, field_size: int, case_id: int) -> dict:
    data_dir = resolve_path(config["data_dir"])
    data_path = data_dir / f"gaussian2d_{field_size}_{case_id}.nc"

    ds = xr.open_dataset(data_path)

    psi = ds["psi"].to_numpy()
    Cx = ds["Cx"].to_numpy()
    Cy = ds["Cy"].to_numpy()

    halo = int(ds.attrs["halo"])

    metadata = {
        "size_x": int(ds.attrs["size_x"]),
        "size_y": int(ds.attrs["size_y"]),
        "halo": halo,
        "steps": int(config["nt"]),
        "n_iters": int(config["n_iters"]),
    }

    return {
        "data_path": str(data_path),
        "psi": psi,
        "C": (Cx, Cy),
        "metadata": metadata,
    }

def time_calls(run, warmup: int, repeats: int) -> list:
    for _ in range(warmup):
        out = run()
        out.block_until_ready()

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        out = run()
        out.block_until_ready()
        times.append(time.perf_counter() - start)

    return times

def make_mpdata_metrics(times: list, case: dict) -> dict:
    times = np.asarray(times, dtype=np.float64)

    nx = case["metadata"]["size_x"]
    ny = case["metadata"]["size_y"]
    nt = case["metadata"]["steps"]

    t_min = float(np.min(times))
    t_max = float(np.max(times))
    t_mean = float(np.mean(times))
    t_median = float(np.median(times))

    cells = float(nx * ny)
    element_passes = cells * float(nt)

    return {
        "times": [float(t) for t in times],
        "min": t_min,
        "max": t_max,
        "mean": t_mean,
        "median": t_median,
        "cells_per_sec": cells / t_median,
        "cells_per_sec_best": cells / t_min,
        "element_passes_per_sec": element_passes / t_median,
        "element_passes_per_sec_best": element_passes / t_min,
    }

def make_cosine_metrics(times: list, n_elements: int, nt: int, bytes_per_element: int) -> dict:
    times = np.asarray(times, dtype=np.float64)

    t_min = float(np.min(times))
    t_max = float(np.max(times))
    t_mean = float(np.mean(times))
    t_median = float(np.median(times))

    element_passes = float(n_elements) * float(nt)
    bytes_moved = element_passes * 2.0 * bytes_per_element

    return {
        "times": [float(t) for t in times],
        "min": t_min,
        "max": t_max,
        "mean": t_mean,
        "median": t_median,
        "element_passes_per_sec": element_passes / t_median,
        "element_passes_per_sec_best": element_passes / t_min,
        "gb_per_sec": bytes_moved / t_median / 1e9,
        "gb_per_sec_best": bytes_moved / t_min / 1e9,
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run floating point precision benchmark")
    parser.add_argument("--config", type=str, default=None, help="Path to config JSON file")
    args = parser.parse_args()

    config_path = Path(args.config) if args.config else BASE_DIR / "config.json"

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    field_size = config["field_size"]
    case_id = config["case_id"]
    kernels = config["kernels"]
    precisions = config["precisions"]
    platforms = config["platforms"]
    warmup = int(config["warmup"])
    repeats = int(config["repeats"])

    case = load_case(config, field_size, case_id)
    metadata = case["metadata"]
    halo = metadata["halo"]
    nt = metadata["steps"]
    n_iters = metadata["n_iters"]

    psi = case["psi"]
    Cx, Cy = case["C"]

    # Runtime array (not a traced constant), so XLA cannot constant-fold the cosine kernel
    x_np = np.random.default_rng(0).standard_normal(metadata["size_x"] * metadata["size_y"]).astype(np.float32)

    results = {
        "config": config,
        "field_size": field_size,
        "case_id": case_id,
        "results": {},
    }

    for platform in platforms:
        print(f"##### {platform} #####")

        try:
            device = jax.devices(platform)[0]
        except RuntimeError:
            print(f"ERROR: no {platform} device, skipping")
            continue

        results["results"][platform] = {
            "device": str(device),
            "device_kind": device.device_kind,
            "kernels": {},
        }

        with jax.default_device(device):
            for kernel_name in kernels:
                results["results"][platform]["kernels"][kernel_name] = {}

                for precision in precisions:
                    print(f"Benchmarking {kernel_name}/{precision}...")

                    try:
                        jnp_dtype = getattr(jnp, precision)
                        dtype = Dtype.coerce(precision)

                        if kernel_name == "mpdata":
                            psi_jax = jax.device_put(jnp.asarray(psi, dtype=jnp_dtype), device)
                            Cx_jax = jax.device_put(jnp.asarray(Cx, dtype=jnp_dtype), device)
                            Cy_jax = jax.device_put(jnp.asarray(Cy, dtype=jnp_dtype), device)

                            with setup_mpdata(backend="jax", dtype=dtype, n_dims=2, n_iters=n_iters, epsilon=1e-12, halo=halo, boundary_conditions=[BoundaryCondition.PERIODIC, BoundaryCondition.PERIODIC]):
                                times = time_calls(lambda: solve_mpdata(psi_jax, (Cx_jax, Cy_jax), nt), warmup, repeats)
                            metrics = make_mpdata_metrics(times, case)
                        elif kernel_name == "cosine":
                            x = jax.device_put(jnp.asarray(x_np, dtype=jnp_dtype), device)

                            with setup_cosine("jax", dtype=dtype, n_iters=nt):
                                times = time_calls(lambda: calculate_cosine(x), warmup, repeats)
                            metrics = make_cosine_metrics(times, x_np.size, nt, jnp.dtype(jnp_dtype).itemsize)
                        else:
                            print(f"Unknown kernel name: {kernel_name}")
                            continue

                        results["results"][platform]["kernels"][kernel_name][precision] = metrics

                        print(f"  -> median {metrics['median']:.6f}s, passes/s {metrics['element_passes_per_sec']:.2e}")

                    except Exception as e:
                        print(f"  -> failed for {precision}: {e}")
                        results["results"][platform]["kernels"][kernel_name][precision] = {"error": str(e)}

    output_path = resolve_path(config["output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, sort_keys=True)

    print(f"Saved results to: {output_path}")