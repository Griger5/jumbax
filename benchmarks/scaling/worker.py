import argparse
import importlib.metadata
import json
import os
import socket
import time
from contextlib import nullcontext
from pathlib import Path

import jax
import numpy as np
from netCDF4 import Dataset

from benchmarks.scaling.gpu_telemetry import sample_gpu
from jumbax.api.mpdata import setup_mpdata, solve_mpdata
from jumbax.core.common import Dtype
from jumbax.core.mpdata import BoundaryCondition

def get_launcher_rank(names: tuple):
    for name in names:
        if name in os.environ:
            return int(os.environ[name])
    return None

def load_case(case: dict):
    nx, ny = case["global_shape"]

    with Dataset(case["data_path"]) as ds:
        ds.set_auto_mask(False)

        shapes = {
            "psi": (nx, ny),
            "Cx": (nx + 1, ny),
            "Cy": (nx, ny + 1),
        }

        for name, shape in shapes.items():
            if ds[name].shape != shape:
                raise ValueError(f"{name}: expected {shape}, got {ds[name].shape}")

        psi = np.asarray(ds["psi"][:], dtype=case["dtype"])
        C = tuple(
            np.asarray(ds[name][:], dtype=case["dtype"])
            for name in ("Cx", "Cy")
        )

    return psi, C

def run(case: dict) -> dict:
    rank = get_launcher_rank(("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "SLURM_PROCID"))
    local_rank = get_launcher_rank(("OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID", "PMI_LOCAL_RANK", "SLURM_LOCALID"))

    if rank is None:
        if case["ranks"] != 1:
            raise RuntimeError("the MPI launcher did not provide a process rank")
        rank = 0

    backend = case["device"]
    jax.config.update("jax_enable_x64", case["dtype"] == "float64")
    devices = jax.devices(backend)
    index = 0

    if backend == "gpu" and len(devices) > 1:
        if local_rank is None:
            raise RuntimeError("the MPI launcher did not provide a local rank for GPU selection")
        index = local_rank

    if index >= len(devices):
        raise RuntimeError("more local MPI ranks than visible GPUs")

    device = devices[index]
    psi_np, C_np = load_case(case)
    interval_ms = case.get("gpu_sample_interval_ms", 0)
    monitor = sample_gpu(device.local_hardware_id, interval_ms) if backend == "gpu" and interval_ms else nullcontext()

    with monitor as telemetry, jax.default_device(device):
        psi = jax.device_put(psi_np, device)
        C = jax.device_put(C_np, device)
        jax.block_until_ready((psi, C))

        with setup_mpdata("jax", n_dims=2, n_iters=case["n_iters"], epsilon=1e-12, dtype=Dtype.coerce(case["dtype"]), halo=case["halo"], boundary_conditions=[BoundaryCondition.PERIODIC] * 2, mpi=True):
            for _ in range(case["warmup"]):
                out = solve_mpdata(psi, C, case["steps"])
                out.block_until_ready()

            times = []
            if telemetry is not None:
                telemetry["timed_start_unix_s"] = time.time()

            for _ in range(case["repeats"]):
                start = time.perf_counter()
                out = solve_mpdata(psi, C, case["steps"])
                out.block_until_ready()
                times.append(time.perf_counter() - start)

            if telemetry is not None:
                telemetry["timed_end_unix_s"] = time.time()

    result = {
        "rank": rank,
        "host": socket.gethostname(),
        "device": str(device),
        "device_kind": device.device_kind,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_aware_mpi": os.environ.get("MPI4JAX_USE_CUDA_MPI", "0"),
        "times": times,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("jax", "jaxlib", "jumbax-api", "jumbax-mpdata-jax", "mpi4jax", "mpi4py")
        },
    }
    if telemetry is not None:
        result["gpu_telemetry"] = telemetry
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with open(args.spec, encoding="utf-8") as f:
        case = json.load(f)

    result = run(case)
    output_path = args.output.with_name(f"{args.output.stem}_rank{result['rank']}.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4, sort_keys=True)
