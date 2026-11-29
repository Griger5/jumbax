import time

import jax
import numpy as np

from jumbax.api.mpdata import setup_mpdata, solve_mpdata
from jumbax.core.common import Dtype
from jumbax.core.mpdata import BoundaryCondition, BatchedFields


def _run_jax(device_name, batched, case, config):
    metadata = case["metadata"]
    
    nt = metadata["steps"]
    halo = metadata["halo"]
    n_iters = metadata["n_iters"]
    
    psi_batch = case["psi_batch"]
    C = case["C"]
    
    repeats = int(config["repeats"])
    warmup = max(1, int(config["warmup"]))
    
    device = jax.devices(device_name)[0]
    
    with jax.default_device(device):
        if batched:
            batched_mode = BatchedFields.SCALAR_ONLY
            
            with setup_mpdata(backend="jax", n_dims=2, n_iters=n_iters, epsilon=1e-12, dtype=Dtype.float32, halo=halo, boundary_conditions=[BoundaryCondition.PERIODIC, BoundaryCondition.PERIODIC], mpi=False, n_threads=None, batched=batched_mode):
                for _ in range(warmup):
                    result = solve_mpdata(psi_batch, C, nt)
                    jax.block_until_ready(result)
                
                times = []
                for _ in range(repeats):
                    start = time.perf_counter()
                    result = solve_mpdata(psi_batch, C, nt)
                    jax.block_until_ready(result)
                    end = time.perf_counter()
                    times.append(end - start)
        else:
            batched_mode = BatchedFields.NONE
            
            with setup_mpdata(backend="jax", n_dims=2, n_iters=n_iters, epsilon=1e-12, dtype=Dtype.float32, halo=halo, boundary_conditions=[BoundaryCondition.PERIODIC, BoundaryCondition.PERIODIC], mpi=False, n_threads=None, batched=batched_mode):
                for _ in range(warmup):
                    for i in range(psi_batch.shape[0]):
                        result = solve_mpdata(psi_batch[i], C, nt)
                        jax.block_until_ready(result)
                
                times = []
                for _ in range(repeats):
                    start = time.perf_counter()
                    for i in range(psi_batch.shape[0]):
                        result = solve_mpdata(psi_batch[i], C, nt)
                        jax.block_until_ready(result)
                    end = time.perf_counter()
                    times.append(end - start)
    
    return times

def get_benchmarks(config):
    benchmarks = []
    
    for device_name in config["jax_devices"]:
        for mode in config["jax_modes"]:
            batched = (mode == "batched")
            name = f"jax_{device_name}_{mode}"
            
            benchmarks.append({
                "name": name,
                "run": lambda case, config, dev=device_name, bat=batched: _run_jax(dev, bat, case, config)
            })
    
    return benchmarks