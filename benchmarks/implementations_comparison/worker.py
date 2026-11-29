import sys
import json
import time

import numpy as np
import xarray as xr
import jax
import numba

from jumbax.api.mpdata import setup_mpdata, solve_mpdata
from jumbax.core.common import Dtype
from jumbax.core.mpdata import BoundaryCondition
from reference.benchmark import run as run_arabas_et_al

def run_benchmark(data_path, backend, threads, iters, dtype_str, device):
    ds = xr.open_dataset(data_path)
    psi = ds["psi"].to_numpy()
    Cx = ds["Cx"].to_numpy()
    Cy = ds["Cy"].to_numpy()

    metadata = {
        "size_x": int(ds.attrs["size_x"]),
        "size_y": int(ds.attrs["size_y"]),
        "halo": int(ds.attrs["halo"]),
        "steps": int(ds.attrs["steps"]),
        "n_iters": int(ds.attrs["n_iters"])
    }

    dtype = getattr(Dtype, dtype_str, Dtype.float32)

    times = []
    result = None

    if backend == "arabas_et_al":
        result, times = run_arabas_et_al(np.copy(psi), Cx, Cy, metadata, iters)
    else:
        if backend == "numba":
            if threads == "max":
                numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
            else:
                numba.set_num_threads(threads)
                
        if backend == "jax":
            if device == "gpu":
                jax.config.update("jax_platform_name", "gpu")
            else:
                jax.config.update("jax_platform_name", "cpu")

        setup_threads = None
        if backend != "jax" and threads != "max":
            setup_threads = threads

        with setup_mpdata(backend, n_dims=2, n_iters=metadata["n_iters"], epsilon=1e-12, dtype=dtype, halo=metadata["halo"], boundary_conditions=[BoundaryCondition.PERIODIC, BoundaryCondition.PERIODIC], mpi=False, n_threads=setup_threads):
            # avoid a cold start for JIT compilation or setup
            warmup_result = solve_mpdata(np.copy(psi), (Cx, Cy), metadata["steps"])
            if backend == "jax" and jax is not None:
                # prevent JAX lazy evaluation
                jax.block_until_ready(warmup_result)
                
            for _ in range(iters):
                with setup_mpdata(backend, n_dims=2, n_iters=metadata["n_iters"], epsilon=1e-12, dtype=dtype, halo=metadata["halo"], boundary_conditions=[BoundaryCondition.PERIODIC, BoundaryCondition.PERIODIC], mpi=False, n_threads=setup_threads):
                    if backend == "mpdata":
                        solve_mpdata(np.copy(psi), (Cx, Cy), 0)
                    
                    start = time.perf_counter()
                    result = solve_mpdata(np.copy(psi), (Cx, Cy), metadata["steps"])
                    
                    if backend == "jax":
                        jax.block_until_ready(result)
                        
                    end = time.perf_counter()
                    times.append(end - start)

    result_np = np.asarray(result)
    return result_np.tolist(), times

if __name__ == "__main__":
    data_path = sys.argv[1]
    backend = sys.argv[2]
    threads_arg = sys.argv[3]
    threads = "max" if threads_arg == "max" else int(threads_arg)
    iters = int(sys.argv[4])
    dtype_str = sys.argv[5]
    device = sys.argv[6]

    result, times = run_benchmark(data_path, backend, threads, iters, dtype_str, device)
    print(json.dumps({"times": times, "result": result}))