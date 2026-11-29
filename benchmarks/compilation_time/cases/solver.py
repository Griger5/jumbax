import time

import jax
import numpy as np
import xarray as xr

from jumbax.api.mpdata import setup_mpdata, solve_mpdata
from jumbax.core.common import Dtype
from jumbax.core.mpdata import BoundaryCondition

from benchmarks.compilation_time import measure

def solver_first_step(spec):
    ds = xr.open_dataset(spec["data_path"])
    psi = ds["psi"].to_numpy()
    Cx = ds["Cx"].to_numpy()
    Cy = ds["Cy"].to_numpy()

    n_iters = int(ds.attrs["n_iters"])
    halo = int(ds.attrs["halo"])
    steps = int(spec.get("steps", 1))
    backend = spec["backend"]
    threads = spec.get("threads")
    dtype = getattr(Dtype, spec.get("dtype", "float32"))

    if backend == "numba":
        measure.set_numba_threads(threads or 1)
    if backend == "jax":
        measure.configure_jax(spec)

    setup_threads = None
    if backend != "jax" and threads not in (None, "max"):
        setup_threads = threads

    def call():
        with setup_mpdata(backend, n_dims=2, n_iters=n_iters, epsilon=1e-12, dtype=dtype, halo=halo, boundary_conditions=[BoundaryCondition.PERIODIC, BoundaryCondition.PERIODIC], mpi=False, n_threads=setup_threads):
            start = time.perf_counter()
            result = solve_mpdata(np.copy(psi), (Cx, Cy), steps)
            if backend == "jax":
                jax.block_until_ready(result)
            return time.perf_counter() - start

    return measure.estimate_compile_time(call, spec.get("warm", 3))