from collections.abc import Sequence

import jax
import numpy as np
from array_api.latest import Array
from jax._src.typing import DLDeviceType

from jumbax.core.common import array_api_cast, Dtype
from jumbax.core.common.dtypes import ALL_FLOATS
from jumbax.core.mpdata import MPDATABackend, MPDATAConfig, BatchedFields
from jumbax.core.mpdata.available_backends import add_mpdata_backend

from .implementation import solve, solve_batch

@add_mpdata_backend("jax")
class JaxMPDATABackend(MPDATABackend):
    name = "jax_mpdata"
    supported_dtypes = ALL_FLOATS
    supports_mpi = True
    supports_n_threads = False
    supports_batched = True

    def __init__(self):
        super().__init__()
        self._comm = None
        self._solver = solve

    def setup(self, options: MPDATAConfig):
        super().setup(options)

        if Dtype.coerce(options.dtype) == Dtype.float64 and not jax.config.x64_enabled:
            raise ValueError("Enable jax_enable_x64 before requesting float64")

        if options.mpi:
            try:
                from .implementation_mpi import make_mpi_solver
            except ModuleNotFoundError as exc:
                if exc.name not in {"mpi4py", "mpi4jax"}:
                    raise

                raise ImportError("MPI mode requires mpi4py and mpi4jax. Install the JAX backend with its [mpi] extra.") from exc

            self._comm, self._solver = make_mpi_solver(options.n_dims)

    def solve(self, scalar_field: Array | Sequence[Array], vector_field: Sequence[Array], steps: int) -> Array:
        target = jax.numpy
        transfer_device = None
        if not isinstance(scalar_field, jax.Array) and scalar_field.__dlpack_device__()[0] == DLDeviceType.kDLCPU:
            device = jax.config.jax_default_device
            if device is None or isinstance(device, str):
                device = jax.local_devices(backend=device)[0]
            if device.platform != "cpu" or device.local_hardware_id != 0:
                transfer_device = device
                platforms = jax.config.jax_platforms
                if platforms and "cpu" not in platforms.split(","):
                    target = np

        import_device = transfer_device if target is jax.numpy else None
        with array_api_cast((scalar_field, vector_field), target, device=import_device) as ((scalar_field, vector_field), restore):
            if target is np:
                scalar_field, vector_field = jax.device_put((scalar_field, vector_field), transfer_device, may_alias=False)
            halo, n_iters = self.options.halo, self.options.n_iters
            if self.options.batched != BatchedFields.NONE:
                batched_C = self.options.batched == BatchedFields.ALL

                result = solve_batch(scalar_field, vector_field, steps, halo, n_iters, batched_C)
            else:
                result = self._solver(scalar_field, vector_field, steps, halo, n_iters)

            if target is np:
                result = jax.device_get(result)
            elif import_device is not None:
                result = jax.device_put(result, jax.local_devices(backend="cpu")[0])
            
            return restore(result)

    def teardown(self):
        if self._comm is not None:
            jax.effects_barrier()
            self._comm.Free()
            self._comm = None

        self._solver = solve