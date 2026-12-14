from collections.abc import Sequence

from array_api.latest import Array
import numpy as np

from jumbax.core.common import EnvContextManager, array_api_cast, Dtype
from jumbax.core.mpdata import MPDATABackend, MPDATAConfig
from jumbax.core.mpdata.available_backends import add_mpdata_backend

from libmpdataxx import mpdata_2d

@add_mpdata_backend("cpp")
class CppMPDATABackend(MPDATABackend):
    name = "cpp_mpdata"
    supported_dtypes = (Dtype.float32,)
    supports_mpi = False
    supports_n_threads = True
    supports_batched = False

    def setup(self, options: MPDATAConfig):
        super().setup(options)

        if self.options.n_dims != 2:
            raise NotImplementedError("C++ backend currently supports only a 2D MPDATA scheme")

    def solve(self, scalar_field: Array, vector_field: Sequence[Array], steps: int) -> Array:
        with array_api_cast((scalar_field, vector_field), np) as ((scalar_field, vector_field), restore):
            psi_np = np.array(scalar_field, dtype=np.float32, copy=True, order='C')
            u1_np = np.array(vector_field[0], dtype=np.float32, copy=True, order='C')
            u2_np = np.array(vector_field[1], dtype=np.float32, copy=True, order='C')

            if self.options.n_threads:
                with EnvContextManager("OMP_NUM_THREADS", str(self.options.n_threads)):
                    result_np = mpdata_2d(psi_np, u1_np, u2_np, 1.0, steps, self.options.n_iters)
            else:
                result_np = mpdata_2d(psi_np, u1_np, u2_np, 1.0, steps, self.options.n_iters)

            return restore(result_np)