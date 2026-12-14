from contextlib import contextmanager

from jumbax.core.mpdata.available_backends import MPDATA_BACKENDS, _MPDATA_CURRENT_BACKEND
from jumbax.core.mpdata import MPDATAConfig, BatchedFields

@contextmanager
def MPDATAContext(backend: str, *, config: MPDATAConfig):
    available = MPDATA_BACKENDS.available()

    if backend not in available:
        raise ValueError(f"Unknown backend {backend!r}; choose from {list(available)}")

    instance = available[backend]()
    token = _MPDATA_CURRENT_BACKEND.set(instance)
    
    try:
        if config.mpi:
            instance.require_mpi()
        if config.n_threads is not None:
            instance.require_n_threads()
        if config.batched != BatchedFields.NONE:
            instance.require_batched()

        instance.check_dtype(config.dtype)

        instance.setup(config)
        yield instance
    finally:
        try:
            instance.teardown()
        finally:
            _MPDATA_CURRENT_BACKEND.reset(token)