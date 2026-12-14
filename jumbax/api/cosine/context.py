from contextlib import contextmanager

from jumbax.core.cosine.available_backends import COSINE_BACKENDS, _COSINE_CURRENT_BACKEND
from jumbax.core.cosine import CosineConfig

@contextmanager
def CosineContext(backend: str, *, config: CosineConfig):
    available = COSINE_BACKENDS.available()

    if backend not in available:
        raise ValueError(f"Unknown backend {backend!r}; choose from {list(available)}")

    instance = available[backend]()
    token = _COSINE_CURRENT_BACKEND.set(instance)
    
    try:
        if config.n_threads is not None:
            instance.require_n_threads()

        instance.check_dtype(config.dtype)

        instance.setup(config)
        yield instance
    finally:
        try:
            instance.teardown()
        finally:
            _COSINE_CURRENT_BACKEND.reset(token)