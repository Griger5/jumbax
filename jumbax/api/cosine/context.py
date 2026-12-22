from contextlib import contextmanager

from jumbax.core.common import backend_context
from jumbax.core.cosine.available_backends import COSINE_BACKENDS, _COSINE_CURRENT_BACKEND
from jumbax.core.cosine import CosineConfig

@contextmanager
def CosineContext(backend: str, *, config: CosineConfig):
    with backend_context(backend, config, COSINE_BACKENDS, _COSINE_CURRENT_BACKEND) as instance:
        yield instance