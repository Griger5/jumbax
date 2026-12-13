from contextvars import ContextVar

from jumbax.core.common import BackendRegistry
from jumbax.core.cosine.backend import CosineBackend

COSINE_BACKENDS = BackendRegistry("cosine", CosineBackend)
add_cosine_backend = COSINE_BACKENDS.register

_COSINE_CURRENT_BACKEND: ContextVar[CosineBackend | None] = ContextVar("cosine_current_backend", default=None)