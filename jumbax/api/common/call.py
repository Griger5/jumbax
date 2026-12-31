from contextvars import ContextVar
from typing import TypeVar

from array_api.latest import Array

from jumbax.core.common import Backend

B = TypeVar("B", bound=Backend)

def _call(current: ContextVar[B | None], *fields: Array, **options) -> Array:
    backend = current.get()
    if backend is None:
        raise RuntimeError("No active backend. Call inside a setup context.")
    
    arrays = []
    for field in fields:
        if isinstance(field, (list, tuple)):
            arrays.extend(field)
        else:
            arrays.append(field)
    
    backend.require_array_dtype(*arrays)

    return backend.solve(*fields, **options)