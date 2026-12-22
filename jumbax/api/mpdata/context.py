from contextlib import contextmanager

from jumbax.core.common import backend_context
from jumbax.core.mpdata.available_backends import MPDATA_BACKENDS, _MPDATA_CURRENT_BACKEND
from jumbax.core.mpdata import MPDATAConfig

@contextmanager
def MPDATAContext(backend: str, *, config: MPDATAConfig):
    with backend_context(backend, config, MPDATA_BACKENDS, _MPDATA_CURRENT_BACKEND) as instance:
        yield instance