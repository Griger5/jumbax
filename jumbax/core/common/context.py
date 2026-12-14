from contextlib import contextmanager

from jumbax.core.common import Config

@contextmanager
def backend_context(backend: str, config: Config, registry, current_var):
    available = registry.available()

    if backend not in available:
        raise ValueError(f"Unknown backend {backend!r}; choose from {list(available)}")

    instance = available[backend]()
    token = current_var.set(instance)

    try:
        instance.setup(config)
        yield instance
    finally:
        try:
            instance.teardown()
        finally:
            current_var.reset(token)