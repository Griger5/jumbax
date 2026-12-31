from abc import abstractmethod
from typing import ClassVar

from array_api.latest import Array

from jumbax.core.common import Backend
from jumbax.core.common.dtypes import Dtype
from jumbax.core.cosine.config import CosineConfig

class CosineBackend(Backend):
    supports_n_threads: ClassVar[bool]

    def require_n_threads(self):
        if not self.supports_n_threads:
            raise ValueError(f"Backend {self.name!r} does not support setting the thread number")

    def validate(self, config: CosineConfig):
        super().validate(config)
        if config.n_threads is not None:
            self.require_n_threads()

    @abstractmethod
    def solve(self, x: Array) -> Array:
        ...

    def teardown(self):
        pass