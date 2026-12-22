from abc import abstractmethod
from typing import ClassVar

from array_api.latest import Array

from jumbax.core.common import Backend
from jumbax.core.common.dtypes import Dtype
from jumbax.core.cosine.config import CosineConfig

class CosineBackend(Backend):
    name: ClassVar[str]
    supported_dtypes: ClassVar[tuple[Dtype, ...]]
    supports_n_threads: ClassVar[bool]

    def __init__(self):
        self.config = None

    def require_n_threads(self):
        if not self.supports_n_threads:
            raise ValueError(f"Backend {self.name!r} does not support setting the thread number")

    def setup(self, options: CosineConfig):
        self.options = options

    @abstractmethod
    def cosine(self, x: Array) -> Array:
        ...

    def teardown(self):
        pass