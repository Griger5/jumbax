from __future__ import annotations

from abc import abstractmethod
from typing import ClassVar, Any

from array_api.latest import Array

from jumbax.core.common.dtypes import Dtype

class Backend:
    name: ClassVar[str]
    supported_dtypes: ClassVar[tuple[Dtype, ...]]

    def __init__(self):
        self.options = None

    def check_dtype(self, dtype):
        dtype = Dtype.coerce(dtype)
        if not self.supported_dtypes:
            raise ValueError(f"Backend {self.name!r} declares no supported_dtypes. Declare them explicitly.")
        if dtype not in self.supported_dtypes:
            supported = ", ".join(d.value for d in self.supported_dtypes)
            raise ValueError(f"Backend {self.name!r} does not support dtype {dtype.value!r}; supported: {supported}")
        return dtype

    def require_array_dtype(self, *arrays):
        expected = Dtype.coerce(self.options.dtype)
        for array in arrays:
            actual = Dtype.coerce(array.dtype)
            if actual != expected:
                raise ValueError(f"Backend {self.name!r} is configured for dtype {expected.value!r} but received an array of dtype {actual.value!r}")

    def validate(self, config):
        self.check_dtype(config.dtype)

    def setup(self, config):
        self.options = config
        self.validate(config)

    @abstractmethod
    def solve(self, *args: Any, **kwargs: Any) -> Array:
        ...

    def teardown(self):
        pass