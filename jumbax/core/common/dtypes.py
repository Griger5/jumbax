from __future__ import annotations
from enum import StrEnum
from typing import Any

class Dtype(StrEnum):
    boolean = "bool"

    int8 = "int8"
    int16 = "int16"
    int32 = "int32"
    int64 = "int64"

    uint8 = "uint8"
    uint16 = "uint16"
    uint32 = "uint32"
    uint64 = "uint64"

    float32 = "float32"
    float64 = "float64"

    complex64 = "complex64"
    complex128 = "complex128"

    # not included in Array API (https://data-apis.org/array-api/2025.12/API_specification/data_types.html)
    float16 = "float16"
    bfloat16 = "bfloat16"

    def resolve(self, xp: Any):
        try:
            return getattr(xp, self.value)
        except AttributeError as e:
            xp_name = getattr(xp, "__name__", repr(xp))
            raise TypeError(f"Array namespace {xp_name} does not provide dtype {self.value!r}. \nEnsure `xp` is an Array API-compatible namespace.") from e

    @classmethod
    def coerce(cls, dtype: Dtype | str | Any) -> Dtype:
        if isinstance(dtype, cls):
            return dtype

        if isinstance(dtype, str):
            name = dtype
        else:
            name = getattr(dtype, "name", None) or getattr(dtype, "__name__", None)
            if name is None:
                raise ValueError(f"Cannot interpret {dtype!r} as a dtype")

        aliases = {
            "bool_": "bool",
            "float": "float64",
            "float_": "float64",
            "int": "int64",
            "int_": "int64",
            "complex": "complex128",
            "complex_": "complex128",
            "half": "float16",
        }
        name = aliases.get(name, name)

        try:
            return cls(name)
        except ValueError:
            valid = ", ".join(sorted(member.value for member in cls))
            raise ValueError(f"Unknown dtype {dtype!r}. Expected one of: {valid}") from None

    @classmethod
    def resolve_dtype(cls, dtype: "Dtype | str", xp: Any):
        return cls.coerce(dtype).resolve(xp)

INTS = (Dtype.int8, Dtype.int16, Dtype.int32, Dtype.int64)
UINTS = (Dtype.uint8, Dtype.uint16, Dtype.uint32, Dtype.uint64)
INTEGERS = (*INTS, *UINTS)

FLOATS = (Dtype.float32, Dtype.float64)
HALF_FLOATS = (Dtype.float16, Dtype.bfloat16)
ALL_FLOATS = (*FLOATS, *HALF_FLOATS)

COMPLEX = (Dtype.complex64, Dtype.complex128)

REALS = (*INTEGERS, *ALL_FLOATS)
NUMERIC = (*REALS, *COMPLEX)
ALL_DTYPES = tuple(Dtype)