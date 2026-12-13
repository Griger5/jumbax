from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from types import ModuleType
from typing import TypeAlias

from array_api.latest import Array
from array_api_compat import array_namespace, is_array_api_obj, is_numpy_namespace, device as array_device

_ArrayInput: TypeAlias = Array | Sequence["_ArrayInput"]
_DLPACK_CPU_DEVICE = (1, 0)

def _iter_arrays(inputs: Sequence[_ArrayInput]) -> Iterator[Array]:
    for item in inputs:
        if is_array_api_obj(item):
            yield item
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            yield from _iter_arrays(item)
        else:
            raise TypeError("Expected arrays or nested sequences of arrays.")

def _replace_arrays(inputs: Sequence[_ArrayInput], arrays: Iterator[Array]) -> Sequence[_ArrayInput]:
    replaced = tuple(next(arrays) if is_array_api_obj(item) else _replace_arrays(item, arrays) for item in inputs)

    return list(replaced) if isinstance(inputs, list) else replaced

def _make_cast(source: ModuleType, destination: ModuleType, expected_device: tuple[int, int] | None, *, device: object | None = None) -> Callable[[Array], Array]:
    place_on_import = expected_device is None and device is not None
    reuse_input = source is destination and not place_on_import
    if reuse_input and device is None:
        return lambda value: value

    from_dlpack = destination.from_dlpack
    if place_on_import:
        from_dlpack = partial(from_dlpack, device=device)

    def cast(value: Array) -> Array:
        if expected_device is not None and device is not None and value.__dlpack_device__() != expected_device:
            return destination.asarray(value, device=device)
        if reuse_input:
            return value

        try:
            converted = from_dlpack(value)
        except (BufferError, RuntimeError) as exc:
            message = str(exc).casefold()
            if not any(term in message for term in ("strid", "read-only", "readonly")):
                raise

            packed = source.astype(value, value.dtype, copy=True)
            converted = from_dlpack(packed)
        if expected_device is not None and converted.__dlpack_device__() != expected_device:
            raise RuntimeError("DLPack conversion changed the device.")
        return converted

    return cast

@contextmanager
def array_api_cast(inputs: Sequence[_ArrayInput], target: ModuleType, *, device: object | None = None) -> Generator[tuple[Sequence[_ArrayInput], Callable[[Array], Array]]]:
    arrays = tuple(_iter_arrays(inputs))
    namespaces = tuple(array_namespace(array, use_compat=False) for array in arrays)
    if not arrays or (device is None and all(namespace is target for namespace in namespaces)):
        yield inputs, lambda result: result
        return

    try:
        devices = tuple(array.__dlpack_device__() for array in arrays)
    except (AttributeError, BufferError, NotImplementedError) as exc:
        raise TypeError("Array conversion requires single-device DLPack arrays.") from exc
    source_device = devices[0]
    if any(array_device != source_device for array_device in devices[1:]):
        raise ValueError("Arrays must share a device when casting between namespaces.")
    if device is None and source_device != _DLPACK_CPU_DEVICE and is_numpy_namespace(target):
        device = "cpu"

    native = tuple(
        array if namespace is target and device is None else _make_cast(array_namespace(array), target, expected_device=source_device if device is None else None, device=device)(array)
        for array, namespace in zip(arrays, namespaces, strict=True)
    )

    restore = _make_cast(array_namespace(native[0]), array_namespace(arrays[0]), expected_device=source_device, device=array_device(arrays[0]) if device is not None else None,)
    yield _replace_arrays(inputs, iter(native)), restore