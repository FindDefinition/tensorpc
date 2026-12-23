"""NumPy types and constructors for the JS backend."""

import dataclasses
from typing import Any

import numpy as np
from typing_extensions import Self

from pflang import register_pfl_std


@register_pfl_std(mapped_name="NdArray", mapped=np.ndarray, backend="js", disable_dcls_ctor=True)
@dataclasses.dataclass
class NdArray:
    shape: list[int]
    dtype: int
    ndim: int
    def __getitem__(self, key: int) -> Self: ...
    def tolist(self) -> list[Any]: ...
    def size(self) -> int: ...
    def reshape(self, new_shape: list[int]) -> Self: ...

@register_pfl_std(mapped_name="Numpy", mapped=np, backend="js", disable_dcls_ctor=True)
@dataclasses.dataclass
class Numpy:
    float32: int = 0
    float64: int = 4
    int8: int = 3
    int16: int = 2
    int32: int = 1
    int64: int = 8
    uint8: int = 6
    uint16: int = 9
    uint32: int = 10
    uint64: int = 11
    bool_: int = 5

    @staticmethod
    def array(data: list[Any]) -> np.ndarray:
        return np.array(data)

    @staticmethod
    def zeros(shape: list[int], dtype: int) -> np.ndarray:
        return np.zeros(shape, dtype=_JS_DTYPE_TO_NP[dtype])

    @staticmethod
    def ones(shape: list[int], dtype: int) -> np.ndarray:
        return np.ones(shape, dtype=_JS_DTYPE_TO_NP[dtype])

    @staticmethod
    def empty(shape: list[int], dtype: int) -> np.ndarray:
        return np.zeros(shape, dtype=_JS_DTYPE_TO_NP[dtype])

    @staticmethod
    def full(shape: list[int], val: int | float, dtype: int) -> np.ndarray:
        return np.full(shape, val, dtype=_JS_DTYPE_TO_NP[dtype])

    @staticmethod
    def zeros_like(x: np.ndarray) -> np.ndarray:
        return np.zeros_like(x)

    @staticmethod
    def empty_like(x: np.ndarray) -> np.ndarray:
        return np.empty_like(x)

_JS_DTYPE_TO_NP = {
    0: np.float32,
    4: np.float64,
    3: np.int8,
    2: np.int16,
    1: np.int32,
    8: np.int64,
    6: np.uint8,
    9: np.uint16,
    10: np.uint32,
    11: np.uint64,
    5: np.bool_,
}
