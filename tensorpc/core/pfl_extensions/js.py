"""TensorPC's extended JS namespace for use with pflang."""

# Preserve the names previously importable from tensorpc.core.pfl.backends.js.
import math as math
import random as random
import struct as struct
from typing import (Callable as Callable, Optional as Optional, TypeVar as TypeVar,
                    Union as Union)
from typing_extensions import Self as Self

from pflang import (PFLCompileFuncMeta as PFLCompileFuncMeta, PFLExprInfo as PFLExprInfo,
                    PFLExprType as PFLExprType, PFLParseConfig as PFLParseConfig,
                    configure_std_func as configure_std_func, mark_meta_infer as mark_meta_infer,
                    mark_pfl_compilable as mark_pfl_compilable, register_backend as register_backend)
from pflang.backends.js import T as T
from tensorpc.utils import perfetto_colors as perfetto_colors

import dataclasses
import time
from typing import Any, overload

import numpy as np

from pflang import register_pfl_std
from pflang.backends.js import (
    Math as Math, bool_func as bool_func, float_func as float_func,
    int_func as int_func, len_func as len_func,
    mark_js_compilable as mark_js_compilable, next_func as next_func,
    print_func as print_func, range_func as range_func, str_func as str_func,
)

from .numpy import NdArray as NdArray, Numpy as Numpy
from .perfetto import (
    ColorUtil as ColorUtil, PerfettoColor as PerfettoColor,
    PerfettoColorScheme as PerfettoColorScheme,
)


@register_pfl_std(mapped_name="TypedArray", backend="js", disable_dcls_ctor=True)
@dataclasses.dataclass
class TypedArray:
    def __getitem__(self, key: int) -> float: ...
    def __setitem__(self, key: int, val: float) -> None: ...

    @property
    def length(self) -> int: ...

@register_pfl_std(mapped_name="BinpackResult", backend="js", disable_dcls_ctor=True)
@dataclasses.dataclass
class BinpackResult:
    result: list[tuple[float, float]]
    width: float
    height: float
    fill: float

@register_pfl_std(mapped_name="PerfUtil", backend="js", mapped=time, disable_dcls_ctor=True)
@dataclasses.dataclass
class PerfUtil:
    @staticmethod
    def time() -> float: ...

@register_pfl_std(mapped_name="MathUtil", backend="js", disable_dcls_ctor=True)
@dataclasses.dataclass
class MathUtil:
    @staticmethod
    def clamp(x: float, min_val: float, max_val: float) -> float:
        return max(min(x, max_val), min_val)

    @staticmethod
    def getTypedArray(x: np.ndarray) -> TypedArray: ...

    @staticmethod
    @overload
    def binpack(boxes: list[tuple[float, float]]) -> BinpackResult: ...

    @staticmethod
    @overload
    def binpack(boxes: list[tuple[float, float]], containerWidth: float) -> BinpackResult: ...

    @staticmethod
    def binpack(boxes: list[tuple[float, float]], containerWidth: float | None = None) -> BinpackResult:
        raise NotImplementedError


@register_pfl_std(mapped_name="Common", backend="js", disable_dcls_ctor=True)
@dataclasses.dataclass
class Common:
    @staticmethod
    def getItemPath(obj: Any, attrs: list[Any] | None) -> Any:
        if attrs is None:
            return None
        for attr in attrs:
            obj = obj[attr]
        return obj
