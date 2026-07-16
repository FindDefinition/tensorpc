import inspect
from typing import Callable, List, Optional, Tuple, Any, Union
from typing_extensions import Annotated
from tensorpc import compat
from tensorpc.core.dataclass_dispatch import dataclass
from typing_extensions import TypeAlias, get_type_hints
from dataclasses import Field, make_dataclass, field
import enum

ValueType: TypeAlias = int | float | str
NumberType: TypeAlias = int | float
Vector2Type: TypeAlias = tuple[float, float]
Vector3Type: TypeAlias = tuple[float, float, float]

@dataclass
class BaseObject:
    alias: str | None = None
    tooltip: str | None = None

@dataclass
class CommonObject(BaseObject):
    default: Any | None = None

@dataclass
class Enum(BaseObject):
    excludes: list[Any] | None = None

@dataclass
class DynamicEnum(BaseObject):
    pass

@dataclass(kw_only=True)
class RangedInt(BaseObject):
    lo: int
    hi: int
    step: int | None = None
    default: int | None = None


@dataclass(kw_only=True)
class RangedFloat(BaseObject):
    lo: float
    hi: float
    step: float | None = None
    default: float | None = None


@dataclass
class ColorRGB(BaseObject):
    value_is_string: bool = True
    default: int | str | None = None


@dataclass
class ColorRGBA(BaseObject):
    value_is_string: bool = True
    default: int | str | None = None


@dataclass(kw_only=True)
class RangedVector3(BaseObject):
    lo: float
    hi: float
    step: float | None = None
    default: tuple[float, float, float] | None = None

@dataclass(kw_only=True)
class RangedVector2(BaseObject):
    lo: float
    hi: float
    step: float | None = None
    default: tuple[float, float] | None = None

@dataclass
class Vector3(BaseObject):
    step: float | None = None
    default: tuple[float, float, float] | None = None

@dataclass
class Vector2(BaseObject):
    step: float | None = None
    default: tuple[float, float] | None = None
