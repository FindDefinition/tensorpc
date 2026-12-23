import dataclasses
from typing import Any

import pytest

from tensorpc.core import pfl
from tensorpc.core.pfl.core import (PFLExprType, PFLParseCache, is_undefined)
from tensorpc.core.pfl.pfl_ast import PFLAstParseError, PFLCall, PFLReturn
from tensorpc.core.pfl.pfl_reg import StdRegistryItem


def _parse(fn, **kwargs):
    lib = pfl.parse_func_to_pfl_library(fn, **kwargs)
    return lib.get_compiled_unit_specs(fn)[0], lib


@dataclasses.dataclass
class Point:
    x: float
    y: float

    def scaled(self, s: float) -> float:
        return self.x * s + self.y


@dataclasses.dataclass
class Box:
    origin: Point
    size: float

    def area_offset(self, extra: float) -> float:
        return self.origin.scaled(self.size) + extra


@pfl.mark_pfl_compilable
def _use_box(box: Box, extra: float) -> float:
    return box.area_offset(extra)


@dataclasses.dataclass
class Counter:
    n: int = 0

    def bump(self, d: int) -> int:
        self.n += d
        return self.n


@dataclasses.dataclass
class Vec:
    x: float
    y: float


@dataclasses.dataclass
class OffsetVec:
    x: float

    def __init__(self, vv: float):
        self.x = vv + 10.0


@dataclasses.dataclass
class Affine:
    scale: float
    bias: float

    def __call__(self, value: float) -> float:
        return self.scale * value + self.bias


@dataclasses.dataclass
class StdCallable:
    def __call__(self, value: float) -> float:
        return value


@dataclasses.dataclass
class FactoryDefault:
    values: list[int] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ScalarDefault:
    value: int = 1


@dataclasses.dataclass
class UnsupportedDefault:
    value: Any = frozenset({1})


_CONSTRUCT_CFG = pfl.PFLParseConfig(allow_custom_class=True)


def _construct_generated(x: float, y: float) -> float:
    v = Vec(x, y)
    return v.x + v.y


def _construct_user_init(a: float) -> float:
    v = OffsetVec(a)
    return v.x


def _call_dataclass_object(fn: Affine, value: float) -> float:
    return fn(value)


def _call_std_dataclass_object(fn: StdCallable, value: float) -> float:
    return fn(value)


def _accept_factory_default(value: FactoryDefault) -> int:
    return 0


def _accept_scalar_default(value: ScalarDefault) -> int:
    return 0


def _accept_unsupported_default(value: UnsupportedDefault) -> int:
    return 0


def _construct_factory_default(values: list[int]) -> FactoryDefault:
    return FactoryDefault(values)


def _construct_factory_default_implicitly() -> FactoryDefault:
    return FactoryDefault()


def _construct_unsupported_default_implicitly() -> UnsupportedDefault:
    return UnsupportedDefault()


def test_nested_dataclass_method_call():
    fn, lib = _parse(Box.area_offset)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.NUMBER
    deps = lib.get_compiled_unit_specs(Point.scaled)
    assert deps


def test_marked_function_calls_dataclass_method():
    fn, lib = _parse(_use_box)
    ret = fn.body[0]
    assert isinstance(ret, PFLReturn)
    assert isinstance(ret.value, PFLCall)
    assert lib.get_compiled_unit_specs(Box.area_offset)


def test_field_augassign_on_self():
    fn, _ = _parse(Counter.bump)
    src = pfl.unparse_pfl_ast(fn)
    assert "n" in src


def test_construct_generated_dataclass_and_use_fields():
    fn, _ = _parse(_construct_generated, parse_cfg=_CONSTRUCT_CFG)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.NUMBER
    src = pfl.unparse_pfl_ast(fn)
    assert "Vec" in src


def test_construct_user_init_dataclass_and_use_fields():
    fn, _ = _parse(_construct_user_init, parse_cfg=_CONSTRUCT_CFG)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.NUMBER
    src = pfl.unparse_pfl_ast(fn)
    assert "OffsetVec" in src


def test_call_dataclass_object_compiles_dunder_call():
    fn, lib = _parse(_call_dataclass_object)
    ret = fn.body[0]
    assert isinstance(ret, PFLReturn)
    assert isinstance(ret.value, PFLCall)
    assert ret.value.st.type == PFLExprType.NUMBER
    assert ret.value.st.compiled_uid is not None
    assert lib.get_compiled_unit_specs(Affine.__call__)


def test_call_std_dataclass_object_does_not_compile_dunder_call(
        monkeypatch: pytest.MonkeyPatch):
    original = PFLParseCache.cached_get_std_item
    std_item = StdRegistryItem(StdCallable, "TestCallable")

    def get_std_item(cache: PFLParseCache, dcls: type):
        if dcls is StdCallable:
            return std_item
        return original(cache, dcls)

    monkeypatch.setattr(PFLParseCache, "cached_get_std_item", get_std_item)
    fn, lib = _parse(_call_std_dataclass_object)
    ret = fn.body[0]
    assert isinstance(ret, PFLReturn)
    assert isinstance(ret.value, PFLCall)
    assert ret.value.st.type == PFLExprType.NUMBER
    assert ret.value.st.compiled_uid is None
    assert all(unit.compile_info.original is not StdCallable.__call__
               for unit in lib.all_compiled.values()
               if hasattr(unit, "compile_info"))


def test_js_dataclass_defaults_are_serialized_or_required():
    # Backend-neutral parsing keeps the previous behavior and ignores
    # default_factory.
    _parse(_accept_factory_default, parse_cfg=pfl.PFLParseConfig())

    factory_fn, _ = _parse(_accept_factory_default, backend="js")
    factory_field = factory_fn.args[0].st.get_dcls_info_checked().args[0]
    assert is_undefined(factory_field.default)
    assert not factory_field.serialize_default

    unsupported_fn, _ = _parse(_accept_unsupported_default, backend="js")
    unsupported_field = (
        unsupported_fn.args[0].st.get_dcls_info_checked().args[0])
    assert is_undefined(unsupported_field.default)
    assert not unsupported_field.serialize_default

    # Supplying a factory-backed field explicitly remains constructible.
    _parse(_construct_factory_default, backend="js")
    with pytest.raises(PFLAstParseError, match="arg values"):
        _parse(_construct_factory_default_implicitly, backend="js")
    with pytest.raises(PFLAstParseError, match="arg value"):
        _parse(_construct_unsupported_default_implicitly, backend="js")

    neutral_fn, _ = _parse(
        _accept_scalar_default, parse_cfg=pfl.PFLParseConfig())
    js_fn, _ = _parse(_accept_scalar_default, backend="js")
    neutral_field = neutral_fn.args[0].st.get_dcls_info_checked().args[0]
    js_field = js_fn.args[0].st.get_dcls_info_checked().args[0]
    assert not neutral_field.serialize_default
    assert js_field.serialize_default
