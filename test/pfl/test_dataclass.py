import dataclasses

from tensorpc.core import pfl
from tensorpc.core.pfl.core import PFLExprType
from tensorpc.core.pfl.pfl_ast import PFLCall, PFLReturn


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


_CONSTRUCT_CFG = pfl.PFLParseConfig(allow_custom_class=True)


def _construct_generated(x: float, y: float) -> float:
    v = Vec(x, y)
    return v.x + v.y


def _construct_user_init(a: float) -> float:
    v = OffsetVec(a)
    return v.x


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
