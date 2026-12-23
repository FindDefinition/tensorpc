import dataclasses
from typing import Any

import pytest

from tensorpc.core import pfl
from tensorpc.core.pfl.backends import MotionCanvas as mc
from tensorpc.core.pfl.core import PFLExprType
from tensorpc.core.pfl.pfl_ast import PFLAstParseError, PFLCall, PFLFor
from tensorpc.core.pfl.pfl_reg import STD_REGISTRY


def _parse(fn, **kwargs):
    lib = pfl.parse_func_to_pfl_library(fn, **kwargs)
    return lib.get_compiled_unit_specs(fn)[0], lib


def _math(a: float, b: float) -> float:
    c = pfl.js.Math.pow(a, b)
    return pfl.js.Math.max(c, pfl.js.Math.sin(a), 1.0)


def _clamp(x: float) -> float:
    return pfl.js.MathUtil.clamp(x, 0.0, 1.0)


def _len_range(xs: list[int]) -> int:
    n = 0
    for _j in range(len(xs)):
        n += 1
    return n


def _dict_items(a: dict[str, int]) -> int:
    s = 0
    for k, v in a.items():
        s += v + len(k)
    return s


@dataclasses.dataclass
class Tree:
    children: dict[str, "Tree"]
    value: int


def _getitempath(tree: Tree, path: list[Any]) -> int:
    node: Tree | None = pfl.js.Common.getItemPath(tree, path)
    if node is not None:
        return node.value
    return 0


def _math_ctor() -> Any:
    return pfl.js.Math()


def _numpy_ctor() -> int:
    return pfl.js.Numpy().float32


def _perfetto_ctor() -> str:
    c = pfl.js.PerfettoColor((1.0, 2.0, 3.0), "rgb(1, 2, 3)")
    return c.cssString


def _signal_ctor() -> mc.Signal:
    return mc.Signal()


def _node_ctor() -> mc.Node:
    return mc.Node()


def _view2d_ctor() -> mc.View2D:
    return mc.View2D()


def _rect_ctor() -> mc.Rect:
    return mc.Rect({"width": 1.0})


def test_math_stdlib_calls():
    fn, _ = _parse(_math)
    calls = [n for n in pfl.walk(fn) if isinstance(n, PFLCall)]
    assert len(calls) >= 2
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.NUMBER


def test_mathutil_clamp():
    fn, _ = _parse(_clamp)
    src = pfl.unparse_pfl_ast(fn)
    assert "clamp" in src


def test_len_and_range():
    fn, _ = _parse(_len_range)
    assert any(isinstance(n, PFLFor) for n in pfl.walk(fn))


def test_dict_items_for_loop():
    fn, _ = _parse(_dict_items)
    src = pfl.unparse_pfl_ast(fn)
    assert "items" in src
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.NUMBER


def test_common_getitempath():
    fn, _ = _parse(_getitempath)
    src = " ".join(
        pfl.unparse_pfl_expr(n) for n in pfl.walk(fn)
        if isinstance(n, PFLCall))
    assert "getItemPath" in src


def test_js_stdlib_dataclasses_disable_ctor():
    js_dcls = [
        item for (name, backend), item in STD_REGISTRY.global_dict.items()
        if backend == "js" and not item.is_func
        and item.mapped_name.split(".", 1)[0] != "MotionCanvas"
    ]
    assert js_dcls
    assert all(item.disable_dcls_ctor for item in js_dcls)


@pytest.mark.parametrize("fn,mapped", [
    (_math_ctor, "Math"),
    (_numpy_ctor, "Numpy"),
    (_perfetto_ctor, "PerfettoColor"),
    (_signal_ctor, "MotionCanvas.Signal"),
    (_node_ctor, "MotionCanvas.Node"),
    (_view2d_ctor, "MotionCanvas.View2D"),
])
def test_disabled_stdlib_dataclass_ctor_is_rejected(fn, mapped: str):
    with pytest.raises(PFLAstParseError, match="constructor of stdlib dataclass"):
        _parse(fn)
    with pytest.raises(PFLAstParseError, match=mapped):
        _parse(fn)


def test_motioncanvas_shape_ctor_still_allowed():
    fn, _ = _parse(_rect_ctor)
    calls = [n for n in pfl.walk(fn) if isinstance(n, PFLCall)]
    assert any(n.func.st.mapped == "MotionCanvas.Rect" for n in calls)
