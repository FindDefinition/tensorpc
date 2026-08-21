import dataclasses
from typing import Any

from tensorpc.core import pfl
from tensorpc.core.pfl.core import PFLExprType
from tensorpc.core.pfl.pfl_ast import PFLCall, PFLFor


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
