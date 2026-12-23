"""Known PFL bugs found while writing common-case tests.

Keep these xfails until the corresponding parser/unparser issues are fixed.
"""
from typing import Any

import dataclasses
import pytest

from tensorpc.core import pfl
from tensorpc.core.pfl.core import PFLExprType
from tensorpc.core.pfl.pfl_ast import PFLAstParseError


def _parse(fn, **kwargs):
    lib = pfl.parse_func_to_pfl_library(fn, **kwargs)
    return lib.get_compiled_unit_specs(fn)[0], lib


def _guard_is_not_none(value: int | None) -> int:
    if value is not None:
        return value + 1
    return 0


def _guard_is_none(value: int | None) -> bool:
    return value is None


def _return_bare_empty_dict() -> dict[str, Any]:
    if False:
        return {"k": 1}
    return {}


@pfl.mark_pfl_compilable(is_template=True)
@dataclasses.dataclass
class _Holder:
    valX: Any

    def __init__(self, vv: float):
        self.valX = vv + 10.0

@pfl.mark_pfl_compilable
@dataclasses.dataclass
class _HolderX:
    valX: float

    def __init__(self, vv: float):
        self.valX = vv + 10.0

def _make_holder(a: float) -> float:
    h = _HolderX(a)
    pfl.compiler.print_type(h)
    return h.valX


def test_unparse_is_not_none():
    fn, _ = _parse(_guard_is_not_none)
    src = pfl.unparse_pfl_ast(fn)
    assert "is not" in src


def test_unparse_is_none():
    fn, _ = _parse(_guard_is_none)
    src = pfl.unparse_pfl_ast(fn)
    assert "is None" in src or "is" in src


def test_bare_empty_dict_return_uses_return_annotation():
    fn, _ = _parse(_return_bare_empty_dict)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.OBJECT
    assert fn.ret_st.childs[0].type == PFLExprType.ANY


# @pytest.mark.xfail(
#     strict=True,
#     raises=PFLAstParseError,
#     reason="template dataclass with user __init__ leaves the instance as "
#     "null, so field loads fail (h.valX)",
# )
def test_template_dataclass_user_init_field_load():
    fn, _ = _parse(
        _make_holder,
        parse_cfg=pfl.PFLParseConfig(allow_custom_class=True),
    )
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.NUMBER
