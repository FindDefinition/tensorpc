import pytest

from tensorpc.core import pfl
from tensorpc.core.pfl.core import PFLExprType
from tensorpc.core.pfl.pfl_ast import (PFLAnnAssign, PFLAstParseError,
                                      PFLBinOp, PFLCall, PFLCompare, PFLFor,
                                      PFLIf, PFLIfExp, PFLReturn, PFLWhile)


def _parse(fn, **kwargs):
    lib = pfl.parse_func_to_pfl_library(fn, **kwargs)
    return lib.get_compiled_unit_specs(fn)[0], lib


def _arith(a: int, b: int) -> int:
    c = a + b * 2 - 1
    c += 3
    c %= 10
    return c // 2


def _bool_compare(flag: bool, name: str, n: int) -> bool:
    return flag and name.startswith("x") and n >= 0 and not (n < 0)


def _ternary(a: int) -> bool:
    return False if a > 5 else True


def _if_else(a: int) -> int:
    if a > 10:
        d = 5
    else:
        d = 3
    return d


def _loops(n: int) -> int:
    d = 0
    for j in range(n):
        d += j
    i = 0
    while i < 3:
        d += 1
        i += 1
    return d


def _string_ops(name: str) -> str:
    parts = name.strip().lower().split("-")
    return ",".join(parts)


def _containers(xs: list[int], rec: dict[str, int]) -> int:
    xs.append(1)
    rec["k"] = rec["k"] + 1
    return len(xs) + rec["k"]


def _fstring(name: str, n: int) -> str:
    return f"{name}:{n}"


def _bitwise(flags: int) -> bool:
    return (flags & 1) != 0


def _ann_assign() -> int:
    value: int = 2
    return value + 1


def _unsupported_set(value: int) -> int:
    values = {value}
    return value if values else 0


def test_arith_and_augassign_parse():
    fn, _ = _parse(_arith)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.NUMBER
    src = pfl.unparse_pfl_ast(fn)
    assert "+=" in src or "Add" in src or "+" in src


def test_bool_compare_and_string_method():
    fn, _ = _parse(_bool_compare)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.BOOL
    assert any(isinstance(n, PFLCall) for n in pfl.walk(fn))


def test_ternary_ifexp():
    fn, _ = _parse(_ternary)
    rets = [s for s in fn.body if isinstance(s, PFLReturn)]
    assert rets
    assert isinstance(rets[0].value, PFLIfExp)


def test_if_else_joins_branch_locals():
    fn, _ = _parse(_if_else)
    assert any(isinstance(s, PFLIf) for s in fn.body)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.NUMBER


def test_for_and_while():
    fn, _ = _parse(_loops)
    kinds = {type(s) for s in pfl.walk(fn)}
    assert PFLFor in kinds
    assert PFLWhile in kinds


def test_string_and_join():
    src = pfl.unparse_pfl_ast(_parse(_string_ops)[0])
    assert "strip" in src
    assert "join" in src


def test_list_dict_mutation():
    fn, _ = _parse(_containers)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.NUMBER


def test_fstring():
    fn, _ = _parse(_fstring)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.STRING


def test_bitwise_flags():
    fn, _ = _parse(_bitwise)
    assert any(isinstance(n, PFLBinOp) or isinstance(n, PFLCompare)
               for n in pfl.walk(fn))


def test_ann_assign():
    fn, _ = _parse(_ann_assign)
    assert any(isinstance(s, PFLAnnAssign) for s in fn.body)


def test_set_literal_is_rejected(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(PFLAstParseError):
        _parse(_unsupported_set)
    capsys.readouterr()


def test_expr_string_typed_binop():
    node = pfl.parse_expr_string_to_pfl_ast("a + 1", {}, {"a": int})
    assert isinstance(node, PFLBinOp)
    assert node.st.type == PFLExprType.NUMBER
