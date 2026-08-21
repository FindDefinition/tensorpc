import dataclasses

from tensorpc.core import pfl
from tensorpc.core.pfl import pflpath
from tensorpc.core.pfl.core import PFLExprType
from tensorpc.core.pfl.pfl_ast import PFLAttribute, PFLBinOp


@dataclasses.dataclass
class Model:
    a: int
    b: list[int]


def test_typed_attr_expr():
    node = pfl.PFLParser().parse_expr_string_to_pfl_ast(
        "root.a + 5", {}, {"root": Model})
    assert isinstance(node, PFLBinOp)
    assert node.st.type == PFLExprType.NUMBER
    assert isinstance(node.left, PFLAttribute)


def test_partial_type_infer_exprs():
    exprs = ["root.a + 5", "not b[0]", "b[0] > a['asd']"]
    for expr in exprs:
        node = pfl.parse_expr_string_to_pfl_ast(
            expr, {}, {}, partial_type_infer=True)
        assert node is not None


def test_search_arithmetic_and_stdlib():
    assert pflpath.search("a + b", {"a": 5, "b": 3}) == 8
    assert pflpath.search("Math.max(a, b) + Math.E", {"a": 5, "b": 3}) == (
        5 + pfl.js.Math.E)
    assert pflpath.search("len(a)", {"a": [0, 1, 2, 3]}) == 4


def test_search_slices():
    data = {"a": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]}
    assert pflpath.search("a[1:4]", data) == [1, 2, 3]
    assert pflpath.search("a[7:2:-2]", data) == [7, 5, 3]
    assert pflpath.search("a[4:]", data) == [4, 5, 6, 7, 8, 9]


def test_search_dict_attr_and_list_add():
    assert pflpath.search("a.b", {"a": {"b": 10}}) == 10
    assert pflpath.search("a_lst + b_lst", {"a_lst": [5], "b_lst": [3]
                                           }) == [5, 3]


def test_search_getroot():
    data = {"a": 5, "b": 3}
    assert pflpath.search("getRoot().a", data) == 5


def test_compile_and_dump_roundtrip():
    node = pflpath.compile_pflpath("a + 1")
    dumped = pflpath.dump_pflpath(node)
    assert dumped
    compact = pflpath.compile_pflpath_to_compact_str("a + 1")
    assert isinstance(compact, str)
    assert compact
