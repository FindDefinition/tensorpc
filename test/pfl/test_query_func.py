import dataclasses
from typing import Any, cast

from tensorpc.core import pfl
from tensorpc.core.pfl.core import PFLExprType
from tensorpc.core.pfl.pfl_ast import PFLDict, PFLIf, PFLReturn


def _parse(fn, **kwargs):
    lib = pfl.parse_func_to_pfl_library(fn, **kwargs)
    return lib.get_compiled_unit_specs(fn)[0], lib

_IS_INPUT = 1
_IS_DISABLED = 2


@dataclasses.dataclass
class Handle:
    id: str
    name: str
    flags: int
    type: str


@dataclasses.dataclass
class Node:
    id: str
    name: str
    handles: list[Handle]
    child: "Node | None" = None


@dataclasses.dataclass
class Flow:
    nodes: dict[str, Node]
    selected: list[str]
    tree: dict[str, Any]


@dataclasses.dataclass
class AppModel:
    text1: str
    text2: str
    datas: list[dict[str, Any]]
    flow: Flow
    cur_path: list[Any]

    @pfl.mark_pfl_compilable
    def get_complex_query(self) -> dict[str, Any]:
        return {
            "text1": self.text1,
            "text2": self.text2,
        }

    @pfl.mark_pfl_compilable
    def get_nested_query(self, paths: list[Any]) -> dict[str, Any]:
        index: int = paths[0]
        res: dict[str, Any] = {}
        if index >= len(self.datas):
            return res
        data = self.datas[index]
        name: str = data["name"]
        value: str = data["value"]
        res["value"] = name + "-" + value
        return res

    @pfl.mark_pfl_compilable
    def get_node_by_path(self) -> Node | None:
        node: Node | None = pfl.js.Common.getItemPath(self.flow.tree,
                                                      self.cur_path)
        return node

    @pfl.mark_pfl_compilable
    def get_selected_name(self) -> dict[str, Any]:
        res: dict[str, Any] = {"name": "", "ok": False}
        if len(self.flow.selected) != 1:
            return res
        node = self.flow.nodes[self.flow.selected[0]]
        res["name"] = node.name
        res["ok"] = True
        return res

    @pfl.mark_pfl_compilable
    def get_handle(self, paths: list[Any], node_id: str) -> dict[str, Any]:
        node = self.flow.nodes[node_id]
        handle_idx: int = paths[0]
        res: dict[str, Any] = {}
        if handle_idx >= len(node.handles):
            return res
        handle = node.handles[handle_idx]
        is_input = (handle.flags & _IS_INPUT) != 0
        is_connectable = (handle.flags & _IS_DISABLED) == 0
        name = handle.name
        if is_input:
            name = name + ":in"
        res["id"] = handle.id
        res["name"] = name
        res["is_input"] = is_input
        res["isConnectable"] = is_connectable
        res["tooltip"] = handle.type
        return res

    @pfl.mark_pfl_compilable
    def walk_optional_child(self, node_id: str) -> int:
        node = self.flow.nodes[node_id]
        if node.child is not None:
            return len(node.child.handles)
        return 0

    @pfl.mark_pfl_compilable
    def cast_path_result(self) -> str:
        raw = pfl.js.Common.getItemPath(self.flow.tree, self.cur_path)
        node = cast(Node | None, raw)
        if node is not None:
            return node.name
        return ""


def test_query_func_returns_object():
    fn, _ = _parse(AppModel.get_complex_query)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.OBJECT
    ret = fn.body[0]
    assert isinstance(ret, PFLReturn)
    assert isinstance(ret.value, PFLDict)


def test_nested_query_bounds_and_concat():
    fn, _ = _parse(AppModel.get_nested_query)
    assert any(isinstance(s, PFLIf) for s in pfl.walk(fn))
    src = pfl.unparse_pfl_ast(fn)
    assert "name" in src
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.OBJECT


def test_getitempath_optional_annotation():
    fn, _ = _parse(AppModel.get_node_by_path)
    src = pfl.unparse_pfl_ast(fn)
    assert "getItemPath" in src


def test_selected_node_dict_update():
    fn, _ = _parse(AppModel.get_selected_name)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.OBJECT


def test_handle_bitwise_and_path_index():
    fn, _ = _parse(AppModel.get_handle)
    src = pfl.unparse_pfl_ast(fn)
    assert "flags" in src
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.OBJECT


def test_optional_child_narrowing():
    _parse(AppModel.walk_optional_child)


def test_cast_getitempath_result():
    fn, _ = _parse(AppModel.cast_path_result)
    assert fn.ret_st is not None
    assert fn.ret_st.type == PFLExprType.STRING
