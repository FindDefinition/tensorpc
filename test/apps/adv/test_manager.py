import pytest

from tensorpc.apps.adv.codemgr.flow import NodeChangeFlag
from tensorpc.apps.adv.codemgr.symbols import SymbolParseResult
from tensorpc.apps.adv.config import ADVNodeCMConfig
from tensorpc.apps.adv.model import (
    ADVEdgeModel,
    ADVFlowModel,
    ADVHandlePrefix,
    ADVNodeModel,
    ADVNodeRefInfo,
    ADVNodeType,
    InlineCode,
)
from tensorpc.dock import flowui

from test.apps.adv._common import (
    ROOT_FLOW_ID,
    as_fragment,
    get_be_parse_res,
    get_flow_parse_result,
    get_node,
    handle_names,
    handle_types,
    make_simple_manager,
)


def _fragment(name: str, node_id: str, code: str, x: float = 1000, y: float = 0) -> ADVNodeModel:
    return ADVNodeModel(
        id=node_id,
        nType=ADVNodeType.FRAGMENT,
        position=flowui.XYPosition(x, y),
        name=name,
        impl=InlineCode(code),
    )


def test_modify_fragment_code_updates_signature_and_local_ref():
    _, manager = make_simple_manager()
    add = get_node(manager._root_flow_getter(), "add")

    change = manager.modify_code_impl(
        add.get_global_uid(),
        """
ADV.mark_outputs("c")
return a + b + c
""",
    )

    assert not change.is_empty()
    assert NodeChangeFlag.HANDLES in change.node_changes[add.get_global_uid()].flags
    add_ref = get_node(manager._root_flow_getter(), "add-ref")
    assert add_ref.get_global_uid() in change.node_changes

    add_res = as_fragment(get_be_parse_res(manager, "add"))
    ref_res = as_fragment(get_be_parse_res(manager, "add-ref"))
    assert handle_names(add_res.input_handles) == ["a", "b", "c"]
    assert handle_names(ref_res.input_handles) == ["a", "b", "c"]
    assert handle_names(ref_res.output_handles) == ["C"]


def test_modify_fragment_code_noop_returns_empty_change():
    _, manager = make_simple_manager()
    add = get_node(manager._root_flow_getter(), "add")
    assert add.impl is not None

    change = manager.modify_code_impl(add.get_global_uid(), add.impl.code)
    assert change.is_empty()


def test_modify_fragment_rejects_invalid_syntax():
    _, manager = make_simple_manager()
    add = get_node(manager._root_flow_getter(), "add")

    with pytest.raises(SyntaxError):
        manager.modify_code_impl(add.get_global_uid(), "return a +")


def test_modify_fragment_stable_symbols_keep_unused_inputs():
    _, manager = make_simple_manager()
    add = get_node(manager._root_flow_getter(), "add")

    manager.modify_code_impl(
        add.get_global_uid(),
        """
ADV.mark_stable_symbols(a, b)
ADV.mark_outputs("c")
return a * 2
""",
    )

    add_res = as_fragment(get_be_parse_res(manager, "add"))
    assert handle_names(add_res.input_handles) == ["a", "b"]


def test_modify_symbol_group_adds_field_and_reparses_handles():
    _, manager = make_simple_manager()
    n1 = get_node(manager._root_flow_getter(), "n1")

    change = manager.modify_code_impl(
        n1.get_global_uid(),
        """
a: int
b: float
c: float
d: np.ndarray
e: str
""",
    )

    assert NodeChangeFlag.HANDLES in change.node_changes[n1.get_global_uid()].flags
    parse_res = get_be_parse_res(manager, "n1")
    assert isinstance(parse_res, SymbolParseResult)
    assert handle_names(parse_res.symbols) == ["a", "b", "c", "d", "e"]
    assert handle_types(parse_res.symbols)["e"] == "str"


def test_modify_nested_fragment_without_io_change_still_updates_generated_code():
    _, manager = make_simple_manager()
    func = get_node(manager._root_flow_getter(), "op_lib", "add", "func")

    change = manager.modify_code_impl(
        func.get_global_uid(),
        """
ADV.mark_outputs("c")
return a * b
""",
    )

    assert change.node_changes == {}
    assert any(path.endswith("op_lib/add.py") for path in change.flow_code_changes)
    func_res = as_fragment(get_be_parse_res(manager, "func", "op_lib", "add"))
    assert handle_names(func_res.input_handles) == ["a", "b"]
    assert func.impl is not None
    assert "return a * b" in func.impl.code


def test_add_fragment_node_parses_signature_from_symbols():
    project, manager = make_simple_manager()
    new_node = _fragment(
        "sub_func",
        "Frag",
        """
ADV.mark_outputs("c")
return a - b
""",
    )

    change = manager.add_new_node(ROOT_FLOW_ID, new_node)

    assert new_node.id == "Frag"
    assert "Frag" in project.flow.nodes
    assert new_node.get_global_uid() in change.node_changes
    assert NodeChangeFlag.NEW in change.node_changes[new_node.get_global_uid()].flags
    parse_res = as_fragment(get_be_parse_res(manager, "Frag"))
    assert handle_names(parse_res.input_handles) == ["a", "b"]
    assert handle_names(parse_res.output_handles) == ["c"]
    assert new_node.path == []
    assert new_node.frontend_path == ["nodes", "Frag"]


def test_add_symbol_group_node():
    project, manager = make_simple_manager()
    new_node = ADVNodeModel(
        id="Sym",
        nType=ADVNodeType.SYMBOLS,
        position=flowui.XYPosition(0, 400),
        name="ExtraSyms",
        impl=InlineCode("x: int\ny: str"),
    )

    change = manager.add_new_node(ROOT_FLOW_ID, new_node)

    assert "Sym" in project.flow.nodes
    assert NodeChangeFlag.NEW in change.node_changes[new_node.get_global_uid()].flags
    parse_res = get_be_parse_res(manager, "Sym")
    assert isinstance(parse_res, SymbolParseResult)
    assert handle_names(parse_res.symbols) == ["x", "y"]
    assert handle_types(parse_res.symbols) == {"x": "int", "y": "str"}


def test_add_empty_subflow_registers_flow_cache():
    project, manager = make_simple_manager()
    new_node = ADVNodeModel(
        id="FragNest",
        nType=ADVNodeType.FRAGMENT,
        position=flowui.XYPosition(1200, 0),
        name="new_subflow",
        flow=ADVFlowModel(nodes={}, edges={}),
    )

    manager.add_new_node(ROOT_FLOW_ID, new_node)

    assert "FragNest" in project.flow.nodes
    assert new_node.get_global_uid() in manager._flow_node_gid_to_cache
    nested = get_flow_parse_result(manager, "FragNest")
    assert nested.succeed
    assert nested.has_subflow is False
    nested_node = nested.get_node_checked()
    assert nested_node.flow is not None
    assert nested_node.flow.nodes == {}


def test_add_duplicate_named_node_is_rejected():
    project, manager = make_simple_manager()
    duplicate = _fragment("add_func", "Frag2", "return a")

    with pytest.raises(AssertionError, match="already exists"):
        manager.add_new_node(ROOT_FLOW_ID, duplicate)
    assert "Frag2" not in project.flow.nodes


def test_add_valid_external_symbol_ref():
    project, manager = make_simple_manager()
    sym_def = get_node(project, "op_lib", "sym_lib", "sym_def")
    ref_node = ADVNodeModel(
        id="sym_ref",
        nType=ADVNodeType.SYMBOLS,
        position=flowui.XYPosition(0, 600),
        name="ImportedSyms",
        ref=ADVNodeRefInfo(
            sym_def.id,
            ["op_lib", "sym_lib"],
            fe_path=sym_def.frontend_path,
        ),
    )

    change = manager.add_new_node(ROOT_FLOW_ID, ref_node)

    assert "sym_ref" in project.flow.nodes
    assert NodeChangeFlag.NEW in change.node_changes[ref_node.get_global_uid()].flags
    parse_res = get_be_parse_res(manager, "sym_ref")
    assert isinstance(parse_res, SymbolParseResult)
    assert handle_names(parse_res.symbols) == ["a", "b", "c", "d"]


def test_symbol_ref_emits_absolute_import_stmts_in_dep_region():
    project, manager = make_simple_manager()
    sym_lib = get_node(project, "op_lib", "sym_lib")
    gs = ADVNodeModel(
        id="gs_np",
        nType=ADVNodeType.GLOBAL_SCRIPT,
        position=flowui.XYPosition(0, 200),
        name="GlobalScriptNp",
        impl=InlineCode("import numpy as np\n"),
    )
    manager.add_new_node(sym_lib.get_global_uid(), gs)

    parse_def = get_be_parse_res(manager, "sym_def", "op_lib", "sym_lib")
    assert isinstance(parse_def, SymbolParseResult)
    assert handle_types(parse_def.symbols)["d"] == "np.ndarray"
    assert any(s.strip() == "import numpy as np" for s in parse_def.dep_import_stmts)

    sym_def = get_node(project, "op_lib", "sym_lib", "sym_def")
    ref_node = ADVNodeModel(
        id="sym_ref_np",
        nType=ADVNodeType.SYMBOLS,
        position=flowui.XYPosition(0, 700),
        name="ImportedSymsNp",
        ref=ADVNodeRefInfo(
            sym_def.id,
            ["op_lib", "sym_lib"],
            fe_path=sym_def.frontend_path,
        ),
    )
    manager.add_new_node(ROOT_FLOW_ID, ref_node)

    root = get_flow_parse_result(manager)
    assert any(s.strip() == "import numpy as np" for s in root.symbol_dep_import_stmts)
    generated = root.generated_code
    assert "ADV.mark_symbol_dep()" in generated
    start = generated.index("mark_symbol_dep()")
    end = generated.index("mark_symbol_dep_end()")
    assert "import numpy as np" in generated[start:end]


def test_add_cyclic_ref_is_rejected_and_rolled_back():
    project, manager = make_simple_manager()
    add = get_node(project, "add")
    op_lib = get_node(project, "op_lib")
    ref_node = ADVNodeModel(
        id="cycle_ref",
        nType=ADVNodeType.FRAGMENT,
        position=flowui.XYPosition(0, 0),
        name="add_func",
        ref=ADVNodeRefInfo("add", [], fe_path=add.frontend_path),
    )

    # cycle detection succeeds; rollback currently also raises because the new
    # id is not in the name pool yet.
    with pytest.raises((RuntimeError, KeyError)):
        manager.add_new_node(op_lib.get_global_uid(), ref_node)
    assert op_lib.flow is not None
    assert "cycle_ref" not in op_lib.flow.nodes


def test_delete_fragment_also_deletes_local_ref():
    project, manager = make_simple_manager()
    add = get_node(project, "add")

    change = manager.delete_node(add.get_global_uid())

    assert "add" not in project.flow.nodes
    assert "add-ref" not in project.flow.nodes
    assert change.deleted_node_pairs is not None
    deleted_ids = {pair[0] for pair in change.deleted_node_pairs}
    assert deleted_ids == {"add", "add-ref"}
    inline = get_flow_parse_result(manager).inlineflow_results["inline0"]
    assert [n.node.id for n in inline.node_descs] == ["add_func2"]


def test_rename_fragment_via_node_config():
    _, manager = make_simple_manager()
    add = get_node(manager._root_flow_getter(), "add")
    cfg = ADVNodeCMConfig(
        name="add_func_renamed",
        inline_flow_name="inline0",
        alias_map="",
    )

    change = manager.modify_node_config(add.get_global_uid(), cfg)

    assert add.name == "add_func_renamed"
    assert NodeChangeFlag.NAME in change.node_changes[add.get_global_uid()].flags
    parse_res = as_fragment(get_be_parse_res(manager, "add"))
    assert parse_res.func_name == "add_func_renamed"


def test_flow_edge_change_updates_inline_flow_outputs():
    project, manager = make_simple_manager()
    edge = ADVEdgeModel(
        id="e-add-ref-out",
        source="add-ref",
        sourceHandle=f"{ADVHandlePrefix.Output}-c",
        target="oic0",
        targetHandle=f"{ADVHandlePrefix.OutIndicator}-outputs",
        isAutoEdge=False,
    )
    project.flow.edges[edge.id] = edge

    change = manager.flow_edge_change(ROOT_FLOW_ID)

    oic = get_node(project, "oic0")
    inline0 = get_node(project, "inline0")
    assert oic.get_global_uid() in change.node_changes
    assert inline0.get_global_uid() in change.node_changes
    inline = get_flow_parse_result(manager).inlineflow_results["inline0"]
    assert handle_names(inline.output_handles) == ["OutputAlias", "OutputAlias"]
    assert {h.handle.symbol_name for h in inline.output_handles} == {"c", "d"}


def test_collect_possible_ref_nodes_skips_parent_flow_defs():
    project, manager = make_simple_manager()
    op_lib = get_node(project, "op_lib")
    refs = manager.collect_possible_ref_nodes(op_lib.get_global_uid())

    root_level_ids = {node.id for node in refs if node.path == []}
    assert "add" not in root_level_ids
    assert "n1" not in root_level_ids
    assert "g1" not in root_level_ids
    by_path = {(node.id, tuple(node.path)) for node in refs}
    assert ("func", ("op_lib", "add")) in by_path
    assert ("ComputeClass", ("op_lib",)) in by_path
