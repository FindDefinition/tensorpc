from tensorpc.apps.adv.codemgr.flow import FlowParseResult
from tensorpc.apps.adv.codemgr.misc import GlobalScriptParseResult, OutIndicatorParseResult
from tensorpc.apps.adv.codemgr.symbols import SymbolParseResult
from tensorpc.apps.adv.constants import TENSORPC_ADV_ROOT_FLOW_ID
from tensorpc.apps.adv.model import ADVHandlePrefix, ADVNodeFlags, ADVNodeType

from test.apps.adv._common import (
    as_fragment,
    get_be_parse_res,
    get_flow_cache,
    get_flow_parse_result,
    handle_names,
    handle_symbol_names,
    handle_types,
    make_simple_manager,
)


def test_parse_all_flows_in_simple_project():
    project, manager = make_simple_manager()

    expected_flow_ids = {
        TENSORPC_ADV_ROOT_FLOW_ID,
        project.flow.nodes["op_lib"].get_global_uid(),
        project.flow.nodes["nf1"].get_global_uid(),
    }
    op_lib = project.flow.nodes["op_lib"]
    assert op_lib.flow is not None
    for nested_id in ("sym_lib", "add", "sub", "div", "mul", "ComputeClass"):
        expected_flow_ids.add(op_lib.flow.nodes[nested_id].get_global_uid())

    assert set(manager._flow_node_gid_to_cache) == expected_flow_ids
    for flow_gid, fcache in manager._flow_node_gid_to_cache.items():
        res = fcache.parser.get_flow_parse_result_checked()
        assert res.succeed, (flow_gid, res.error_msg)
        for node_id, be_node in fcache.parser._be_nodes_map.items():
            assert be_node.parse_res is not None, (flow_gid, node_id)
            assert be_node.parse_res.succeed, (
                flow_gid,
                node_id,
                be_node.parse_res.error_msg,
            )


def test_root_flow_contains_expected_nodes_and_subflows():
    _, manager = make_simple_manager()
    root = get_flow_parse_result(manager)

    assert root.has_subflow is True
    assert root.node is None
    node_ids = set(manager.get_root_flow_id_fcache()[1].flow.nodes)
    assert node_ids == {
        "op_lib",
        "g1",
        "n1",
        "inline0",
        "add",
        "add_func2",
        "add-ref",
        "oic0",
        "nf1",
        "nf1-mul-ref",
    }
    assert {n.node.id for n in root.ext_be_nodes} == {"op_lib", "nf1", "nf1-mul-ref"}


def test_root_symbol_group_parses_fields_and_keeps_source_types():
    _, manager = make_simple_manager()
    parse_res = get_be_parse_res(manager, "n1")
    assert isinstance(parse_res, SymbolParseResult)
    assert parse_res.symbol_cls_name == "SymbolGroup0"
    assert handle_names(parse_res.symbols) == ["a", "b", "c", "d"]
    assert handle_types(parse_res.symbols) == {
        "a": "int",
        "b": "float",
        "c": "float",
        "d": "np.ndarray",
    }
    assert any(s.strip() == "import numpy as np" for s in parse_res.dep_import_stmts)
    root = get_flow_parse_result(manager)
    # local def: the GS node already carries the import; don't duplicate in dep region
    assert root.symbol_dep_import_stmts == []


def test_root_add_fragment_signature_from_used_symbols():
    _, manager = make_simple_manager()
    parse_res = as_fragment(get_be_parse_res(manager, "add"))

    assert parse_res.func_name == "add_func"
    assert parse_res.out_type == "single"
    assert handle_names(parse_res.input_handles) == ["a", "b"]
    assert handle_types(parse_res.input_handles) == {"a": "int", "b": "float"}
    assert handle_names(parse_res.output_handles) == ["c"]
    assert handle_types(parse_res.output_handles) == {"c": "float"}
    assert handle_symbol_names(parse_res.output_handles) == ["c"]


def test_fragment_output_alias_is_applied():
    _, manager = make_simple_manager()
    parse_res = as_fragment(get_be_parse_res(manager, "add_func2"))

    assert handle_names(parse_res.input_handles) == ["a", "c"]
    assert handle_names(parse_res.output_handles) == ["D"]
    assert handle_symbol_names(parse_res.output_handles) == ["d"]
    assert parse_res.output_handles[0].handle.id == f"{ADVHandlePrefix.Output}-d"


def test_local_ref_copies_def_signature_and_applies_alias_map():
    _, manager = make_simple_manager()
    def_res = as_fragment(get_be_parse_res(manager, "add"))
    ref_res = as_fragment(get_be_parse_res(manager, "add-ref"))
    be_ref = manager.get_root_flow_id_fcache()[1].parser._be_nodes_map["add-ref"]

    assert be_ref.is_local_ref is True
    assert handle_names(ref_res.input_handles) == handle_names(def_res.input_handles)
    assert handle_names(ref_res.output_handles) == ["C"]
    assert handle_symbol_names(ref_res.output_handles) == ["c"]
    assert ref_res.alias_map == "c->C"


def test_inline_flow_collects_connected_inputs_outputs_and_body_order():
    _, manager = make_simple_manager()
    root = get_flow_parse_result(manager)
    inline = root.inlineflow_results["inline0"]

    assert inline.desc_node is not None
    assert inline.desc_node.id == "inline0"
    assert [n.node.id for n in inline.node_descs] == ["add", "add-ref", "add_func2"]
    assert handle_names(inline.input_handles) == ["a", "b", "c"]
    assert handle_names(inline.output_handles) == ["OutputAlias"]
    assert handle_symbol_names(inline.output_handles) == ["d"]

    desc_res = as_fragment(get_be_parse_res(manager, "inline0"))
    assert desc_res.out_type == "dict"
    assert handle_names(desc_res.input_handles) == ["a", "b", "c"]
    assert handle_names(desc_res.output_handles) == ["OutputAlias"]


def test_out_indicator_binds_to_fragment_output():
    _, manager = make_simple_manager()
    parse_res = get_be_parse_res(manager, "oic0")
    assert isinstance(parse_res, OutIndicatorParseResult)
    assert parse_res.handle.handle.name == "OutputAlias"
    assert parse_res.handle.handle.source_info is not None
    assert parse_res.handle.handle.source_info.node_id == "add_func2"
    assert parse_res.handle.handle.source_info.handle_id == f"{ADVHandlePrefix.Output}-d"


def test_global_script_keeps_impl_code():
    _, manager = make_simple_manager()
    parse_res = get_be_parse_res(manager, "g1")
    assert isinstance(parse_res, GlobalScriptParseResult)
    assert "import numpy as np" in parse_res.code


def test_root_user_edges_are_kept():
    _, manager = make_simple_manager()
    root = get_flow_parse_result(manager)
    user_edges = {(e.source, e.sourceHandle, e.target, e.targetHandle) for e in root.edges if not e.isAutoEdge}
    out = ADVHandlePrefix.Output
    inp = ADVHandlePrefix.Input
    oic = ADVHandlePrefix.OutIndicator
    assert user_edges == {
        ("n1", f"{out}-a", "add", f"{inp}-a"),
        ("n1", f"{out}-b", "add", f"{inp}-b"),
        ("n1", f"{out}-a", "add_func2", f"{inp}-a"),
        ("n1", f"{out}-c", "add_func2", f"{inp}-c"),
        ("add_func2", f"{out}-d", "oic0", f"{oic}-outputs"),
        ("n1", f"{out}-a", "add-ref", f"{inp}-a"),
    }


def test_nested_add_flow_builds_main_inline_function():
    _, manager = make_simple_manager()
    add_flow = get_flow_parse_result(manager, "op_lib", "add")

    assert add_flow.func_name == "add"
    assert add_flow.out_type == "dict"
    assert handle_names(add_flow.input_handles) == ["a", "b"]
    assert handle_names(add_flow.output_handles) == ["c"]
    assert "add" in add_flow.inlineflow_results
    assert [n.node.id for n in add_flow.inlineflow_results["add"].node_descs] == ["func"]

    func_res = as_fragment(get_be_parse_res(manager, "func", "op_lib", "add"))
    assert func_res.func_name == "add_func"
    assert handle_names(func_res.input_handles) == ["a", "b"]
    assert handle_names(func_res.output_handles) == ["c"]

    oic = get_be_parse_res(manager, "o0", "op_lib", "add")
    assert isinstance(oic, OutIndicatorParseResult)
    assert oic.handle.handle.name == "c"


def test_sym_lib_keeps_unresolved_numpy_annotation_without_global_script():
    _, manager = make_simple_manager()
    parse_res = get_be_parse_res(manager, "sym_def", "op_lib", "sym_lib")
    assert isinstance(parse_res, SymbolParseResult)
    assert handle_names(parse_res.symbols) == ["a", "b", "c", "d"]
    # this nested flow has no global script, so np.ndarray stays as written
    assert handle_types(parse_res.symbols)["d"] == "np.ndarray"


def test_compute_class_parses_init_method_and_classmethod():
    _, manager = make_simple_manager()
    class_flow = get_flow_parse_result(manager, "op_lib", "ComputeClass")
    assert class_flow.is_class() is True
    assert handle_names(class_flow.input_handles) == ["a"]
    assert class_flow.out_type == "single"
    assert handle_names(class_flow.output_handles) == ["compute_class"]
    assert class_flow.output_handles[0].handle.type == "Self"

    init_res = as_fragment(get_be_parse_res(manager, "__init__", "op_lib", "ComputeClass"))
    assert init_res.out_type == "none"
    assert handle_names(init_res.input_handles) == ["a"]

    from_number = as_fragment(get_be_parse_res(manager, "from_number", "op_lib", "ComputeClass"))
    assert from_number.out_type == "self"
    assert handle_names(from_number.input_handles) == ["a"]
    assert handle_names(from_number.output_handles) == ["compute_class"]

    add_method = as_fragment(get_be_parse_res(manager, "add_method", "op_lib", "ComputeClass"))
    assert handle_names(add_method.input_handles) == ["a", "b"]
    assert handle_names(add_method.output_handles) == ["c"]

    node = get_flow_parse_result(manager, "op_lib", "ComputeClass").get_node_checked()
    assert node.nType == ADVNodeType.CLASS


def test_compute_class_method_flags_are_preserved():
    project, _ = make_simple_manager()
    class_node = project.flow.nodes["op_lib"].flow.nodes["ComputeClass"]
    assert class_node.flow is not None
    flags = {nid: ADVNodeFlags(n.flags) for nid, n in class_node.flow.nodes.items()}
    assert ADVNodeFlags.IS_CLASSMETHOD in flags["from_number"]
    assert ADVNodeFlags.IS_METHOD in flags["add_method"]
    assert ADVNodeFlags.IS_METHOD in flags["__init__"]
    assert ADVNodeFlags.IS_INLINE_FLOW_DESC in flags["inline_flow_0"]


def test_nested0_refs_op_lib_mul_and_exposes_dict_output():
    _, manager = make_simple_manager()
    nested = get_flow_parse_result(manager, "nf1")
    assert nested.func_name == "nested0"
    assert nested.out_type == "dict"
    assert handle_names(nested.output_handles) == ["c"]
    # mul is a ref; edges from local s1 now share the same handle objects as
    # the flow symbol scope, so a/b are collected as nested0 args
    assert handle_names(nested.input_handles) == ["a", "b"]

    mul_node = get_flow_cache(manager, "nf1").parser._be_nodes_map["mul"]
    assert mul_node.is_ext_node is True
    assert mul_node.is_local_ref is False
    mul_res = as_fragment(mul_node.parse_res)
    assert handle_names(mul_res.input_handles) == ["a", "b"]
    assert handle_names(mul_res.output_handles) == ["c"]


def test_external_subflow_ref_reuses_op_lib_mul_signature():
    _, manager = make_simple_manager()
    parse_res = get_be_parse_res(manager, "nf1-mul-ref")
    assert isinstance(parse_res, FlowParseResult)
    assert handle_names(parse_res.input_handles) == ["a", "b"]
    assert handle_names(parse_res.output_handles) == ["c"]
    assert parse_res.out_type == "dict"

    be = manager.get_root_flow_id_fcache()[1].parser._be_nodes_map["nf1-mul-ref"]
    assert be.is_ext_node is True
    assert be.node.ref is not None
    assert be.node.ref.node_id == "mul"
    assert be.node.ref.import_path == ["op_lib"]
