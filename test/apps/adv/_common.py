from typing import Sequence

from tensorpc.apps.adv.codemgr.core import BackendHandle
from tensorpc.apps.adv.codemgr.flow import ADVProjectBackendManager, FlowCache, FlowParseResult
from tensorpc.apps.adv.codemgr.fragment import FragmentParseResult
from tensorpc.apps.adv.constants import TENSORPC_ADV_ROOT_FLOW_ID
from tensorpc.apps.adv.model import ADVNodeModel, ADVProject
from tensorpc.apps.adv.test_data.simple import get_simple_nested_model


def make_simple_manager() -> tuple[ADVProject, ADVProjectBackendManager]:
    project = get_simple_nested_model()
    manager = ADVProjectBackendManager.from_project_getter(lambda: project)
    return project, manager


def get_node(project: ADVProject, *node_ids: str) -> ADVNodeModel:
    flow = project.flow
    node: ADVNodeModel | None = None
    for i, node_id in enumerate(node_ids):
        node = flow.nodes[node_id]
        if i < len(node_ids) - 1:
            assert node.flow is not None, f"node {node_ids[:i + 1]} has no nested flow"
            flow = node.flow
    assert node is not None
    return node


def get_flow_cache(manager: ADVProjectBackendManager, *flow_node_ids: str) -> FlowCache:
    if not flow_node_ids:
        return manager.get_root_flow_id_fcache()[1]
    node = get_node(manager._root_flow_getter(), *flow_node_ids)
    return manager._flow_node_gid_to_cache[node.get_global_uid()]


def get_flow_parse_result(
    manager: ADVProjectBackendManager, *flow_node_ids: str
) -> FlowParseResult:
    return get_flow_cache(manager, *flow_node_ids).parser.get_flow_parse_result_checked()


def get_be_parse_res(manager: ADVProjectBackendManager, node_id: str, *flow_node_ids: str):
    return get_flow_cache(manager, *flow_node_ids).parser._be_nodes_map[node_id].parse_res


def handle_names(handles: Sequence[BackendHandle]) -> list[str]:
    return [h.handle.name for h in handles]


def handle_symbol_names(handles: Sequence[BackendHandle]) -> list[str]:
    return [h.handle.symbol_name for h in handles]


def handle_types(handles: Sequence[BackendHandle]) -> dict[str, str]:
    return {h.handle.name: h.handle.type for h in handles}


def as_fragment(parse_res: object) -> FragmentParseResult:
    assert isinstance(parse_res, FragmentParseResult)
    return parse_res


ROOT_FLOW_ID = TENSORPC_ADV_ROOT_FLOW_ID
