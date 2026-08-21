import dataclasses
from typing import Any

import pytest

from tensorpc.core import pfl
from tensorpc.core.pfl.pfl_ast import PFLAstParseError


@dataclasses.dataclass
class _Leaf:
    value: int | None
    required: int = 1


@dataclasses.dataclass
class _Branch:
    leaf: _Leaf
    optional_leaf: _Leaf | None


@dataclasses.dataclass
class _Root:
    branch: _Branch


def _guarded_chain(root: _Root) -> int:
    if root.branch.leaf.value is not None:
        return root.branch.leaf.value + 1
    return 0


def _guarded_optional_parent(root: _Root) -> int:
    if root.branch.optional_leaf is not None:
        if root.branch.optional_leaf.value is not None:
            return root.branch.optional_leaf.value + 1
    return 0


def _short_circuit_chain(root: _Root) -> int:
    if (root.branch.optional_leaf is not None
            and root.branch.optional_leaf.value is not None):
        return root.branch.optional_leaf.value + 1
    return 0


def _short_circuit_or(leaf: _Leaf | None) -> int:
    if leaf is None or leaf.value is None:
        return 0
    return 1


def _negated_guard(value: int | None) -> int:
    if not (value is None):
        return value + 1
    return 0


def _negative_branch(value: int | None) -> int:
    if value is None:
        return 0
    else:
        return value + 1


def _while_guard(value: int | None) -> int:
    while value is not None:
        return value + 1
    return 0


def _refine_attr_after_assign(root: _Root) -> int:
    root.branch.leaf.value = 2
    return root.branch.leaf.value + 1


def _refine_chain_after_assign(root: _Root) -> int:
    root.branch.optional_leaf = _Leaf(1)
    return root.branch.optional_leaf.required + 1


def _refine_parameter_after_assign(value: int | None) -> int:
    value = 2
    return value + 1


def _refine_annotated_name_after_assign() -> int:
    value: int | None = 2
    return value + 1


def _annotated_name_from_any(paths: list[Any]) -> int:
    value: int = paths[0]
    return value + 1


def _store_uses_declared_optional_type(root: _Root) -> int:
    if root.branch.leaf.value is not None:
        root.branch.leaf.value = None
    return 0


def _parent_write_invalidates_child(root: _Root) -> int:
    if root.branch.optional_leaf is not None:
        root.branch.optional_leaf = None
        return root.branch.optional_leaf.value + 1
    return 0


def _root_write_invalidates_descendant(root: _Root,
                                       replacement: _Root) -> int:
    if root.branch.leaf.value is not None:
        root = replacement
        return root.branch.leaf.value + 1
    return 0


_NARROWING_CONFIG = pfl.PFLParseConfig(
    allow_kw=True,
    allow_remove_optional_based_on_cond=True,
)


@pytest.mark.parametrize("func", [
    _guarded_chain,
    _guarded_optional_parent,
    _short_circuit_chain,
    _short_circuit_or,
    _negated_guard,
    _negative_branch,
    _while_guard,
    _refine_attr_after_assign,
    _refine_chain_after_assign,
    _refine_parameter_after_assign,
    _annotated_name_from_any,
    _store_uses_declared_optional_type,
])
def test_flow_narrowing_accepts_safe_loads(func):
    pfl.parse_func_to_pfl_library(func, parse_cfg=_NARROWING_CONFIG)


@pytest.mark.parametrize("func", [
    _parent_write_invalidates_child,
    _root_write_invalidates_descendant,
    _refine_annotated_name_after_assign,
])
def test_unsafe_refined_load_is_rejected(
        func, capsys: pytest.CaptureFixture[str]):
    with pytest.raises(PFLAstParseError):
        pfl.parse_func_to_pfl_library(
            func,
            parse_cfg=_NARROWING_CONFIG)
    capsys.readouterr()
