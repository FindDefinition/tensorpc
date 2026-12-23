from typing import Any

from tensorpc.core import pfl
from tensorpc.core.pfl.core import PFLExprType
from tensorpc.core.pfl.pfl_ast import (PFLAnnAssign, PFLArray, PFLCall,
                                         PFLDict, PFLReturn, PFLTuple)


def _annotated_empty_containers() -> None:
    numbers: list[int] = []
    records: dict[str, float] = {}
    nested: list[list[int]] = [[]]


@pfl.mark_pfl_compilable
def _consume_containers(numbers: list[int], records: dict[str, float],
                        nested: list[list[int]], options: dict[str, Any]) -> int:
    return len(numbers) + len(records) + len(nested) + len(options)


def _call_with_empty_containers() -> int:
    return _consume_containers([], {}, [[]], options={})


def _return_empty_dict() -> dict[str, Any]:
    return {}


def _return_nested_empty_containers(
) -> tuple[list[int], dict[str, float]]:
    return [], {}


def _assert_array_of(st, child_type: PFLExprType,
                     origin_type: type | None = None) -> None:
    assert st.type == PFLExprType.ARRAY
    assert st.childs[0].type == child_type
    if origin_type is not None:
        assert st.childs[0].get_origin_type_checked() is origin_type


def test_annotation_context_types_empty_container_subexpressions():
    lib = pfl.parse_func_to_pfl_library(_annotated_empty_containers)
    fn = lib.get_compiled_unit_specs(_annotated_empty_containers)[0]
    assignments = [stmt for stmt in fn.body if isinstance(stmt, PFLAnnAssign)]

    numbers, records, nested = assignments
    assert isinstance(numbers.value, PFLArray)
    _assert_array_of(numbers.value.st, PFLExprType.NUMBER, int)
    assert isinstance(records.value, PFLDict)
    assert records.value.st.type == PFLExprType.OBJECT
    assert records.value.st.childs[0].type == PFLExprType.NUMBER
    assert records.value.st.childs[0].get_origin_type_checked() is float
    assert isinstance(nested.value, PFLArray)
    assert isinstance(nested.value.elts[0], PFLArray)
    _assert_array_of(nested.value.elts[0].st, PFLExprType.NUMBER, int)


def test_function_signature_context_types_empty_arguments():
    lib = pfl.parse_func_to_pfl_library(
        _call_with_empty_containers,
        parse_cfg=pfl.PFLParseConfig(allow_kw=True),
    )
    fn = lib.get_compiled_unit_specs(_call_with_empty_containers)[0]
    return_stmt = fn.body[0]
    call = return_stmt.value
    assert isinstance(call, PFLCall)

    numbers, records, nested = call.args
    _assert_array_of(numbers.st, PFLExprType.NUMBER, int)
    assert records.st.type == PFLExprType.OBJECT
    assert records.st.childs[0].type == PFLExprType.NUMBER
    assert records.st.childs[0].get_origin_type_checked() is float
    assert isinstance(nested, PFLArray)
    assert isinstance(nested.elts[0], PFLArray)
    _assert_array_of(nested.elts[0].st, PFLExprType.NUMBER, int)
    assert isinstance(call.vals, list)
    options = call.vals[0]
    assert options.st.type == PFLExprType.OBJECT
    assert options.st.childs[0].type == PFLExprType.ANY


def test_return_annotation_context_types_empty_container():
    lib = pfl.parse_func_to_pfl_library(_return_empty_dict)
    fn = lib.get_compiled_unit_specs(_return_empty_dict)[0]
    return_stmt = fn.body[0]
    assert isinstance(return_stmt, PFLReturn)
    assert isinstance(return_stmt.value, PFLDict)
    assert return_stmt.value.st.type == PFLExprType.OBJECT
    assert return_stmt.value.st.childs[0].type == PFLExprType.ANY


def test_return_annotation_context_types_nested_empty_containers():
    lib = pfl.parse_func_to_pfl_library(_return_nested_empty_containers)
    fn = lib.get_compiled_unit_specs(_return_nested_empty_containers)[0]
    return_stmt = fn.body[0]
    assert isinstance(return_stmt, PFLReturn)
    assert isinstance(return_stmt.value, PFLTuple)
    array, mapping = return_stmt.value.elts
    assert isinstance(array, PFLArray)
    _assert_array_of(array.st, PFLExprType.NUMBER, int)
    assert isinstance(mapping, PFLDict)
    assert mapping.st.type == PFLExprType.OBJECT
    assert mapping.st.childs[0].get_origin_type_checked() is float
