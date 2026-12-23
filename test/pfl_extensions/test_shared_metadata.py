"""Check the public boundary between TensorPC and pflang."""

import logging

import pflang.annolib
import pflang.evaluator
import pflang.funcid
import pflang.inspecttools
import pflang.moduleid
import pflang.tree_id
from tensorpc.core import annolib, asynctools, funcid, inspecttools, moduleid, tree_id
from tensorpc.core.event_emitter.single import SingleAsyncEventEmitter
from tensorpc.utils.uniquename import UniqueNamePool


def test_shared_metadata():
    assert annolib.AnnotatedType is pflang.annolib.AnnotatedType
    assert annolib.undefined is pflang.annolib.undefined
    assert funcid.split_func_id is pflang.funcid.split_func_id
    assert inspecttools.get_members is pflang.inspecttools.get_members
    assert moduleid.get_module_id_of_type is pflang.moduleid.get_module_id_of_type
    assert tree_id.UniqueTreeId is pflang.tree_id.UniqueTreeId
    for parts in ([], ["a.b", "c::d"]):
        uid = tree_id.UniqueTreeIdForTree.from_parts(parts, "::")
        assert type(uid) is tree_id.UniqueTreeIdForTree
        assert uid == pflang.tree_id.UniqueTreeId.from_parts(parts, "::")


def test_module_filter_belongs_to_tensorpc():
    method = tree_id.UniqueTreeIdForTree.append_part
    assert pflang.inspecttools.get_function_defined_type(method) is tree_id.UniqueTreeIdForTree
    assert inspecttools.get_function_defined_type(method) is None
    assert inspecttools.get_function_defined_type(UniqueNamePool.copy) is None


def test_runtime_utilities_are_local():
    assert SingleAsyncEventEmitter.__module__ == "tensorpc.core.event_emitter.single"
    assert asynctools.cancel_task.__module__ == "tensorpc.core.asynctools"
    assert UniqueNamePool.__module__ == "tensorpc.utils.uniquename"
    assert SingleAsyncEventEmitter is not pflang.evaluator.SingleAsyncEventEmitter
    assert asynctools.cancel_task is not pflang.evaluator.cancel_task
    assert UniqueNamePool is not pflang.evaluator.UniqueNamePool
    from rich.logging import RichHandler
    assert sum(isinstance(h, RichHandler) for h in logging.getLogger("pfl").handlers) == 1


def test_dataclass_dispatch_is_local():
    from pflang import dataclass_dispatch as standalone
    from tensorpc.core import dataclass_dispatch as local

    assert local.validate_selected_fields_from_model.__module__ == local.__name__
    assert local.PyDanticConfigForAnyObject == standalone.PyDanticConfigForAnyObject
    assert local.PyDanticConfigForAnyObject is not standalone.PyDanticConfigForAnyObject
    assert local.dataclass is standalone.dataclass
    assert local.MISSING is standalone.MISSING
