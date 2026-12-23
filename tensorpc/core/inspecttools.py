"""Inspection helpers with TensorPC's module filtering policy."""

import types
from typing import Callable

from pflang import inspecttools as _inspecttools
from pflang.inspecttools import (
    chehck_obj_is_pybind as chehck_obj_is_pybind,
    filter_local_vars as filter_local_vars,
    findsource_by_lines as findsource_by_lines,
    get_all_members_by_type as get_all_members_by_type,
    get_co_qualname_from_frame as get_co_qualname_from_frame,
    get_members as get_members,
    get_members_by_type as get_members_by_type,
    get_obj_userdefined_properties as get_obj_userdefined_properties,
    getsourcelinesby_lines as getsourcelinesby_lines,
    is_obj_builtin_or_module as is_obj_builtin_or_module,
    isclassmethod as isclassmethod,
    isproperty as isproperty,
    isstaticmethod as isstaticmethod,
    unwrap_fn_static_cls_property as unwrap_fn_static_cls_property,
)


def _include_module(module: types.ModuleType) -> bool:
    return (not module.__name__.startswith("tensorpc")
            or module.__name__.startswith("tensorpc.dock.sampleapp"))


def get_function_defined_type(func: Callable):
    return _inspecttools.get_function_defined_type(func, module_filter=_include_module)
