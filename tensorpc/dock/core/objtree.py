""" Object Tree

Object tree is a tree structure of objects, which can be used to store
objects in a tree structure, and can be used to find objects by type.

It's used to provide loose coupling between objects, and can be easily
intergrated into GUI TreeView.

Object Inspector in tensorpc supports UserObjTree natively. if you want to
add new object type to Object Inspector, you need to register it.


"""

import asyncio
import contextlib
import contextvars
import inspect
from typing import (Any, Callable, Coroutine, Dict, Generator, Iterator, List,
                    Optional, Protocol, Set, Tuple, Type, TypeVar, Union)
import uuid
from typing_extensions import ContextManager
from tensorpc.core.moduleid import get_qualname_of_type, get_mro_qualnames_of_type

T = TypeVar("T")


class ObjTreeContextProtocol(Protocol):
    nodes: dict[str, "UserObjTreeProtocol"]


class UserObjTreeProtocol(Protocol):

    def get_childs(self) -> dict[str, "Any | UserObjTreeProtocol"]:
        ...

    def enter_context(
        self, node: "UserObjTreeProtocol"
    ) -> ContextManager["ObjTreeContextProtocol"]:
        ...

    def default_expand(self) -> bool:
        ...

    # def update_tree(self) -> None:
    #     ...

    # async def update_tree_async(self) -> None:
    #     ...

    # def attach_update_tree_callback(self, func: Callable[[], Union[Coroutine[None, None, None], None]]):
    #     ...


class ObjTreeContext:

    def __init__(self, nodes: dict[str, "UserObjTreeProtocol"]) -> None:
        self.nodes: dict[str, "UserObjTreeProtocol"] = nodes


T_treeitem = TypeVar("T_treeitem", bound=UserObjTreeProtocol)

OBJ_TREE_CONTEXT_VAR: contextvars.ContextVar[
    ObjTreeContextProtocol | None] = contextvars.ContextVar(
        "objtree_context", default=None)


def get_objtree_context() -> ObjTreeContextProtocol | None:
    return OBJ_TREE_CONTEXT_VAR.get()


# def enter_obj_tree_context(node: UserObjTreeProtocol) -> Generator["ObjTreeContextProtocol", None, None]:
#     ctx = ObjTreeContext(node)
#     token = OBJ_TREE_CONTEXT_VAR.set(ctx)
#     try:
#         yield ctx
#     finally:
#         OBJ_TREE_CONTEXT_VAR.reset(token)


class UserObjTree:

    def __init__(self) -> None:
        self._childs: dict[str, Any | "UserObjTreeProtocol"] = {}
        self._objtree_update_tree_callback: Callable[[], Coroutine[None, None, None] | None] | None = None

    def get_childs(self) -> dict[str, "Any | UserObjTreeProtocol"]:
        return self._childs

    @contextlib.contextmanager
    def enter_context(
        self, node: "UserObjTreeProtocol"
    ) -> Generator["ObjTreeContextProtocol", None, None]:
        ctx_prev = OBJ_TREE_CONTEXT_VAR.get()
        nodes_prev: dict[str, "UserObjTreeProtocol"] = {}
        token: contextvars.Token | None = None
        if ctx_prev is not None:
            nodes_prev = ctx_prev.nodes
        key = str(uuid.uuid4())
        ctx = ObjTreeContext({key: node, **nodes_prev})
        token = OBJ_TREE_CONTEXT_VAR.set(ctx)
        try:
            yield ctx
        finally:
            OBJ_TREE_CONTEXT_VAR.reset(token)

    def default_expand(self) -> bool:
        return True

    def find_may_exist(
            self,
            obj_type: type[T],
            validator: Callable[[T], bool] | None = None) -> T | None:
        """find a child object of self node by type of obj.
        if not exist, return None.
        """
        if _check_node(self, obj_type, validator):
            return self  # type: ignore

        return find_tree_child_item_may_exist(self, obj_type, UserObjTree,
                                              validator)

    def find(self,
             obj_type: type[T],
             validator: Callable[[T], bool] | None = None) -> T:
        """find a child object of self by type of obj.
        if not exist, raise an error.
        """
        if _check_node(self, obj_type, validator):
            return self  # type: ignore

        return find_tree_child_item(self, obj_type, UserObjTree, validator)

    def update_tree(self):
        # TODO if we run in executor, we need to get loop in main thread.
        asyncio.run_coroutine_threadsafe(self.update_tree_async(),
                                         asyncio.get_running_loop())

    async def update_tree_async(self):
        if self._objtree_update_tree_callback is not None:
            res = self._objtree_update_tree_callback()
            if inspect.iscoroutine(res):
                await res

    def attach_update_tree_callback(self,
                                    func: Callable[[],
                                                   Coroutine[None, None, None] | None]):
        self._objtree_update_tree_callback = func


def find_tree_child_item_may_exist(
        root: UserObjTreeProtocol,
        obj_type: type[T],
        node_type: type[T_treeitem],
        validator: Callable[[T], bool] | None = None) -> T | None:
    obj_type_qnames = get_mro_qualnames_of_type(obj_type)

    childs_dict = root.get_childs()
    res_foreach: list[UserObjTreeProtocol] = []

    for k, v in childs_dict.items():
        v_type_qname = get_qualname_of_type(type(v))
        if v_type_qname in obj_type_qnames:
            if validator is None or (validator is not None
                                     and validator(v)):  # type: ignore
                return v  # type: ignore
        if isinstance(v, node_type):
            res_foreach.append(v)
            # res = find_tree_child_item_may_exist(v, obj_type, node_type)
            # if res is not None:
            #     return res
    for v in res_foreach:
        res = find_tree_child_item_may_exist(v, obj_type, node_type)
        if res is not None:
            return res
    return None


def _get_tree_child_items_recursive(
        root: UserObjTreeProtocol,
        obj_type: type[T],
        node_type: type[T_treeitem],
        validator: Callable[[T], bool] | None = None) -> list[T]:
    childs_dict = root.get_childs()
    res: list[T] = []
    # we use qualname to compare type, because type may be different
    # when we reload module which is quite often in GUI.
    obj_type_qnames = get_mro_qualnames_of_type(obj_type)
    for k, v in childs_dict.items():
        v_type_qname = get_qualname_of_type(type(v))
        if v_type_qname in obj_type_qnames:
            if validator is None or (validator is not None
                                     and validator(v)):  # type: ignore
                res.append(v)  # type: ignore
        elif isinstance(v, node_type):
            res.extend(_get_tree_child_items_recursive(v, obj_type, node_type))
    return res


def _check_node(node: UserObjTreeProtocol,
                obj_type: type[T],
                validator: Callable[[T], bool] | None = None):
    obj_type_qnames = get_mro_qualnames_of_type(obj_type)
    # check root
    v_type_qname = get_qualname_of_type(type(node))
    if v_type_qname in obj_type_qnames:
        if validator is None or (validator is not None
                                 and validator(node)):  # type: ignore
            return True
    return False


def get_tree_child_items(
        root: UserObjTreeProtocol,
        obj_type: type[T],
        node_type: type[T_treeitem],
        validator: Callable[[T], bool] | None = None) -> list[T]:
    res: list[T] = []
    if _check_node(root, obj_type, validator):
        res.append(root)  # type: ignore
    res += _get_tree_child_items_recursive(root, obj_type, node_type,
                                           validator)
    return res


def find_tree_child_item(root: UserObjTreeProtocol,
                         obj_type: type[T],
                         node_type: type[T_treeitem],
                         validator: Callable[[T], bool] | None = None) -> T:
    res = find_tree_child_item_may_exist(root, obj_type, node_type, validator)
    assert res is not None, f"can't find type {obj_type} in root."
    return res


def find(obj_type: type[T],
         validator: Callable[[T], bool] | None = None) -> T:
    """find a child object of current context node by type of obj.
    if not exist, raise an error.
    """
    ctx = get_objtree_context()
    assert ctx is not None
    res: T | None = None
    for node in ctx.nodes.values():
        if _check_node(node, obj_type, validator):
            return node  # type: ignore

        res = find_tree_child_item_may_exist(node, obj_type, UserObjTree,
                                             validator)
        if res is not None:
            break
    assert res is not None, f"can't find type {obj_type} in root."
    return res


def find_may_exist(
        obj_type: type[T],
        validator: Callable[[T], bool] | None = None) -> T | None:
    """find a child object of current context node by type of obj.
    if not exist, return None.
    """
    ctx = get_objtree_context()
    assert ctx is not None
    res: T | None = None
    for node in ctx.nodes.values():
        if _check_node(node, obj_type, validator):
            return node  # type: ignore

        res = find_tree_child_item_may_exist(node, obj_type, UserObjTree,
                                             validator)
        if res is not None:
            break
    return res


def _apply_tree_child_items_recursive(
        root: UserObjTree, name_parts: tuple[str, ...],
        apply_fn: Callable[[tuple[str, ...], Any], None]) -> None:
    childs_dict = root.get_childs()
    for k, v in childs_dict.items():
        if isinstance(v, UserObjTree):
            apply_fn((*name_parts, k), v)
            _apply_tree_child_items_recursive(v, (*name_parts, k), apply_fn)
        else:
            apply_fn((*name_parts, k), v)


def apply_tree_child_items(
        root: UserObjTree, apply_fn: Callable[[tuple[str, ...], Any],
                                              None]) -> None:
    childs_dict = root.get_childs()
    for k, v in childs_dict.items():
        if isinstance(v, UserObjTree):
            apply_fn((k, ), v)
            _apply_tree_child_items_recursive(v, (k, ), apply_fn)
        else:
            apply_fn((k, ), v)
