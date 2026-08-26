from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Optional, Type, Union, TypeVar, cast, get_origin

from tensorpc.core.annolib import DataclassType
import tensorpc.core.dataclass_dispatch as dataclasses
import inspect
import dataclasses

from tensorpc.core.pfl.constants import PFL_BUILTIN_PROXY_INIT_FN

@dataclasses.dataclass
class StdRegistryItem:
    dcls: type[DataclassType] | Callable
    mapped_name: str
    mapped: ModuleType | type | Callable | None = None
    # if backend is None, it means all backends share this item
    backend: str | None = "js"
    is_temp: bool = False
    is_func: bool = False
    is_builtin: bool = False
    # if a dataclass can't be created from auto-generated dataclass __init__ in pfl, we must set this.
    # PFLCall then rejects Type(...) for that stdlib dataclass.
    disable_dcls_ctor: bool = False
    namespace_aliases: dict[str, type[DataclassType]] = dataclasses.field(
        default_factory=dict)
    # used to register some system std function used in decorator (disable type check)
    _internal_disable_type_check: bool = False
    # only available in dcls.
    partial_constexpr_fields: set[str] | None = None
    # wben some args is constexpr in constructor,
    # we can create a partial-constexpr dataclass.
    constexpr_infer: Callable[..., Any] | None = None
    is_compiler_fn: bool = False


T = TypeVar("T")


def _is_classvar_annotation(anno: Any) -> bool:
    return anno is ClassVar or get_origin(anno) is ClassVar


class StdRegistry:

    def __init__(self):
        self.global_dict: dict[tuple[str, str | None], StdRegistryItem] = {}
        self._mapped_backend_to_item: dict[tuple[Any, str | None], StdRegistryItem] = {}
        self._type_backend_to_item: dict[tuple[Any, str | None], StdRegistryItem] = {}
        self._type_to_item: dict[Any, StdRegistryItem] = {}

    def register(
        self,
        func=None,
        *,
        mapped_name: str | None = None,
        mapped: ModuleType | type | Callable | None = None,
        backend: str | None = "js",
        backend_cfg: dict[str, tuple[str, ModuleType | type | Callable | None]] | None = None,
        disable_dcls_ctor: bool = False,
        partial_constexpr_fields: set[str] | None = None,
        constexpr_infer: Callable[..., Any] | None = None,
        _internal_disable_type_check: bool = False,
        _is_register_builtin_proxy: bool = False,
        is_compiler_fn: bool = False,
    ):

        def wrapper(func: T) -> T:

            backends: list[str | None] = []
            mapped_names: list[str] = []
            mappeds: dict[str | None, ModuleType | type | Callable] = {}
            if backend_cfg is not None:
                for backend_, (mapped_name_, mapped_) in backend_cfg.items():
                    backends.append(backend_)
                    mapped_names.append(mapped_name_)
                    if mapped_ is not None:
                        mappeds[backend_] = mapped_
            else:
                assert mapped_name is not None
                backends = [backend]
                mapped_names = [mapped_name]
                if mapped is not None:
                    mappeds = {backend: mapped}
                else:
                    mappeds = {}
            namespace_aliases: dict[str, type[DataclassType]] = {}
            if _is_register_builtin_proxy:
                assert inspect.isclass(func) and dataclasses.is_dataclass(func), "builtin only support class (dataclass)"
                init_fn = inspect.getattr_static(func, PFL_BUILTIN_PROXY_INIT_FN, None)
                assert init_fn is not None and isinstance(init_fn, staticmethod), "your builtin proxy class must have a __pfl_proxy_init__ staticmethod."
            else:
                assert inspect.isclass(func) or inspect.isfunction(
                    func
                ), "register_compute_node should be used on class or function"
                if inspect.isclass(func):
                    assert dataclasses.is_dataclass(
                        func
                    ), "std object must be a dataclass if it isn't a global function"
                    # iterate class vars of this dataclasses since we use it as namespace alias.
                    # the value of classvar must be registered dataclass.
                    for attr, cls in inspect.get_annotations(func).items():
                        if _is_classvar_annotation(cls):
                            value = getattr(func, attr)
                            if inspect.isclass(
                                value
                            ):
                                assert inspect.isclass(
                                    value
                                ) and dataclasses.is_dataclass(
                                    value
                                ), "classvar (used as namespace alias) must be a dataclass class"
                                registered_item = self.get_item_by_key(value)
                                if registered_item is None:
                                    raise ValueError(
                                        f"ClassVar {attr} of {func.__name__} must be registered as a std object."
                                    )
                                namespace_aliases[attr] = cast(type[DataclassType],
                                                            registered_item.dcls)
                else:
                    assert partial_constexpr_fields is None
            for backend_, mapped_name_ in zip(backends, mapped_names):
                if not mappeds:
                    mapped_ = None
                else:
                    mapped_ = mappeds[backend_]
                assert mapped_name_ is not None
                key_ = mapped_name_
                assert (
                    key_, backend_
                ) not in self.global_dict, f"Duplicate registration for {key_} with backend {backend_}"
                item = StdRegistryItem(
                    dcls=func,
                    mapped_name=mapped_name_,
                    mapped=mapped_,
                    backend=backend_,
                    is_func=inspect.isfunction(func),
                    disable_dcls_ctor=disable_dcls_ctor,
                    namespace_aliases=namespace_aliases,
                    partial_constexpr_fields=partial_constexpr_fields,
                    constexpr_infer=constexpr_infer,
                    is_builtin=_is_register_builtin_proxy,
                    _internal_disable_type_check=_internal_disable_type_check,
                    is_compiler_fn=is_compiler_fn,
                )

                if mapped is not None:
                    assert (mapped_, backend_) not in self._mapped_backend_to_item, f"Duplicate mapped type {mapped_} for {key_} with backend {backend_}"
                    self._mapped_backend_to_item[(mapped_, backend_)] = item
                    self._type_backend_to_item[(mapped_, backend_)] = item
                self.global_dict[(key_, backend_)] = item
                self._type_backend_to_item[(func, backend_)] = item
                self._type_to_item[func] = item
            return cast(T, func)

        if func is None:
            return wrapper
        else:
            return wrapper(func)

    def __contains__(self, key: tuple[str, str]):
        return key in self.global_dict

    def __getitem__(self, key: tuple[str, str]):
        return self.global_dict[key]

    def items(self):
        yield from self.global_dict.items()

    def get_item_by_key(
        self,
        type_or_fn: Any,
    ) -> StdRegistryItem | None:
        return self._type_to_item.get(type_or_fn, None)

    def _backend_matches(self, item_backend: str | None, backend: str) -> bool:
        return item_backend is None or item_backend == backend

    def is_registered_type(self, ty: Any, backend: str) -> bool:
        if (ty, backend) in self._type_backend_to_item:
            return True
        if (ty, None) in self._type_backend_to_item:
            return True
        return False

    def get_item_by_dcls(
        self,
        dcls: Any,
        backend: str = "js",
    ) -> StdRegistryItem | None:
        check_items = self.global_dict
        for _, item in check_items.items():
            if not self._backend_matches(item.backend, backend):
                continue
            if item.dcls is dcls:
                return item
            if item.mapped is not None and item.mapped is dcls:
                return item
        return None

    def get_dcls_item_by_mapped_type(
        self,
        mapped_type: Any,
        backend: str = "js",
        _builtin_only: bool = False
    ) -> StdRegistryItem | None:
        check_items = self.global_dict
        for _, item in check_items.items():
            if _builtin_only and not item.is_builtin:
                continue
            if not self._backend_matches(item.backend, backend):
                continue
            if item.mapped is not None and item.mapped is mapped_type:
                return item
        return None

    def get_proxy_dcls_by_mapped_type(
        self,
        mapped_type: Any,
        backend: str = "js",
    ) -> StdRegistryItem | None:
        return self.get_dcls_item_by_mapped_type(
            mapped_type,
            backend=backend,
            _builtin_only=True,
        )

STD_REGISTRY = StdRegistry()


def register_pfl_std(
    func=None,
    *,
    mapped_name: str | None = None,
    mapped: ModuleType | type | Callable | None = None,
    backend: str | None = "js",
    backend_cfg: dict[str, tuple[str, ModuleType | type | Callable | None]] | None = None,
    disable_dcls_ctor: bool = False,
    partial_constexpr_fields: set[str] | None = None,
    constexpr_infer: Callable[..., Any] | None = None,
    _internal_disable_type_check: bool = False,
):
    return STD_REGISTRY.register(
        func,
        mapped_name=mapped_name,
        mapped=mapped,
        backend=backend,
        backend_cfg=backend_cfg,
        disable_dcls_ctor=disable_dcls_ctor,
        partial_constexpr_fields=partial_constexpr_fields,
        constexpr_infer=constexpr_infer,
        _internal_disable_type_check=_internal_disable_type_check)

def register_pfl_builtin_proxy(
    func=None,
    *,
    mapped_name: str | None = None,
    mapped: ModuleType | type | Callable | None = None,
    backend: str | None = "js",
    backend_cfg: dict[str, tuple[str, ModuleType | type | Callable | None]] | None = None,
    _internal_disable_type_check: bool = False,
):
    return STD_REGISTRY.register(
        func,
        mapped_name=mapped_name,
        mapped=mapped,
        backend=backend,
        backend_cfg=backend_cfg,
        _internal_disable_type_check=_internal_disable_type_check,
        _is_register_builtin_proxy=True)

ALL_COMPILE_TIME_FUNCS: set[Callable] = set()


def register_pfl_compiler_func(
    func=None,
    *,
    mapped_name: str | None = None,
    mapped: ModuleType | type | Callable | None = None,
):

    return STD_REGISTRY.register(
        func,
        mapped=mapped,
        mapped_name=mapped_name,
        backend=None,
        is_compiler_fn=True)



