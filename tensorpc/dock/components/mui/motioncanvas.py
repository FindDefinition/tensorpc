import json

import tensorpc.core.dataclass_dispatch as dataclasses
from tensorpc.core import pfl
from typing import (TYPE_CHECKING, Any,
                    Awaitable, Callable, Coroutine, Dict, Generator, Iterable, List,
                    Optional, Set, Tuple, Type, TypeVar, Union)

from tensorpc.dock.core.appcore import Event, get_batch_app_event
from tensorpc.dock.core.common import (handle_standard_event)
from .core import MUIComponentBase, MUIComponentBaseProps
from ...core.component import UIType, Undefined, undefined
from tensorpc.core.annolib import DataclassType
from tensorpc.core.pfl.backends.MotionCanvas import View2D

_T = TypeVar("_T", bound=DataclassType)

@dataclasses.dataclass
class MotionCanvasPlayerProps(MUIComponentBaseProps):
    pflLibraryBin: Undefined | bytes = undefined
    sceneUid: Undefined | str = undefined
    autoPlay: Undefined | bool = undefined
    loop: Undefined | bool = undefined
    sceneWidth: Undefined | int = undefined
    sceneHeight: Undefined | int = undefined
    background: Undefined | str = undefined


class MotionCanvasPlayer(MUIComponentBase[MotionCanvasPlayerProps]):
    """Play a Canvas Commons scene compiled from a PFL library binary.

    ``pfl_library_bin`` is UTF-8 JSON from ``PFLLibrary.dump_to_json_dict()``.
    ``scene_uid`` is a compiled function uid or the Python function name.
    """

    def __init__(
        self,
        model_type: type[_T],
        scene_func: Callable[[View2D], Generator[Any, None, None]] | None = None,
    ) -> None:
        super().__init__(UIType.MotionCanvasPlayer, MotionCanvasPlayerProps)
        pfl_library = pfl.compile_dataclass_to_pfllibrary(model_type)
        assert pfl_library is not None
        self._pfl_library = pfl_library
        cnt = 0
        for func in self._pfl_library.all_compiled.values():
            if isinstance(func, pfl.PFLFunc) and self._is_scene_func(func):
                cnt += 1
        assert cnt > 0, "can't find any scene func in your pfl dataclass library."
        lib_binary = json.dumps(pfl_library.dump_to_json_dict()).encode("utf-8")
        self.prop(pflLibraryBin=lib_binary)
        if scene_func is not None:
            pfl_func = self._get_scene_pfl_func(scene_func)
            self._check_is_scene_func(pfl_func)
            self.prop(sceneUid=pfl_func.uid)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    async def set_scene(self, func: Callable[[View2D], Generator[Any, None, None]]):
        pfl_func = self._get_scene_pfl_func(func)
        uid = pfl_func.uid
        self._check_is_scene_func(pfl_func)
        await self.send_and_wait(self.update_event(sceneUid=uid))

    def _get_scene_pfl_func(self, func: Callable[[View2D], Generator[Any, None, None]]):
        if isinstance(func, staticmethod):
            func = func.__func__
        pfl_func = self._pfl_library.get_compiled_unit_specs(func)[0]
        return pfl_func

    def _check_is_scene_func(self, pfl_func: pfl.PFLFunc):
        assert self._is_scene_func(pfl_func), f"scene func must be function with 1 arg View2D"

    def _is_scene_func(self, pfl_func: pfl.PFLFunc):
        func_info = pfl_func.st.func_info
        assert func_info is not None  
        if len(func_info.args) != 1:
            return False
        arg_type = func_info.args[0].type.annotype
        assert arg_type is not None and arg_type.is_dataclass_type()
        if not issubclass(arg_type.origin_type, View2D):
            return False 
        return True 

