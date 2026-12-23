

from typing_extensions import Annotated, Literal, TypeAlias
from typing import (Callable, Union, Any, Optional, Coroutine)
import enum
import base64

import numpy as np
from pydantic import field_validator

import tensorpc.core.dataclass_dispatch as dataclasses
from tensorpc.core.annolib import Undefined, undefined
from tensorpc.core.datamodel import typemetas
from tensorpc.dock.core.component import (UIType, FrontendEventType)
from collections.abc import Sequence
from tensorpc.dock.core import colors
from tensorpc.dock.core.appcore import Event, EventDataType
from tensorpc.dock.core.common import handle_standard_event
from tensorpc.core.datamodel.typemetas import RangedFloat, RangedInt

from .base import ThreeContainerBase, NumberType, PivotControlsCommonProps, ThreeComponentBase, Object3dContainerBase, Vector3Type, ThreeComponentType, ContainerBaseProps

_CORO_ANY: TypeAlias = Coroutine[Any, None, None] | Any

@dataclasses.dataclass
class TransformControlsProps(ContainerBaseProps):
    enabled: bool | Undefined = undefined
    axis: str | Undefined = undefined
    mode: str | Undefined = undefined
    translationSnap: NumberType | Undefined = undefined
    rotationSnap: NumberType | Undefined = undefined
    scaleSnap: NumberType | Undefined = undefined
    space: str | Undefined = undefined
    size: NumberType | Undefined = undefined
    showX: bool | Undefined = undefined
    showY: bool | Undefined = undefined
    showZ: bool | Undefined = undefined
    object3dUid: str | Undefined = undefined


class TransformControls(ThreeComponentBase[TransformControlsProps]):

    def __init__(self) -> None:
        super().__init__(UIType.ThreeTransformControl, TransformControlsProps)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class PivotControlsProps(ContainerBaseProps, PivotControlsCommonProps):
    offset: Vector3Type | Undefined = undefined
    rotation: Vector3Type | Undefined = undefined

    matrix: list[float] | Undefined = undefined
    autoTransform: bool | Undefined = undefined


class PivotControls(ThreeContainerBase[PivotControlsProps,
                                       ThreeComponentType]):

    def __init__(self,
                 children: dict[str, ThreeComponentType] | list[ThreeComponentType] | None = None,
                 callback: Callable[[bool], _CORO_ANY] | None = None,
                 debounce: float = 100) -> None:
        if children is None:
            children = []
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}

        super().__init__(UIType.ThreePivotControl,
                         PivotControlsProps,
                         allowed_events=[FrontendEventType.Change.value],
                         _children=children)
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback,
                                        debounce=debounce)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=True,
                                           sync_state_after_change=False,
                                           is_sync=is_sync)

