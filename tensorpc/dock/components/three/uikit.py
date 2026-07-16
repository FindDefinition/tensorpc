import asyncio
from collections.abc import Sequence
import json
from typing_extensions import Annotated, Literal, TypeAlias
from typing import (Callable, Iterable, Type, TypeVar, TypedDict, Union, Any, Optional, Coroutine)
import enum
import numpy as np
from pydantic import field_validator

import tensorpc.core.dataclass_dispatch as dataclasses
from tensorpc.core.annolib import Undefined, undefined
from tensorpc.dock.core.component import (UIType, ContainerBaseProps, Component, ContainerBase, T_base_props, T_container_props, T_child, Fragment, FrontendEventType)
from .base import (PyDanticConfigForNumpy, NumberType, ThreeBasicProps,
    ValueType, ThreeComponentType, DataPortal)
from tensorpc.dock.core.appcore import Event, EventDataType
from tensorpc.dock.core.common import handle_standard_event


FlexAlignment: TypeAlias = Literal[
    'auto',
    'flex-start',
    'center',
    'flex-end',
    'stretch',
    'baseline',
    'space-between',
    'space-around'
]
FlexJustify: TypeAlias = Literal[
    'flex-start',
    'center',
    'flex-end',
    'space-between',
    'space-around',
    'space-evenly'
]
FlexDirection: TypeAlias = Literal[
    'row',
    'row-reverse',
    'column',
    'column-reverse'
]
FlexWrap: TypeAlias = Literal[
    'nowrap', 'wrap', 'wrap-reverse'
]


@dataclasses.dataclass
class UIKitFlexCoreProps:
    visibility: Literal["visible", "hidden"] | Undefined = undefined

    margin: NumberType | Undefined = undefined
    marginX: NumberType | Undefined = undefined
    marginY: NumberType | Undefined = undefined
    marginTop: NumberType | Undefined = undefined
    marginLeft: NumberType | Undefined = undefined
    marginRight: NumberType | Undefined = undefined
    marginBottom: NumberType | Undefined = undefined

    transformTranslateX: NumberType | Undefined = undefined
    transformTranslateY: NumberType | Undefined = undefined
    transformTranslateZ: NumberType | Undefined = undefined
    transformScaleX: NumberType | Undefined = undefined
    transformScaleY: NumberType | Undefined = undefined
    transformScaleZ: NumberType | Undefined = undefined
    transformRotateX: NumberType | Undefined = undefined
    transformRotateY: NumberType | Undefined = undefined
    transformRotateZ: NumberType | Undefined = undefined

    positionType: str | Undefined = undefined
    inset: ValueType | Undefined = undefined
    positionTop: ValueType | Undefined = undefined
    positionLeft: ValueType | Undefined = undefined
    positionRight: ValueType | Undefined = undefined
    positionBottom: ValueType | Undefined = undefined

    alignContent: FlexAlignment | Undefined = undefined
    alignItems: FlexAlignment | Undefined = undefined
    alignSelf: FlexAlignment | Undefined = undefined

    flexDirection: FlexDirection | Undefined = undefined
    flexWrap: FlexWrap | Undefined = undefined
    justifyContent: FlexJustify | Undefined = undefined

    flexBasis: ValueType | Undefined = undefined
    flexGrow: NumberType | Undefined = undefined
    flexShrink: NumberType | Undefined = undefined
    width: ValueType | Undefined = undefined
    height: ValueType | Undefined = undefined
    minWidth: ValueType | Undefined = undefined
    minHeight: ValueType | Undefined = undefined
    maxWidth: ValueType | Undefined = undefined
    maxHeight: ValueType | Undefined = undefined

    aspectRatio: NumberType | Undefined = undefined
    border: NumberType | Undefined = undefined
    borderX: NumberType | Undefined = undefined
    borderY: NumberType | Undefined = undefined
    borderTop: NumberType | Undefined = undefined
    borderLeft: NumberType | Undefined = undefined
    borderRight: NumberType | Undefined = undefined
    borderBottom: NumberType | Undefined = undefined
    overflow: Literal["visible", "hidden", "scroll"] | Undefined = undefined

    padding: ValueType | Undefined = undefined
    paddingX: ValueType | Undefined = undefined
    paddingY: ValueType | Undefined = undefined
    paddingTop: ValueType | Undefined = undefined
    paddingLeft: ValueType | Undefined = undefined
    paddingRight: ValueType | Undefined = undefined
    paddingBottom: ValueType | Undefined = undefined

    gap: NumberType | Undefined = undefined
    gapRow: NumberType | Undefined = undefined
    gapColumn: NumberType | Undefined = undefined


@dataclasses.dataclass
class UIKitContainerCoreProps(UIKitFlexCoreProps):
    receiveShadow: bool | Undefined = undefined
    castShadow: bool | Undefined = undefined
    depthTest: bool | Undefined = undefined
    depthWrite: bool | Undefined = undefined
    renderOrder: NumberType | Undefined = undefined
    backgroundColor: ValueType | Undefined = undefined
    backgroundOpacity: NumberType | Undefined = undefined
    panelMaterialClass: str | Undefined = undefined

    borderOpacity: NumberType | Undefined = undefined
    borderColor: ValueType | Undefined = undefined
    borderRadius: NumberType | Undefined = undefined
    borderLeftRadius: NumberType | Undefined = undefined
    borderTopRadius: NumberType | Undefined = undefined
    borderRightRadius: NumberType | Undefined = undefined
    borderBottomRadius: NumberType | Undefined = undefined
    borderTopLeftRadius: NumberType | Undefined = undefined
    borderTopRightRadius: NumberType | Undefined = undefined
    borderBottomLeftRadius: NumberType | Undefined = undefined
    borderBottomRightRadius: NumberType | Undefined = undefined
    borderBend: NumberType | Undefined = undefined
    borderWidth: NumberType | Undefined = undefined
    scrollbarWidth: NumberType | Undefined = undefined
    scrollbarColor: ValueType | Undefined = undefined

    scrollbarPanelMaterialClass: str | Undefined = undefined
    scrollbarBackgroundOpacity: NumberType | Undefined = undefined
    scrollbarBackgroundColor: ValueType | Undefined = undefined
    scrollbarBorderRadius: NumberType | Undefined = undefined
    scrollbarBorderLeftRadius: NumberType | Undefined = undefined
    scrollbarBorderTopRadius: NumberType | Undefined = undefined
    scrollbarBorderRightRadius: NumberType | Undefined = undefined
    scrollbarBorderBottomRadius: NumberType | Undefined = undefined
    scrollbarBorderTopLeftRadius: NumberType | Undefined = undefined
    scrollbarBorderTopRightRadius: NumberType | Undefined = undefined
    scrollbarBorderBottomLeftRadius: NumberType | Undefined = undefined
    scrollbarBorderBottomRightRadius: NumberType | Undefined = undefined
    zIndexOffset: NumberType | dict[str, NumberType] | Undefined = undefined



class UIKitComponentBase(Component[T_base_props, "UIKitComponentType"]):
    pass

class UIKitContainerBase(ContainerBase[T_container_props, T_child]):
    pass

UIKitComponentType: TypeAlias = "UIKitComponentBase | UIKitContainerBase | Fragment | DataPortal"

@dataclasses.dataclass
class UIKitContainerBaseProps(ContainerBaseProps):
    pass

@dataclasses.dataclass
class UIKitBaseProps(ThreeBasicProps):
    pass

T_uk_prop = TypeVar("T_uk_prop", bound=UIKitBaseProps)
T_uk_container_prop = TypeVar("T_uk_container_prop",
                              bound=UIKitContainerBaseProps)

class UIKitWithEventBase(UIKitComponentBase[T_uk_prop]):

    def __init__(
            self,
            base_type: UIType,
            prop_cls: type[T_uk_prop],
            allowed_events: Iterable[EventDataType] | None = None) -> None:
        if allowed_events is None:
            allowed_events = []

        super().__init__(base_type,
                         prop_cls,
                         allowed_events=[
                             FrontendEventType.Click.value,
                             FrontendEventType.DoubleClick.value,
                             FrontendEventType.Enter.value,
                             FrontendEventType.Leave.value,
                             FrontendEventType.Over.value,
                             FrontendEventType.Out.value,
                             FrontendEventType.Up.value,
                             FrontendEventType.Down.value,
                             FrontendEventType.ContextMenu.value,
                             FrontendEventType.Change.value,
                         ] + list(allowed_events))
        self.event_double_click = self._create_event_slot(
            FrontendEventType.DoubleClick)
        self.event_click = self._create_event_slot_noarg(FrontendEventType.Click)
        self.event_enter = self._create_event_slot(FrontendEventType.Enter)
        self.event_leave = self._create_event_slot(FrontendEventType.Leave)
        self.event_over = self._create_event_slot(FrontendEventType.Over)
        self.event_out = self._create_event_slot(FrontendEventType.Out)
        self.event_up = self._create_event_slot(FrontendEventType.Up)
        self.event_down = self._create_event_slot(FrontendEventType.Down)
        self.event_context_menu = self._create_event_slot(
            FrontendEventType.ContextMenu)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync)

class UIKitContainerWithEventBase(UIKitContainerBase[T_uk_container_prop,
                                                      T_child]):

    def __init__(
            self,
            base_type: UIType,
            prop_cls: type[T_uk_container_prop],
            children: dict[str, T_child],
            allowed_events: Iterable[EventDataType] | None = None) -> None:
        if allowed_events is None:
            allowed_events = []
        super().__init__(base_type,
                         prop_cls,
                         children,
                         allowed_events=[
                             FrontendEventType.Click.value,
                             FrontendEventType.DoubleClick.value,
                             FrontendEventType.Enter.value,
                             FrontendEventType.Leave.value,
                             FrontendEventType.Over.value,
                             FrontendEventType.Out.value,
                             FrontendEventType.Up.value,
                             FrontendEventType.Down.value,
                             FrontendEventType.ContextMenu.value,
                         ] + list(allowed_events))
        self.event_double_click = self._create_event_slot(
            FrontendEventType.DoubleClick)
        self.event_click = self._create_event_slot_noarg(FrontendEventType.Click)
        self.event_enter = self._create_event_slot(FrontendEventType.Enter)
        self.event_leave = self._create_event_slot(FrontendEventType.Leave)
        self.event_over = self._create_event_slot(FrontendEventType.Over)
        self.event_out = self._create_event_slot(FrontendEventType.Out)
        self.event_up = self._create_event_slot(FrontendEventType.Up)
        self.event_down = self._create_event_slot(FrontendEventType.Down)
        self.event_context_menu = self._create_event_slot(
            FrontendEventType.ContextMenu)

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync)


@dataclasses.dataclass
class RootProps(UIKitContainerCoreProps, UIKitContainerBaseProps):
    anchorX: NumberType | Undefined = undefined
    anchorY: NumberType | Undefined = undefined
    sizeX: NumberType | Undefined = undefined
    sizeY: NumberType | Undefined = undefined
    pixelSizeX: NumberType | Undefined = undefined

@dataclasses.dataclass
class FullscreenProps(RootProps):
    attachCamera: bool | Undefined = undefined
    distanceToCamera: NumberType | Undefined = undefined

@dataclasses.dataclass
class ContainerProps(UIKitContainerCoreProps, UIKitContainerBaseProps):
    pass

@dataclasses.dataclass
class ContentProps(ContainerProps):
    depthAlign: Literal["back", "center", "front"] | Undefined = undefined
    keepAspectRatio: bool | Undefined = undefined


class Root(UIKitContainerWithEventBase[RootProps, UIKitComponentType]):
    # TODO can/should group accept event?
    def __init__(
        self, children: dict[str, UIKitComponentType] | list[UIKitComponentType]
    ) -> None:
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.UIKitRoot, RootProps, children)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

class Container(UIKitContainerWithEventBase[ContainerProps, UIKitComponentType]):
    # TODO can/should group accept event?
    def __init__(
        self, children: dict[str, UIKitComponentType] | list[UIKitComponentType]
    ) -> None:
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.UIKitContainer, ContainerProps, children)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

class Fullscreen(UIKitContainerWithEventBase[FullscreenProps, UIKitComponentType]):
    # TODO can/should group accept event?
    def __init__(
        self, children: dict[str, UIKitComponentType] | list[UIKitComponentType]
    ) -> None:
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.UIKitFullscreen, FullscreenProps, children)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

class Content(UIKitContainerWithEventBase[ContentProps, ThreeComponentType]):
    # TODO can/should group accept event?
    def __init__(
        self, children: dict[str, ThreeComponentType] | list[ThreeComponentType]
    ) -> None:
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        for v in children.values():
            assert not isinstance(v, UIKitComponentBase), "component inside Content must be regular three component."
        super().__init__(UIType.UIKitContent, ContentProps, children)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)
