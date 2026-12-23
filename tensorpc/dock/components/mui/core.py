# Copyright 2024 Yan Yan
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import abc
import asyncio
import base64
import contextlib
from dataclasses import is_dataclass
from typing import Generic, Mapping, Sequence, cast, AsyncContextManager
import copy
from functools import partial
from typing_extensions import override

from tensorpc.autossh.core import SSHConnDesc, enter_ssh_jumped_addr
from tensorpc.core.annolib import DataclassType, is_undefined
from tensorpc.core.asyncclient import AsyncRemoteManager
from tensorpc.core.client import simple_chunk_call
import tensorpc.core.dataclass_dispatch as dataclasses
import enum
import inspect
import io
import json
import time
import uuid
from tensorpc.core.datamodel.events import DraftChangeEvent, DraftChangeEventHandler, DraftEventType
import tensorpc.core.datamodel.jmes as jmespath
from mashumaro.codecs.basic import BasicDecoder, BasicEncoder

from typing import (TYPE_CHECKING, Any, AsyncGenerator, AsyncIterable,
                    Awaitable, Callable, Coroutine, Dict, Iterable, List,
                    Optional, Set, Tuple, Type, TypeVar, Union)

import numpy as np
from PIL import Image as PILImage
from typing_extensions import Literal, TypeAlias, TypedDict, Self
from pydantic import field_validator, model_validator

from tensorpc.core.datamodel.draft import DraftASTNode, DraftBase, DraftClass, JMESPathOp, DraftUpdateOp, apply_draft_update_ops, apply_draft_update_ops_to_json, capture_draft_update, create_draft, create_draft_type_only, enter_op_process_ctx, get_draft_ast_node, insert_assign_draft_op
from tensorpc.core.tree_id import UniqueTreeId, UniqueTreeIdForComp, UniqueTreeIdForTree
from tensorpc.dock import marker
from tensorpc.dock.components.mui.event import KeyboardEvent, PointerEvent, KeyboardHoldEvent
from tensorpc.dock.coretypes import StorageType
from ....core.datamodel.typemetas import Vector3Type
from tensorpc.core.asynctools import cancel_task
from tensorpc.core.defs import FileResource, FileResourceRequest
from tensorpc.core.event_emitter.aio import AsyncIOEventEmitter
from tensorpc.core.serviceunit import AppFuncType, ObjectReloadManager, ReloadableDynamicClass, ServFunctionMeta
from tensorpc.dock.client import MasterMeta
from tensorpc.dock.core.appcore import Event, EventDataType, RemoteCompEvent, get_batch_app_event
from tensorpc.dock.core.common import (handle_standard_event)
from tensorpc.dock.core.reload import AppReloadManager
from tensorpc.core import datamodel as D
from tensorpc.dock.core.uitypes import MenuItem, IconType
from ...jsonlike import JsonLikeType, BackendOnlyProp, JsonLikeNode, as_dict_no_undefined
from ...core import colors
from ...core.component import (
    AppComponentCore, AppEvent, AppEventType, BasicProps, Component,
    ContainerBase, ContainerBaseProps, DraftOpUserData, EventHandler, EventSlot,
    EventSlotEmitter, EventSlotNoArgEmitter, SimpleEventType,
    FlowSpecialMethods, Fragment, FrontendEventType, NumberType, T_base_props,
    T_child, T_container_props, TaskLoopEvent, UIEvent, UIRunStatus, UIType,
    Undefined, ValueType, undefined, create_ignore_usr_msg, ALL_POINTER_EVENTS,
    _get_obj_def_path, MatchCase, RemoteComponentBase)
from ...core.datamodel import DataModel, DataPortal, DataSubQuery
from tensorpc.dock.constants import TENSORPC_ANYLAYOUT_FUNC_NAME
if TYPE_CHECKING:
    from ..three import Canvas

_CORO_NONE = Coroutine[None, None, None] | None
CORO_NONE = Coroutine[None, None, None] | None
CORO_ANY = Coroutine[None, None, Any] | None

_PIL_FORMAT_TO_SUFFIX = {"JPEG": "jpg", "PNG": "png"}


class Position(enum.IntEnum):
    TopLeft = 0
    TopCenter = 1
    TopRight = 2
    LeftCenter = 3
    Center = 4
    RightCenter = 5
    BottomLeft = 6
    BottomCenter = 7
    BottomRight = 8


@dataclasses.dataclass
class MUIBasicProps(BasicProps):
    pass


OverflowType: TypeAlias = Literal["visible", "hidden", "scroll", "auto"]
PointerEventsProperties: TypeAlias = Literal["auto", "none", "visiblePainted",
                                             "visibleFill", "visibleStroke",
                                             "visible", "painted", "fill",
                                             "stroke", "all", "inherit"]


@dataclasses.dataclass
class FlexComponentBaseProps(BasicProps):
    """all props must have a default value,
    manage state by your self.
    """
    display: Literal["flex", "none", "block", "inline", "grid", "table", "inline-block", "inline-flex"] | Undefined = undefined
    cursor: str | Undefined = undefined
    position: Literal["absolute", "relative", "fixed"] | Undefined = undefined
    top: ValueType | Undefined = undefined
    bottom: ValueType | Undefined = undefined
    left: ValueType | Undefined = undefined
    right: ValueType | Undefined = undefined
    zIndex: ValueType | Undefined = undefined
    textAlign: Literal["start", "end", "inherit", "left", "right", "center", "justify"] | Undefined = undefined
    flex: ValueType | Undefined = undefined
    alignSelf: Literal["auto", "flex-start", "flex-end", "center", "baseline", "stretch"] | Undefined = undefined
    flexGrow: ValueType | Undefined = undefined
    flexShrink: ValueType | Undefined = undefined
    flexBasis: ValueType | Undefined = undefined

    height: ValueType | Undefined = undefined
    width: ValueType | Undefined = undefined
    maxHeight: ValueType | Undefined = undefined
    maxWidth: ValueType | Undefined = undefined
    minHeight: ValueType | Undefined = undefined
    minWidth: ValueType | Undefined = undefined
    padding: ValueType | Undefined = undefined
    paddingTop: ValueType | Undefined = undefined
    paddingBottom: ValueType | Undefined = undefined
    paddingLeft: ValueType | Undefined = undefined
    paddingRight: ValueType | Undefined = undefined
    margin: ValueType | Undefined = undefined
    marginTop: ValueType | Undefined = undefined
    marginLeft: ValueType | Undefined = undefined
    marginRight: ValueType | Undefined = undefined
    marginBottom: ValueType | Undefined = undefined

    overflow: OverflowType | Undefined = undefined
    overflowY: OverflowType | Undefined = undefined
    overflowX: OverflowType | Undefined = undefined

    color: ValueType | Undefined = undefined
    backgroundColor: ValueType | Undefined = undefined
    fontSize: ValueType | Undefined = undefined
    fontFamily: str | Undefined = undefined
    border: str | Undefined = undefined
    borderWidth: ValueType | Undefined = undefined
    borderTop: ValueType | Undefined = undefined
    borderLeft: ValueType | Undefined = undefined
    borderRight: ValueType | Undefined = undefined
    borderBottom: ValueType | Undefined = undefined
    borderStyle: str | Undefined = undefined
    borderColor: str | Undefined = undefined
    borderRadius: ValueType | Undefined = undefined
    borderImage: str | Undefined = undefined

    outline: str | Undefined = undefined
    outlineWidth: ValueType | Undefined = undefined
    outlineStyle: str | Undefined = undefined
    outlineColor: str | Undefined = undefined
    outlineOffset: ValueType | Undefined = undefined

    animation: str | Undefined = undefined
    animationComposition: str | Undefined = undefined
    animationDelay: str | Undefined = undefined
    animationDuration: str | Undefined = undefined
    animationIterationCount: ValueType | Undefined = undefined
    animationFillMode: str | Undefined = undefined
    animationDirection: str | Undefined = undefined

    whiteSpace: Literal["normal", "pre", "nowrap", "pre-wrap", "pre-line", "break-spaces"] | Undefined = undefined
    wordBreak: Literal["normal", "break-all", "keep-all", "break-word"] | Undefined = undefined
    textOverflow: Literal["clip", "ellipsis"] | Undefined = undefined
    pointerEvents: PointerEventsProperties | Undefined = undefined
    transform: str | Undefined = undefined

    boxShadow: ValueType | Undefined = undefined


@dataclasses.dataclass
class MUIComponentBaseProps(FlexComponentBaseProps):
    pass


class MUIComponentBase(Component[T_base_props, "MUIComponentType"]):
    pass


class MUIContainerBase(ContainerBase[T_container_props, T_child]):
    pass


@dataclasses.dataclass
class FlexBoxProps(FlexComponentBaseProps):
    # element id only available in container
    elementId: str | Undefined = undefined
    alignContent: Literal["flex-start", "flex-end", "center", "space-between", "space-around", "stretch"] | Undefined = undefined
    alignItems: Literal["flex-start", "flex-end", "center", "baseline", "stretch"] | Undefined = undefined
    justifyContent: Literal["flex-start", "flex-end", "center", "space-between", "space-around", "space-evenly"] | Undefined = undefined
    flexDirection: Literal["row", "row-reverse", "column", "column-reverse"] | Undefined = undefined
    flexWrap: Literal["nowrap", "wrap", "wrap-reverse"] | Undefined = undefined
    flexFlow: str | Undefined = undefined
    gap: ValueType | Undefined = undefined
    className: str | Undefined = undefined


# we can't let mui use three component.
@dataclasses.dataclass
class MUIFlexBoxProps(FlexBoxProps, ContainerBaseProps):
    pass


@dataclasses.dataclass
class MUIFlexBoxWithDndProps(MUIFlexBoxProps):
    draggable: bool | Undefined = undefined
    droppable: bool | Undefined = undefined
    allowedDndTypes: list[str] | Undefined = undefined
    sxOverDrop: dict[str, Any] | Undefined = undefined
    allowFile: bool | Undefined = undefined
    dragType: str | Undefined = undefined
    dragData: dict[str, Any] | Undefined = undefined
    dragInChild: bool | Undefined = undefined
    takeDragRef: bool | Undefined = undefined

    @field_validator('sxOverDrop')
    def sx_over_drop_validator(cls, v: dict[str, Any] | Undefined):
        if isinstance(v, Undefined):
            return v
        # avoid nested check
        if "sxOverDrop" in v:
            v.pop("sxOverDrop")
        # validate sx over drop
        MUIFlexBoxWithDndProps(**v)
        return v


_TypographyVarient: TypeAlias = Literal['body1', 'body2', 'button', 'caption',
                                        'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
                                        'inherit', 'overline', 'subtitle1',
                                        'subtitle2']

_StdColor: TypeAlias = Literal['inherit', 'default', 'primary', 'secondary',
                               'error', 'info', 'success', 'warning']

StdColorNoDefault: TypeAlias = Literal['inherit', 'primary', 'secondary',
                                        'error', 'info', 'success', 'warning']
_IconColorNoDefault: TypeAlias = Literal['primary', 'secondary', 'error',
                                         'info', 'success', 'warning',
                                         "action", "disabled"]

MUIComponentType: TypeAlias = MUIComponentBase | MUIContainerBase | Fragment | MatchCase | RemoteComponentBase | DataModel | DataSubQuery | DataPortal

LayoutType: TypeAlias = Sequence[MUIComponentType] | Mapping[str, MUIComponentType]


def layout_unify(layout: LayoutType):
    if isinstance(layout, list):
        layout = {str(i): v for i, v in enumerate(layout)}
    return layout


@dataclasses.dataclass
class ImageProps(MUIComponentBaseProps):
    image: Undefined | str | bytes = undefined
    alt: str = ""
    enableZoom: bool | Undefined = undefined


class Image(MUIComponentBase[ImageProps]):

    def __init__(self) -> None:
        super().__init__(UIType.Image,
                         ImageProps,
                         allowed_events=ALL_POINTER_EVENTS)
        # self.image_str: bytes = b""
        self.event_click = self._create_event_slot_noarg(
            FrontendEventType.Click)
        self.event_double_click = self._create_event_slot_noarg(
            FrontendEventType.DoubleClick)
        self.event_pointer_enter = self._create_event_slot(
            FrontendEventType.Enter)
        self.event_pointer_leave = self._create_event_slot(
            FrontendEventType.Leave)
        self.event_pointer_down = self._create_event_slot(
            FrontendEventType.Down)
        self.event_pointer_up = self._create_event_slot(FrontendEventType.Up)
        self.event_pointer_move = self._create_event_slot(
            FrontendEventType.Move)
        self.event_pointer_over = self._create_event_slot(
            FrontendEventType.Over)
        self.event_pointer_out = self._create_event_slot(FrontendEventType.Out)
        self.event_pointer_context_menu = self._create_event_slot(
            FrontendEventType.ContextMenu)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["image"] = self.props.image
        return res

    @staticmethod
    def encode_image_bytes(img: np.ndarray, format: str = "JPEG"):
        pil_img = PILImage.fromarray(img)
        buffered = io.BytesIO()
        pil_img.save(buffered, format=format)
        b64_bytes = base64.b64encode(buffered.getvalue())
        suffix = _PIL_FORMAT_TO_SUFFIX[format]
        return b"data:image/" + suffix.encode(
            "utf-8") + b";base64," + b64_bytes

    @staticmethod
    def encode_image_string(img: np.ndarray, format: str = "JPEG"):
        pil_img = PILImage.fromarray(img)
        buffered = io.BytesIO()
        pil_img.save(buffered, format=format)
        b64_bytes = base64.b64encode(buffered.getvalue()).decode("utf-8")
        suffix = _PIL_FORMAT_TO_SUFFIX[format]
        return "data:image/" + suffix + ";base64," + b64_bytes

    async def show(self,
                   image: np.ndarray,
                   format: str = "JPEG",
                   set_size: bool = False):
        encoded = self.encode_image_bytes(image, format)
        self.props.image = encoded
        # self.image_str = encoded
        if set_size:
            ev = self.update_event(image=encoded,
                                   width=image.shape[1],
                                   height=image.shape[0])
        else:
            ev = self.update_event(image=encoded)
        await self.put_app_event(ev)

    async def show_raw(self, image_bytes: bytes, suffix: str):
        await self.put_app_event(self.show_raw_event(image_bytes, suffix))

    async def clear(self):
        await self.put_app_event(self.update_event(image=undefined))

    def show_raw_event(self, image_bytes: bytes, suffix: str):
        raw = b'data:image/' + suffix.encode(
            "utf-8") + b';base64,' + base64.b64encode(image_bytes)
        # self.image_str = raw
        self.props.image = raw
        return self.update_event(image=raw)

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


_SEVERITY_TYPES: TypeAlias = Literal["error", "warning", "success", "info"]


@dataclasses.dataclass
class AlertProps(MUIComponentBaseProps):
    value: str = ""
    severity: _SEVERITY_TYPES = "info"
    title: str | Undefined = undefined
    muiColor: _SEVERITY_TYPES | Undefined = undefined
    variant: Literal["filled", "outlined", "standard"] | Undefined = undefined


class Alert(MUIComponentBase[AlertProps]):

    def __init__(self,
                 value: str,
                 severity: _SEVERITY_TYPES,
                 title: str = "") -> None:
        super().__init__(UIType.Alert, AlertProps)
        self.props.value = value
        self.props.severity = severity
        self.props.title = title

    async def write(self, content: str):
        self.props.value = content
        await self.put_app_event(self.update_event(value=content))

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    @property
    def value(self):
        return self.props.value


@dataclasses.dataclass
class DividerProps(MUIComponentBaseProps):
    orientation: Literal["horizontal", "vertical"] | Undefined = undefined


class Divider(MUIComponentBase[DividerProps]):

    def __init__(
        self,
        orientation: Literal["horizontal"] | Literal["vertical"] = "horizontal"
    ) -> None:
        super().__init__(UIType.Divider, DividerProps)
        self.props.orientation = orientation
        assert orientation == "horizontal" or orientation == "vertical"

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


class HDivider(Divider):

    def __init__(self) -> None:
        super().__init__("horizontal")


class VDivider(Divider):

    def __init__(self) -> None:
        super().__init__("vertical")


_BtnGroupColor: TypeAlias = Literal['inherit', 'primary', 'secondary', 'error',
                                    'info', 'success', 'warning']
_TooltipPlacement: TypeAlias = Literal['top', 'right', 'left', 'bottom',
                                       'bottom-end', 'bottom-start',
                                       'left-end', 'left-start', 'right-end',
                                       'right-start', 'top-end', 'top-start']


@dataclasses.dataclass
class ButtonProps(MUIComponentBaseProps):
    name: str = ""
    muiColor: _BtnGroupColor | Undefined = undefined
    disabled: bool | Undefined = undefined
    fullWidth: bool | Undefined = undefined
    size: Literal["small", "medium", "large"] | Undefined = undefined
    variant: Literal["contained", "outlined", "text"] | Undefined = undefined
    loading: Undefined | bool = undefined
    loadingIndicator: Undefined | str = undefined
    href: str | Undefined = undefined
    target: str | Undefined = undefined


class Button(MUIComponentBase[ButtonProps]):

    def __init__(self,
                 name: str,
                 callback: Callable[[], _CORO_NONE] | None = None) -> None:
        super().__init__(UIType.Button, ButtonProps,
                         [FrontendEventType.Click.value])
        self.props.name = name
        if callback is not None:
            self.register_event_handler(FrontendEventType.Click.value,
                                        callback,
                                        simple_event=True)
        self.event_click = self._create_event_slot_noarg(
            FrontendEventType.Click)

    async def headless_click(self):
        return await self.put_loopback_ui_event(
            (FrontendEventType.Click.value, None))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=True,
                                           is_sync=is_sync,
                                           change_status=True)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class TooltipBaseProps:
    tooltipMultiline: Undefined | bool = undefined
    tooltipPlacement: _TooltipPlacement | Undefined = undefined
    tooltipEnterDelay: Undefined | NumberType = undefined
    tooltipEnterNextDelay: Undefined | NumberType = undefined
    tooltipLeaveDelay: Undefined | NumberType = undefined


@dataclasses.dataclass
class IconBaseProps:
    icon: IconType | str = IconType.RestartAlt
    iconSize: Literal["small", "medium", "large", "inherit"] | Undefined = undefined
    iconFontSize: ValueType | Undefined = undefined
    color: str | Undefined = undefined
    @field_validator('icon')
    def svg_validator(cls, v):
        if isinstance(v, Undefined):
            return v
        if isinstance(v, int):
            return v
        # if not v.startswith('data:image/svg+xml;base64'):
        #     raise ValueError(
        #         'you must use mui.IconButton.encode_svg to encode svg string')
        return v

@dataclasses.dataclass
class IconOptionalBaseProps:
    icon: IconType | str | Undefined = undefined
    iconSize: Literal["small", "medium", "large", "inherit"] | Undefined = undefined
    iconFontSize: ValueType | Undefined = undefined
    color: str | Undefined = undefined

    @field_validator('icon')
    def svg_validator(cls, v):
        if isinstance(v, Undefined):
            return v
        if isinstance(v, int):
            return v
        # if not v.startswith('data:image/svg+xml;base64'):
        #     raise ValueError(
        #         'you must use mui.IconButton.encode_svg to encode svg string')
        return v

@dataclasses.dataclass
class IconProps(BasicProps, IconOptionalBaseProps, TooltipBaseProps):
    show: bool | Undefined = undefined
    takeDragRef: Undefined | bool = undefined
    tooltip: str | Undefined = undefined
    muiColor: _IconColorNoDefault | Undefined = undefined


class Icon(MUIComponentBase[IconProps]):

    def __init__(self, icon: IconType | str | Undefined = undefined) -> None:
        super().__init__(UIType.Icon, IconProps)
        if isinstance(icon, IconType):
            self.prop(icon=icon)
        elif not isinstance(icon, Undefined):
            self.prop(icon=self.encode_svg(icon))

    @staticmethod
    def encode_svg(svg: str) -> str:
        # we don't use img to show svg for now
        return svg
        base64_bytes = base64.b64encode(svg.strip().encode('utf-8'))
        base64_string = base64_bytes.decode('utf-8')
        return f"data:image/svg+xml;base64,{base64_string}"

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class IconButtonBaseProps(IconBaseProps, TooltipBaseProps):
    """For internal use only, e.g. iconbutton in other components"""
    muiColor: _BtnGroupColor | Undefined = undefined
    disabled: bool | Undefined = undefined
    size: Literal["small", "medium", "large"] | Undefined = undefined
    edge: Literal["start", "end"] | Undefined = undefined
    tooltip: str | Undefined = undefined
    # if defined, will show a confirm dialog before executing the callback
    confirmMessage: str | Undefined = undefined
    confirmTitle: str | Undefined = undefined
    # unique key in button list.
    name: str | Undefined = undefined


@dataclasses.dataclass
class IconButtonProps(MUIComponentBaseProps, IconBaseProps, TooltipBaseProps):

    muiColor: _BtnGroupColor | Undefined = undefined
    disabled: bool | Undefined = undefined
    size: Literal["small", "medium", "large"] | Undefined = undefined
    edge: Literal["start", "end"] | Undefined = undefined

    tooltip: str | Undefined = undefined
    progressColor: _BtnGroupColor | Undefined = undefined
    progressSize: NumberType | Undefined = undefined
    # if defined, will show a confirm dialog before executing the callback
    confirmMessage: str | Undefined = undefined
    confirmTitle: str | Undefined = undefined
    href: str | Undefined = undefined
    target: str | Undefined = undefined


class IconButton(MUIComponentBase[IconButtonProps]):

    def __init__(self,
                 icon: str | IconType,
                 callback: Callable[[], _CORO_NONE] | None = None) -> None:
        super().__init__(UIType.IconButton, IconButtonProps,
                         [FrontendEventType.Click.value])
        if isinstance(icon, IconType):
            self.props.icon = icon
        else:
            self.prop(icon=self.encode_svg(icon))
        if callback is not None:
            self.register_event_handler(FrontendEventType.Click.value,
                                        callback,
                                        simple_event=True)
        self.event_click = self._create_event_slot_noarg(
            FrontendEventType.Click)

    @staticmethod
    def encode_svg(svg: str) -> str:
        return Icon.encode_svg(svg)

    async def headless_click(self):
        return await self.put_loopback_ui_event(
            (FrontendEventType.Click.value, None))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=True,
                                           is_sync=is_sync,
                                           change_status=True)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class ListItemIconProps(MUIComponentBaseProps):
    icon: int | str = 0
    iconSize: Literal["small", "medium", "large", "inherit"] | Undefined = undefined
    iconFontSize: ValueType | Undefined = undefined


class ListItemIcon(MUIComponentBase[ListItemIconProps]):

    def __init__(self, icon: IconType | str) -> None:
        super().__init__(UIType.ListItemIcon, ListItemIconProps)
        if isinstance(icon, IconType):
            self.props.icon = icon
        else:
            self.prop(icon=Icon.encode_svg(icon))

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class DialogProps(MUIFlexBoxProps):
    open: bool = False
    title: str | Undefined = undefined
    fullScreen: bool | Undefined = undefined
    fullWidth: bool | Undefined = undefined
    dialogMaxWidth: Literal['xs', 'sm', "md", "lg", "xl", False] | Undefined = undefined
    scroll: Literal["body", "paper"] | Undefined = undefined
    includeFormControl: bool | Undefined = undefined
    cancelLabel: str | Undefined = undefined
    okLabel: str | Undefined = undefined
    userData: Any | Undefined = undefined
    dividers: bool | Undefined = undefined


@dataclasses.dataclass
class DialogCloseEvent:
    ok: bool
    userData: Any | Undefined = undefined


class Dialog(MUIContainerBase[DialogProps, MUIComponentType]):

    def __init__(
        self,
        children: LayoutType,
        callback: Callable[[DialogCloseEvent], _CORO_NONE] | None = None
    ) -> None:
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}

        super().__init__(UIType.Dialog,
                         DialogProps,
                         _children=children,
                         allowed_events=[FrontendEventType.ModalClose.value])

        self.event_modal_close = self._create_event_slot(
            FrontendEventType.ModalClose,
            converter=lambda x: DialogCloseEvent(**x))

        if callback is not None:
            self.event_modal_close.on(callback)

    async def set_open(self, open: bool, user_data: Any = None):
        await self.send_and_wait(
            self.update_event(open=open) if user_data is
            None else self.update_event(open=open, userData=user_data))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=True,
                                           is_sync=is_sync)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["open"] = self.props.open
        return res

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    def state_change_callback(
            self,
            value: bool,
            type: ValueType = FrontendEventType.ModalClose.value):
        # this only triggered when dialog closed, so we always set
        # open to false.
        self.props.open = False


@dataclasses.dataclass
class DrawerProps(MUIFlexBoxProps):
    open: bool = False
    anchor: Literal["left", "top", "right", "bottom"] | Undefined = undefined
    variant: Literal["permanent", "persistent", "temporary"] | Undefined = undefined
    keepMounted: bool | Undefined = undefined
    containerId: str | Undefined = undefined


class Drawer(MUIContainerBase[DrawerProps, MUIComponentType]):

    def __init__(
            self,
            children: LayoutType,
            callback: Callable[[bool], _CORO_NONE] | None = None) -> None:
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}

        super().__init__(UIType.Drawer,
                         DrawerProps,
                         _children=children,
                         allowed_events=[FrontendEventType.ModalClose.value])
        if callback is not None:
            self.register_event_handler(FrontendEventType.ModalClose.value,
                                        callback)

    async def set_open(self, open: bool):
        await self.send_and_wait(self.update_event(open=open))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=True,
                                           is_sync=is_sync)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["open"] = self.props.open
        return res

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    def state_change_callback(
            self,
            value: bool,
            type: ValueType = FrontendEventType.ModalClose.value):
        # this only triggered when dialog closed, so we always set
        # open to false.
        self.props.open = False


@dataclasses.dataclass
class ButtonGroupProps(MUIFlexBoxProps):
    orientation: Literal["horizontal", "vertical"] | Undefined = undefined
    muiColor: _BtnGroupColor | Undefined = undefined
    disabled: bool | Undefined = undefined
    fullWidth: bool | Undefined = undefined
    size: Literal["small", "medium", "large"] | Undefined = undefined
    variant: Literal["contained", "outlined", "text"] | Undefined = undefined


class ButtonGroup(MUIContainerBase[ButtonGroupProps, Button]):

    def __init__(self, children: list[Button] | dict[str, Button]) -> None:
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.ButtonGroup, ButtonGroupProps, children)
        for v in children.values():
            assert isinstance(v, Button), "all childs must be button"

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class ToggleButtonProps(MUIComponentBaseProps, IconBaseProps):
    # unused, but react component requires it.
    # TODO remove this.
    value: ValueType = ""
    name: str = ""
    selected: bool = False
    tooltip: str | Undefined = undefined
    tooltipPlacement: _TooltipPlacement | Undefined = undefined
    muiColor: _BtnGroupColor | Undefined = undefined
    disabled: bool | Undefined = undefined
    fullWidth: bool | Undefined = undefined
    size: Literal["small", "medium", "large"] | Undefined = undefined


class ToggleButton(MUIComponentBase[ToggleButtonProps]):

    def __init__(self,
                 *,
                 name: str = "",
                 icon: IconType | str | Undefined = undefined,
                 callback: Callable[[bool], _CORO_NONE] | None = None,
                 init_value: bool = False) -> None:
        super().__init__(UIType.ToggleButton,
                         ToggleButtonProps,
                         allowed_events=[FrontendEventType.Change.value])
        if isinstance(icon, Undefined):
            assert name != "", "if icon not provided, you must provide a valid name"
        elif isinstance(icon, IconType):
            self.props.icon = icon
        else:
            self.props.icon = Icon.encode_svg(icon)
        self.props.name = name
        self.props.selected = init_value
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    @property
    def value(self):
        return self.props.selected

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["selected"] = self.props.selected
        return res

    def state_change_callback(
            self,
            value: bool,
            type: ValueType = FrontendEventType.Change.value):
        self.props.selected = value

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def checked(self):
        return self.props.selected is True

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    def bind_draft_change(self, draft: Any):
        # TODO validate type
        assert isinstance(draft, DraftBase)
        return self._bind_field_with_change_event("selected", draft)


@dataclasses.dataclass
class GroupToggleButtonDef:
    value: ValueType
    name: str = ""
    icon: IconType | str | Undefined = undefined
    disabled: bool | Undefined = undefined


@dataclasses.dataclass
class ToggleButtonGroupProps(MUIFlexBoxProps):
    buttons: list["GroupToggleButtonDef"] = dataclasses.field(
        default_factory=list)
    value: ValueType | list[ValueType] | None = None
    orientation: Literal["horizontal", "vertical"] | Undefined = undefined
    muiColor: _BtnGroupColor | Undefined = undefined
    disabled: bool | Undefined = undefined
    fullWidth: bool | Undefined = undefined
    exclusive: bool | Undefined = undefined
    size: Literal["small", "medium", "large"] | Undefined = undefined
    nameOrIcons: list[tuple[bool, ValueType]] = dataclasses.field(
        default_factory=list)
    iconSize: Literal["small", "medium", "large"] | Undefined = undefined
    iconFontSize: ValueType | Undefined = undefined
    enforceValueSet: bool | Undefined = undefined


class ToggleButtonGroup(MUIComponentBase[ToggleButtonGroupProps]):

    def __init__(
            self,
            button_defs: list[GroupToggleButtonDef],
            exclusive: bool = True,
            callback: Callable[[ValueType | list[ValueType] | None], _CORO_NONE] | None = None,
            value: ValueType | list[ValueType] | None = None) -> None:
        super().__init__(UIType.ToggleButtonGroup,
                         ToggleButtonGroupProps,
                         allowed_events=[FrontendEventType.Change.value])
        values: list[ValueType] = []
        values_set: set[ValueType] = set()
        for v in button_defs:
            assert isinstance(v, GroupToggleButtonDef
                              ), "all childs must be GroupToggleButtonDef"
            values_set.add(v.value)
            values.append(v.value)
        assert len(values_set) == len(values), "values must be unique"
        self.props.value = value
        self.props.exclusive = exclusive
        self.props.buttons = button_defs

        self.callback = callback
        if not exclusive:
            if value is not None:
                assert isinstance(
                    value, list), "if not exclusive, value must be a list"
        else:
            if value is not None:
                assert not isinstance(
                    value, list), "if exclusive, value must not be a list"

        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    @property
    def value(self):
        return self.props.value

    async def update_items(self,
                           btns: list[GroupToggleButtonDef],
                           value: ValueType | list[ValueType] | None = None):
        values = []
        values_set: set[ValueType] = set()
        for v in btns:
            assert isinstance(v, GroupToggleButtonDef
                              ), "all childs must be GroupToggleButtonDef"
            values_set.add(v.value)
            values.append(v.value)
        assert len(values_set) == len(values), "values must be unique"
        if value is None:
            assert self.props.value in values
            value = self.props.value
        else:
            assert value in values
        await self.send_and_wait(self.update_event(value=value, buttons=btns))

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    async def set_value(self, value: ValueType | list[ValueType] | None):
        await self.send_and_wait(self.update_event(value=value))

    def state_change_callback(
            self,
            value: ValueType | list[ValueType],
            type: ValueType = FrontendEventType.Change.value):
        self.props.value = value

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    def bind_draft_change(self, draft: Any | list[Any]):
        if self.props.exclusive == True:
            assert isinstance(draft, DraftBase)
            assert not isinstance(self.value,
                                Undefined), "must be controlled component"
            return self._bind_field_with_change_event("value", draft)
        else:
            raise NotImplementedError
            # assert isinstance(draft, list)
            # assert len(draft) == len(
            #     self.props.buttons), "draft must have same length as buttons"
            # return self._bind_field_with_change_event("value", D.create_array(*draft))

@dataclasses.dataclass
class AccordionDetailsProps(MUIFlexBoxProps):
    pass


@dataclasses.dataclass
class AccordionSummaryProps(MUIFlexBoxProps):
    pass


class AccordionDetails(MUIContainerBase[AccordionDetailsProps,
                                        MUIComponentType]):

    def __init__(self, children: LayoutType) -> None:
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.AccordionDetail, AccordionDetailsProps,
                         children)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)


class AccordionSummary(MUIContainerBase[AccordionSummaryProps,
                                        MUIComponentType]):

    def __init__(self, children: LayoutType) -> None:
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.AccordionSummary, AccordionSummaryProps,
                         children)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)


@dataclasses.dataclass
class AccordionProps(MUIFlexBoxProps):
    disabled: Undefined | bool = undefined
    expanded: bool = False
    square: Undefined | bool = undefined
    disableGutters: Undefined | bool = undefined


class Accordion(MUIContainerBase[AccordionProps, AccordionDetails | AccordionSummary]):

    def __init__(self,
                 summary: AccordionSummary,
                 details: AccordionDetails | None = None) -> None:
        children: dict[str, AccordionDetails | AccordionSummary] = {
            "summary": summary
        }
        if details is not None:
            children["details"] = details
        for v in children.values():
            assert isinstance(
                v, (AccordionSummary,
                    AccordionDetails)), "all childs must be summary or detail"
        super().__init__(UIType.Accordion, AccordionProps, children)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["expanded"] = self.props.expanded
        return res

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    def state_change_callback(
            self,
            value: bool,
            type: ValueType = FrontendEventType.Change.value):
        self.props.expanded = value

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class ListItemButtonProps(MUIFlexBoxProps):
    alignItems: Undefined | Literal["center", "flex-start"] = undefined
    dense: Undefined | bool = undefined
    disabled: Undefined | bool = undefined
    disableGutters: Undefined | bool = undefined
    divider: Undefined | bool = undefined
    autoFocus: Undefined | bool = undefined
    selected: Undefined | bool = undefined


class ListItemButton(MUIContainerBase[ListItemButtonProps, MUIComponentType]):

    def __init__(self,
                 children: LayoutType,
                 callback: Callable[[], _CORO_NONE] | None = None) -> None:
        if children is not None and isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}

        super().__init__(UIType.ListItemButton,
                         ListItemButtonProps,
                         children,
                         allowed_events=[FrontendEventType.Click.value])
        if callback is not None:
            self.register_event_handler(FrontendEventType.Click.value,
                                        callback)
        self.event_click = self._create_event_slot_noarg(
            FrontendEventType.Click)

    async def headless_click(self):
        return await self.put_loopback_ui_event(
            (FrontendEventType.Click.value, None))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=False,
                                           is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class MUIFlexBoxWithDndPropsAnimated(MUIFlexBoxWithDndProps):
    animatedProps: dict[str, Any] | Undefined = undefined
    # when duration is 0, disable loop. can be used to implement
    # frequency animation.
    animatedDuration: NumberType | Undefined = undefined


class FlexBox(MUIContainerBase[MUIFlexBoxWithDndPropsAnimated, MUIComponentType]):

    def __init__(self,
                 children: LayoutType | None = None,
                 base_type: UIType = UIType.FlexBox,
                 uid: UniqueTreeIdForComp | None = None,
                 app_comp_core: AppComponentCore | None = None,
                 wrapped_obj: Any | None = None) -> None:
        if children is not None and isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(base_type,
                         MUIFlexBoxWithDndPropsAnimated,
                         children,
                         uid=uid,
                         app_comp_core=app_comp_core,
                         allowed_events=[
                             FrontendEventType.Drop.value,
                             FrontendEventType.DragCollect.value,
                             FrontendEventType.FileDrop.value,
                             FrontendEventType.KeyHold.value,
                             FrontendEventType.KeyDown.value,
                             FrontendEventType.KeyUp.value,
                             FrontendEventType.PointerLockReleased.value,
                         ] + list(ALL_POINTER_EVENTS))
        self._wrapped_obj = wrapped_obj
        self.event_drop = self._create_event_slot(FrontendEventType.Drop)
        self.event_click = self._create_event_slot_noarg(
            FrontendEventType.Click)
        self.event_double_click = self._create_event_slot(
            FrontendEventType.DoubleClick)
        self.event_pointer_enter = self._create_event_slot(
            FrontendEventType.Enter, lambda x: PointerEvent(**x))
        self.event_pointer_leave = self._create_event_slot(
            FrontendEventType.Leave, lambda x: PointerEvent(**x))
        self.event_pointer_down = self._create_event_slot(
            FrontendEventType.Down, lambda x: PointerEvent(**x))
        self.event_pointer_up = self._create_event_slot(
            FrontendEventType.Up, lambda x: PointerEvent(**x))
        self.event_pointer_move = self._create_event_slot(
            FrontendEventType.Move, lambda x: PointerEvent(**x))
        self.event_pointer_over = self._create_event_slot(
            FrontendEventType.Over, lambda x: PointerEvent(**x))
        self.event_pointer_out = self._create_event_slot(
            FrontendEventType.Out, lambda x: PointerEvent(**x))
        self.event_pointer_context_menu = self._create_event_slot(
            FrontendEventType.ContextMenu)
        self.event_drag_collect = self._create_event_slot(
            FrontendEventType.DragCollect)
        self.event_keyboard_hold = self._create_event_slot(
            FrontendEventType.KeyHold, lambda x: KeyboardHoldEvent(**x))
        self.event_keydown = self._create_event_slot(
            FrontendEventType.KeyDown, lambda x: KeyboardEvent(**x))
        self.event_keyup = self._create_event_slot(
            FrontendEventType.KeyUp, lambda x: KeyboardEvent(**x))
        self.event_pointer_lock_released = self._create_event_slot_noarg(
            FrontendEventType.PointerLockReleased)

    def as_drag_handle(self):
        self.props.takeDragRef = True
        return self

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    def get_wrapped_obj(self):
        return self._wrapped_obj

    def set_wrapped_obj(self, wrapped_obj: Any):
        self._wrapped_obj = wrapped_obj
        self._flow_comp_def_path = _get_obj_def_path(wrapped_obj)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    def get_special_methods(self, reload_mgr: AppReloadManager):
        user_obj = self._get_user_object()
        metas = reload_mgr.query_type_method_meta(type(user_obj),
                                                  no_code=True,
                                                  include_base=True)
        if type(user_obj) is not type(self):
            self_metas = reload_mgr.query_type_method_meta(type(self),
                                                           no_code=True,
                                                           include_base=True)
            res = FlowSpecialMethods(self_metas)
            res.bind(self)
            user_res = FlowSpecialMethods(metas)
            user_res.bind(user_obj)
            res.override_special_methods(user_res)
        else:
            res = FlowSpecialMethods(metas)
            res.bind(user_obj)
        return res

    def _get_user_object(self):
        if self._wrapped_obj is not None:
            return self._wrapped_obj
        return self

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=False,
                                           is_sync=is_sync)

    async def request_pointer_lock(self, unadjusted_movement: bool | None = None):
        """Request pointer lock for this component.
        see https://developer.mozilla.org/en-US/docs/Web/API/Pointer_Lock_API
        """
        msg = {
            "type": 0,
        }
        if unadjusted_movement is not None:
            msg["unadjustedMovement"] = unadjusted_movement
        return await self.send_and_wait(self.create_comp_event(msg))

    async def exit_pointer_lock(self):
        return await self.send_and_wait(self.create_comp_event({
            "type": 1,
        }))

class RemoteBoxGrpc(RemoteComponentBase[MUIFlexBoxProps, MUIComponentType]):

    def __init__(self, url: str, port: int, key: str, fail_callback: Callable[[], Coroutine[None, None, Any]] | None = None,
                 enable_fallback_layout: bool = True, relay_urls: list[str] | None = None,
                 fastrpc_timeout: int = 5,
                 ssh_jumps: list[SSHConnDesc] | None = None) -> None:
        super().__init__(url, port, key, UIType.FlexBox, MUIFlexBoxProps, fail_callback, enable_fallback_layout,
            fastrpc_timeout=fastrpc_timeout)
        self._robj: AsyncRemoteManager | None = None
        self._relay_urls = relay_urls
        self._ssh_jumps = ssh_jumps


    def _get_addr(self):
        return f"{self._url}:{self._port}"

    async def setup_remote_object(self):
        self._robj = AsyncRemoteManager(self._get_addr())
        await self._robj.wait_for_channel_ready(4)

    async def shutdown_remote_object(self):
        if self._robj is not None:
            await self._robj.close(close_channel=True)
            self._robj = None

    @contextlib.asynccontextmanager
    async def enter_remote_object_ctx(self) -> AsyncGenerator[None, None]:
        async with enter_ssh_jumped_addr(self._get_addr(), self._ssh_jumps) as (addr, _):
            async with AsyncRemoteManager(addr) as robj:
                try:
                    await robj.wait_for_channel_ready(4)
                    self._robj = robj
                    yield
                finally:
                    if self._robj is not None:
                        await self._robj.close(close_channel=True)
                        self._robj = None

    async def health_check(self, timeout: int | None = None):
        assert self._robj is not None
        await self._robj.health_check(timeout=timeout)

    async def remote_call(self, service_key: str, timeout: int | None, /,
                          *args, **kwargs):
        assert self._robj is not None
        return await self._robj.chunked_remote_call(service_key,
                                                    *args,
                                                    rpc_timeout=timeout,
                                                    rpc_relay_urls=self._relay_urls,
                                                    **kwargs)

    def remote_call_sync(self, service_key: str, timeout: int | None, *args,
                         **kwargs):
        return simple_chunk_call(self._get_addr(),
                                 service_key,
                                 *args,
                                 rpc_timeout=timeout,
                                 rpc_relay_urls=self._relay_urls,
                                 **kwargs)

    async def remote_generator(self, service_key: str, timeout: int | None,
                               /, *args,
                               **kwargs) -> AsyncGenerator[Any, None]:
        assert self._robj is not None
        async for x in self._robj.chunked_remote_generator(service_key,
                                                   *args,
                                                   rpc_timeout=timeout,
                                                   rpc_relay_urls=self._relay_urls,
                                                   **kwargs):
            yield x

    async def set_fallback_layout(self):
        await self.set_new_layout([
            VBox([
                IconButton(IconType.LinkOff, self._reconnect_to_remote_comp).prop(size="small", muiColor="error", tooltip="Reconnect to remote component"),
            ]).prop(padding="5px"),
        ])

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
                                           sync_status_first=False,
                                           is_sync=is_sync)


class DragHandleFlexBox(FlexBox):

    def __init__(
        self,
        children: LayoutType | None = None,
    ) -> None:
        if children is not None and isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(children)


@dataclasses.dataclass
class MUIListProps(MUIFlexBoxProps):
    subheader: str = ""
    disablePadding: Undefined | bool = undefined
    dense: Undefined | bool = undefined


class MUIList(MUIContainerBase[MUIListProps, MUIComponentType]):

    def __init__(self,
                 children: LayoutType | None = None,
                 subheader: str = "") -> None:
        if children is not None and isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.MUIList, MUIListProps, _children=children)
        self.props.subheader = subheader

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


def VBox(layout: LayoutType, wrap: bool = False):
    res = FlexBox(children=layout)
    res.prop(flexFlow="column wrap" if wrap else "column nowrap")
    return res


def HBox(layout: LayoutType, wrap: bool = False):
    res = FlexBox(children=layout)
    res.prop(flexFlow="row wrap" if wrap else "row nowrap")
    return res


def Box(layout: LayoutType):
    return FlexBox(children=layout)


def VList(layout: LayoutType, subheader: str = ""):
    return MUIList(subheader=subheader, children=layout)


@dataclasses.dataclass
class RadioGroupProps(MUIComponentBaseProps):
    names: list[str] = dataclasses.field(default_factory=list)
    row: Undefined | bool = undefined
    value: str = ""


class RadioGroup(MUIComponentBase[RadioGroupProps]):

    def __init__(
        self,
        names: list[str],
        callback: Callable[[str], Coroutine[None, None, None]] | None = None,
        row: bool = True,
    ) -> None:
        super().__init__(UIType.RadioGroup, RadioGroupProps,
                         [FrontendEventType.Change.value])
        self.props.names = names
        self.callback = callback
        self.props.row = row
        self.props.value = names[0]
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    def state_change_callback(
            self,
            value: str,
            type: ValueType = FrontendEventType.Change.value):
        self.props.value = value

    def validate_props(self, props: dict[str, Any]):
        if "names" in props:
            return props["names"] == self.props.names
        return False

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    async def update_value(self, value: Any):
        assert value in self.props.names
        await self.put_app_event(self.create_update_event({"value": value}))
        self.props.value = value

    async def headless_click(self, index: int):
        return await self.put_loopback_ui_event(
            (FrontendEventType.Change.value, self.props.names[index]))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    @property
    def value(self):
        return self.props.value


_HTMLInputType: TypeAlias = Literal["button", "checkbox", "color", "date",
                                    "datetime-local", "email", "file",
                                    "hidden", "image", "month", "number",
                                    "password", "radio", "range", 'reset',
                                    "search", "submit", "tel", "text", "time",
                                    "url", "week"]


@dataclasses.dataclass
class InputBaseProps(MUIComponentBaseProps):
    multiline: bool | Undefined = undefined
    value: Undefined | str = undefined
    defaultValue: Undefined | str = undefined
    disabled: bool | Undefined = undefined
    error: bool | Undefined = undefined
    fullWidth: bool | Undefined = undefined
    rows: NumberType | str | Undefined = undefined
    type: Undefined | _HTMLInputType = undefined
    debounce: Undefined | NumberType = undefined
    required: Undefined | bool = undefined
    # change a prop in another component according to the value change of this component
    # without send event to backend. e.g. filter a list or data grid
    # format: (component, prop_name)
    valueChangeTarget: Undefined | tuple[Component, str] = undefined


T_input_base_props = TypeVar("T_input_base_props", bound=InputBaseProps)


class _InputBaseComponent(MUIComponentBase[T_input_base_props]):

    def __init__(
        self,
        callback: Callable[[str], _CORO_NONE] | None,
        type: UIType,
        prop_cls: type[T_input_base_props],
        allowed_events: Iterable[EventDataType] | None = None,
    ) -> None:
        super().__init__(type, prop_cls, allowed_events)
        self.callback = callback
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    @property
    def value(self):
        return self.props.value

    def state_change_callback(
            self,
            value: str,
            type: ValueType = FrontendEventType.Change.value):
        if isinstance(self.props.value, Undefined):
            # if value is undefined, this component behaves as an uncontrolled component
            # we still need to update defaultValue here to make sure
            # init value is recover when unmount and remount.
            self.props.defaultValue = value
        else:
            self.props.value = value

    async def headless_write(self, content: str):
        uiev = UIEvent({
            self._flow_uid_encoded: (FrontendEventType.Change.value, content)
        })
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    def json(self):
        assert not isinstance(self.props.value, Undefined)
        return json.loads(self.props.value)

    def float(self):
        assert not isinstance(self.props.value, Undefined)
        return float(self.props.value)

    def int(self):
        assert not isinstance(self.props.value, Undefined)
        return int(self.props.value)

    def str(self):
        assert not isinstance(self.props.value, Undefined)
        return str(self.props.value)

    async def handle_event(self, ev: Event, is_sync: bool = False):
        # for fully controlled components, we need to sync the state after the
        # backend state chagne.
        sync_state_after_change = isinstance(self.props.debounce, Undefined)
        return await handle_standard_event(
            self,
            ev,
            is_sync=is_sync,
            sync_status_first=False,
            sync_state_after_change=sync_state_after_change)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    def bind_fields(self, **kwargs: "str | tuple[Component, str | DraftBase] | DraftBase"):
        if "value" in kwargs:
            raise NotImplementedError("you can't bind value field of input.")
        return super().bind_fields(**kwargs)

    def bind_draft_change_uncontrolled(self, draft: Any):
        """all input/textfield components require change value in frontend immediately,
        so it can't be controlled when you use a datamodel to control it.
        """
        # TODO validate type
        assert isinstance(draft, DraftBase)
        # assert not isinstance(self.value,
        #                       Undefined), "must be controlled component"
        return self._bind_field_with_change_event("value", draft, uncontrolled=True,
            uncontrolled_prep=lambda x: "" if x is None else str(x))


@dataclasses.dataclass
class TextFieldProps(InputBaseProps):
    label: str | Undefined = undefined
    muiColor: StdColorNoDefault | Undefined = undefined
    size: Undefined | Literal["small", "medium"] = undefined
    muiMargin: Undefined | Literal["dense", "none", "normal"] = "dense"
    variant: Undefined | Literal["filled", "outlined", "standard"] = undefined


class TextField(_InputBaseComponent[TextFieldProps]):

    def __init__(self,
                 label: str,
                 callback: Callable[[str], _CORO_NONE] | None = None,
                 init: Undefined | str = ""):
        super().__init__(callback, UIType.TextField, TextFieldProps,
                         [FrontendEventType.Change.value])
        self.props.label = label
        self.props.value = init

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class InputProps(InputBaseProps):
    placeholder: str = ""
    muiColor: Literal["primary", "secondary"] | Undefined = undefined
    muiMargin: Undefined | Literal["dense", "none"] = "dense"
    disableUnderline: bool | Undefined = undefined


class Input(_InputBaseComponent[InputProps]):

    def __init__(self,
                 placeholder: str,
                 callback: Callable[[str], _CORO_NONE] | None = None,
                 init: Undefined | str = "") -> None:
        super().__init__(callback, UIType.Input, InputProps,
                         [FrontendEventType.Change.value])
        self.props.placeholder = placeholder
        self.props.value = init

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class SimpleCodeEditorProps(MUIComponentBaseProps):
    value: str = ""
    language: Literal["cpp", "python", "json", "yaml", "bash"] | Undefined = undefined
    debounce: NumberType | Undefined = undefined
    tabSize: NumberType | Undefined = undefined
    insertSpaces: bool | Undefined = undefined
    ignoreTabKey: bool | Undefined = undefined
    editorPadding: NumberType | Undefined = undefined
    textareaId: str | Undefined = undefined
    textareaClassName: str | Undefined = undefined
    preClassName: str | Undefined = undefined
    editorFontSize: ValueType | Undefined = undefined
    editorFontFamily: str | Undefined = undefined


class SimpleCodeEditor(MUIComponentBase[SimpleCodeEditorProps]):

    def __init__(self, value: str, language: Literal["cpp", "python", "json",
                                                     "yaml", "bash"]) -> None:
        all_evs = [
            FrontendEventType.Change.value,
        ]
        super().__init__(UIType.SimpleEditor, SimpleCodeEditorProps, all_evs)
        self.prop(language=language, value=value)
        self.view_state = None
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    def state_change_callback(
            self,
            value: str,
            type: ValueType = FrontendEventType.Change.value):
        self.props.value = value

    async def handle_event(self, ev: Event, is_sync: bool = False):
        sync_state_after_change = isinstance(self.props.debounce, Undefined)
        return await handle_standard_event(
            self,
            ev,
            is_sync=is_sync,
            sync_state_after_change=sync_state_after_change)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    def bind_draft_change_uncontrolled(self, draft: Any):
        """all input/textfield components require change value in frontend immediately,
        so it can't be controlled when you use a datamodel to control it.
        """
        # TODO validate type
        assert isinstance(draft, DraftBase)
        return self._bind_field_with_change_event("value", draft, uncontrolled=True,
            uncontrolled_prep=lambda x: "" if x is None else str(x))

@dataclasses.dataclass
class SwitchProps(MUIComponentBaseProps):
    label: str | Undefined = undefined
    checked: bool = False
    disabled: bool | Undefined = undefined
    size: Literal["small", "medium"] | Undefined = undefined
    muiColor: _BtnGroupColor | Undefined = undefined
    labelPlacement: Literal["top", "start", "bottom", "end"] | Undefined = undefined


class SwitchBase(MUIComponentBase[SwitchProps]):

    def __init__(self,
                 label: str | Undefined,
                 base_type: UIType,
                 callback: Callable[[bool], _CORO_NONE] | None = None,
                 init_value: bool = False) -> None:
        super().__init__(base_type, SwitchProps,
                         [FrontendEventType.Change.value])
        if not isinstance(label, Undefined):
            self.props.label = label
        self.props.checked = init_value
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["checked"] = self.props.checked
        return res

    def bind_obj_prop(self, obj: Any, prop: str):
        self.prop(checked=getattr(obj, prop))
        self.event_change.on(lambda checked: setattr(obj, prop, checked))
        return self

    @property
    def checked(self):
        return self.props.checked

    def state_change_callback(
            self,
            value: bool,
            type: ValueType = FrontendEventType.Change.value):
        self.props.checked = value

    async def headless_write(self, checked: bool):
        uiev = UIEvent({
            self._flow_uid_encoded: (FrontendEventType.Change.value, checked)
        })
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    def __bool__(self):
        return self.props.checked

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    def bind_draft_change(self, draft: Any):
        # TODO validate type
        assert isinstance(draft, DraftBase)
        return self._bind_field_with_change_event("checked", draft)


class Switch(SwitchBase):

    def __init__(self,
                 label: str | Undefined = undefined,
                 callback: Callable[[bool], _CORO_NONE] | None = None,
                 init_value: bool = False) -> None:
        super().__init__(label, UIType.Switch, callback, init_value)


class Checkbox(SwitchBase):

    def __init__(self,
                 label: str | Undefined = undefined,
                 callback: Callable[[bool], _CORO_NONE] | None = None,
                 init_value: bool = False) -> None:
        super().__init__(label, UIType.Checkbox, callback, init_value)


# @dataclasses.dataclass
# class SelectPropsBase(MUIComponentBaseProps):
#     size: Union[Undefined, Literal["small", "medium"]] = undefined
#     muiMargin: Union[Undefined, Literal["dense", "none", "normal"]] = undefined
#     inputVariant: Union[Undefined, Literal["filled", "outlined",
#                                       "standard"]] = undefined
#     label: str = ""


# TODO refine this
@dataclasses.dataclass
class SelectBaseProps:
    size: Undefined | Literal["small", "medium"] = undefined
    variant: Undefined | Literal["filled", "outlined", "standard"] = undefined
    itemVariant: Undefined | Literal["checkbox", "none"] = undefined
    label: str = ""


@dataclasses.dataclass
class SelectProps(MUIComponentBaseProps, SelectBaseProps):
    muiMargin: Undefined | Literal["dense", "none", "normal"] = undefined
    items: Sequence[tuple[str,
                          ValueType]] = dataclasses.field(default_factory=list)
    value: ValueType = ""
    autoWidth: Undefined | bool = undefined


class Select(MUIComponentBase[SelectProps]):

    def __init__(self,
                 label: str,
                 items: Sequence[tuple[str, ValueType]],
                 callback: Callable[[ValueType], _CORO_NONE] | None = None,
                 init_value: ValueType | None = None) -> None:
        super().__init__(UIType.Select, SelectProps,
                         [FrontendEventType.Change.value])
        if init_value is not None:
            assert init_value in [x[1] for x in items]

        self.props.label = label
        self.callback = callback
        # assert len(items) > 0
        self.props.items = items
        # item value must implement eq/ne
        self.props.value = ""
        if init_value is not None:
            self.props.value = init_value
        self.props.size = "small"
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    @property
    def value(self):
        return self.props.value

    def validate_props(self, props: dict[str, Any]):
        if "items" in props:
            if len(self.props.items) == 0:
                # if user init a empty select, use previous state
                return True
        if "value" in props:
            value = props["value"]
            return value in [x[1] for x in self.props.items]
        return False

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        res["items"] = self.props.items
        return res

    async def update_items(self,
                           items: list[tuple[str, ValueType]],
                           selected: int | None = None):
        if selected is None:
            # check if the selected value is still in the new items
            if self.props.value not in [x[1] for x in items]:
                selected = 0
            else:
                selected = [x[1] for x in items].index(self.props.value)
        await self.put_app_event(
            self.create_update_event({
                "items":
                items,
                "value":
                items[selected][1] if items else ""
            }))
        self.props.items = items
        self.props.value = items[selected][1] if items else ""

    async def update_value(self, value: ValueType):
        assert value in [x[1] for x in self.props.items]
        await self.put_app_event(self.create_update_event({"value": value}))
        self.props.value = value

    def update_value_no_sync(self, value: ValueType):
        assert value in [x[1] for x in self.props.items]
        self.props.value = value

    def state_change_callback(
            self,
            value: ValueType,
            type: ValueType = FrontendEventType.Change.value):
        self.props.value = value

    async def headless_select(self, value: ValueType):
        uiev = UIEvent(
            {self._flow_uid_encoded: (FrontendEventType.Change.value, value)})
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class MultipleSelectProps(MUIComponentBaseProps, SelectBaseProps):
    items: list[tuple[str,
                      ValueType]] = dataclasses.field(default_factory=list)
    values: list[ValueType] = dataclasses.field(default_factory=list)


class MultipleSelect(MUIComponentBase[MultipleSelectProps]):

    def __init__(
        self,
        label: str,
        items: list[tuple[str, ValueType]],
        callback: Callable[[list[ValueType]], _CORO_NONE] | None = None
    ) -> None:
        super().__init__(UIType.MultipleSelect, MultipleSelectProps,
                         [FrontendEventType.Change.value])
        self.props.label = label
        self.callback = callback
        assert len(items) > 0
        self.props.items = items
        # item value must implement eq/ne
        self.props.values = []
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    @property
    def values(self):
        return self.props.values

    def validate_props(self, props: dict[str, Any]):
        if "value" in props:
            value = props["value"]
            return value in [x[1] for x in self.props.items]
        return False

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["values"] = self.props.values
        return res

    async def update_items(self,
                           items: list[tuple[str, Any]],
                           selected: list[int] | None = None):
        if selected is None:
            selected = []
        await self.put_app_event(
            self.create_update_event({
                "items": items,
                "values": [items[s][1] for s in selected]
            }))
        self.props.items = items
        self.props.values = [items[s][1] for s in selected]

    async def update_value(self, values: list[ValueType]):
        for v in values:
            assert v in [x[1] for x in self.props.items]
        await self.put_app_event(self.create_update_event({"values": values}))
        self.props.values = values

    def update_value_no_sync(self, values: list[ValueType]):
        for v in values:
            assert v in [x[1] for x in self.props.items]
        self.props.values = values

    def state_change_callback(
            self,
            value: list[ValueType],
            type: ValueType = FrontendEventType.Change.value):
        self.props.values = value

    async def headless_select(self, values: list[ValueType]):
        uiev = UIEvent(
            {self._flow_uid_encoded: (FrontendEventType.Change.value, values)})
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class AutocompletePropsBase(MUIComponentBaseProps, SelectBaseProps):
    # input_value: str = ""
    options: Sequence[dict[str, Any] | Any] = dataclasses.field(default_factory=list)

    disableClearable: Undefined | bool = undefined
    disableCloseOnSelect: Undefined | bool = undefined
    clearOnEscape: Undefined | bool = undefined
    includeInputInList: Undefined | bool = undefined
    disableListWrap: Undefined | bool = undefined
    openOnFocus: Undefined | bool = undefined
    autoHighlight: Undefined | bool = undefined
    autoSelect: Undefined | bool = undefined
    disabled: Undefined | bool = undefined
    disablePortal: Undefined | bool = undefined
    blurOnSelect: Undefined | bool = undefined
    clearOnBlur: Undefined | bool = undefined
    selectOnFocus: Undefined | bool = undefined
    readOnly: Undefined | bool = undefined
    freeSolo: Undefined | bool = undefined
    handleHomeEndKeys: Undefined | bool = undefined
    groupByKey: Undefined | str = undefined
    limitTags: Undefined | int = undefined
    addOption: Undefined | bool = undefined
    textFieldProps: Undefined | TextFieldProps = undefined
    labelKey: Undefined | str = undefined
    newValueKey: Undefined | str = undefined
    optionKey: Undefined | str = undefined


@dataclasses.dataclass
class AutocompleteProps(AutocompletePropsBase):
    value: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check_options(self):
        if is_undefined(self.labelKey):
            label_key = "label"
        else:
            label_key = self.labelKey
        for op in self.options:
            assert label_key in op, f"each option must contains {label_key} as unique id."
        return self

class Autocomplete(MUIComponentBase[AutocompleteProps]):

    class CreatableAutocompleteType(TypedDict):
        selectOnFocus: bool
        clearOnBlur: bool
        handleHomeEndKeys: bool
        freeSolo: bool
        addOption: bool

    # TODO should we force autocomplete use dataclass?
    def __init__(
        self,
        label: str,
        options: Sequence[dict[str, Any] | DataclassType],
        callback: Callable[[dict[str, Any]], _CORO_NONE] | None = None) -> None:
        super().__init__(UIType.AutoComplete, AutocompleteProps, [
            FrontendEventType.Change.value,
            FrontendEventType.SelectNewItem.value
        ])
        self.prop(label=label, options=options, value=None, size="small")
        self.callback = callback
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)
        self.event_select_new_item = self._create_event_slot(
            FrontendEventType.SelectNewItem)

    @property
    def value(self):
        return self.props.value

    def validate_props(self, props: dict[str, Any]):
        return False

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        res["options"] = self.props.options
        return res

    async def update_options(self, options: list[dict[str, Any]],
                             selected: int | None):
        # await self.send_and_wait(
        #     self.create_update_event({
        #         "options": options,
        #         "value": options[selected]
        #     }))
        value: dict[str, Any] | None = None
        if selected is not None:
            value = options[selected]
        await self.send_and_wait(
            self.update_event(options=options, value=value))

        self.props.options = options
        self.props.value = value

    async def update_value(self, value: dict[str, Any] | None):
        await self.put_app_event(self.create_update_event({"value": value}))
        self.props.value = value

    def update_value_no_sync(self, value: dict[str, Any] | None):
        self.props.value = value

    def state_change_callback(
            self,
            value: str | dict[str, Any] | None,
            type: ValueType = FrontendEventType.Change.value):
        # TODO handle str
        if type == FrontendEventType.Change.value:
            if value is not None:
                assert isinstance(value, dict)
            self.props.value = value
            # add new option
        # else:
        #     assert isinstance(value, str)
        #     print("self.props.input_value", value, type)
        #     self.props.input_value = value

    async def headless_select(self, value: ValueType):
        uiev = UIEvent(
            {self._flow_uid_encoded: (FrontendEventType.Change.value, value)})
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    @staticmethod
    def get_creatable_option() -> "Autocomplete.CreatableAutocompleteType":
        return {
            "selectOnFocus": True,
            "clearOnBlur": True,
            "handleHomeEndKeys": True,
            "freeSolo": True,
            "addOption": True,
        }

    def bind_draft_change(self, draft: Any):
        # TODO validate type
        assert isinstance(draft, DraftBase)
        return self._bind_field_with_change_event("value", draft)

@dataclasses.dataclass
class MultipleAutocompleteProps(AutocompletePropsBase):
    value: Sequence[dict[str, Any]] = dataclasses.field(default_factory=list)


class MultipleAutocomplete(MUIComponentBase[MultipleAutocompleteProps]):

    def __init__(
        self,
        label: str,
        options: Sequence[dict[str, Any] | DataclassType],
        callback: Callable[[dict[str, Any]], _CORO_NONE] | None = None) -> None:
        super().__init__(UIType.MultipleAutoComplete,
                         MultipleAutocompleteProps,
                         [FrontendEventType.Change.value])
        # for op in options:
        #     assert "label" in op, "must contains label in options"
        self.props.label = label
        self.callback = callback
        # assert len(items) > 0
        self.props.options = options
        # item value must implement eq/ne
        self.props.value = []
        self.props.size = "small"
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    @property
    def value(self):
        return self.props.value

    def validate_props(self, props: dict[str, Any]):
        return False

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        res["options"] = self.props.options
        return res

    async def update_options(self,
                             options: list[dict[str, Any]],
                             selected: list[int] | None = None):
        if selected is None:
            selected = []
        await self.put_app_event(
            self.create_update_event({
                "options": options,
                "value": [options[s] for s in selected]
            }))
        self.props.options = options
        self.props.value = [options[s] for s in selected]

    async def update_value(self, value: list[dict[str, Any]]):
        await self.put_app_event(self.create_update_event({"value": value}))
        self.props.value = value

    def update_value_no_sync(self, value: list[dict[str, Any]]):
        self.props.value = value

    def state_change_callback(
            self,
            value: str | list[dict[str, Any]],
            type: ValueType = FrontendEventType.Change.value):
        if type == FrontendEventType.Change.value:
            assert isinstance(value, list)
            self.props.value = value
        # else:
        #     assert isinstance(value, str)
        #     self.props.input_value = value

    async def headless_select(self, value: list[dict[str, Any]]):
        uiev = UIEvent(
            {self._flow_uid_encoded: (FrontendEventType.Change.value, value)})
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

_T_slider_base_value = TypeVar("_T_slider_base_value", NumberType, tuple[NumberType, NumberType])

@dataclasses.dataclass
class _SliderBaseProps(MUIComponentBaseProps, Generic[_T_slider_base_value]):
    # TODO remove ranges
    ranges: tuple[NumberType, NumberType, NumberType] | Undefined = undefined
    min: Undefined | NumberType = undefined
    max: Undefined | NumberType = undefined
    step: Undefined | NumberType = undefined
    value: Undefined | _T_slider_base_value = undefined
    defaultValue: Undefined | _T_slider_base_value = undefined

@dataclasses.dataclass
class _MUISliderBaseProps(_SliderBaseProps[_T_slider_base_value]):
    label: Undefined | str = undefined
    vertical: Undefined | bool = undefined
    valueInput: Undefined | bool = undefined
    size: Undefined | Literal["small", "medium"] = undefined
    muiColor: Undefined | Literal["primary", "secondary"] = undefined

@dataclasses.dataclass
class SliderProps(_MUISliderBaseProps[NumberType]):
    marks: Undefined | bool = undefined


_T_slider_base_props = TypeVar("_T_slider_base_props",
                                 bound=_SliderBaseProps)


class _SliderBase(MUIComponentBase[_T_slider_base_props], Generic[_T_slider_base_props, _T_slider_base_value]):
    def __init__(self,
                 base_type: UIType,
                 begin: NumberType,
                 end: NumberType,
                 step: NumberType | None,
                 prop_cls: type[_T_slider_base_props],
                 init_value: _T_slider_base_value | None = None) -> None:
        super().__init__(base_type, prop_cls,
                         [FrontendEventType.Change.value])
        if isinstance(begin, int) and isinstance(end, int):
            if step is None:
                step = 1
        assert step is not None, "step must be specified for float type"
        assert end >= begin  #  and step <= end - begin
        # self.props.ranges = (begin, end, step)
        self.props.min = begin
        self.props.max = end
        self.props.step = step
        if isinstance(init_value, tuple):
            if init_value is not None:
                self.props.value = init_value
                assert init_value[0] <= init_value[1] and init_value[
                    0] >= begin and init_value[1] <= end
            else:
                self.props.value = (begin, begin)
        else:
            if init_value is None:
                self.props.value = begin
            else:
                self.props.value = init_value


    def _get_ranges_with_default(self):
        ranges = self.props.ranges
        if isinstance(ranges, Undefined):
            min_val = 0 if is_undefined(self.props.min) else self.props.min
            max_val = 0 if is_undefined(self.props.max) else self.props.max
            step_val = 1 if is_undefined(self.props.step) else self.props.step
            ranges = (min_val, max_val, step_val)
        return ranges

    def validate_value(self, value: _T_slider_base_value):
        ranges = self._get_ranges_with_default()
        if isinstance(value, tuple):
            return (value[0] >= ranges[0]
                    and value[0] <= ranges[1]
                    and value[1] >= ranges[0]
                    and value[1] <= ranges[1] and value[0] <= value[1])
        else:
            return (value >= ranges[0]
                    and value < ranges[1])


    def validate_props(self, props: dict[str, Any]):
        ranges = self._get_ranges_with_default()
        if "value" in props:
            value = props["value"]
            return self.validate_value(value)
        return False

    @property
    def is_inf_slider(self) -> bool:
        return False

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    async def update_ranges(self,
                            begin: NumberType,
                            end: NumberType,
                            step: NumberType | None = None,
                            value: _T_slider_base_value | None = None):
        ranges = self._get_ranges_with_default()

        if step is None:
            step = ranges[2]
        self.props.ranges = (begin, end, step)
        self.props.min = begin
        self.props.max = end
        self.props.step = step
        assert end >= begin and step != 0
        if value is not None:
            self.props.value = value
        else:
            if not isinstance(self.props.value, Undefined) and not self.is_inf_slider:
                if isinstance(self.props.value, tuple):
                    self.props.value = (begin, begin)
                else:
                    self.props.value = max(begin, min(end, self.props.value))

        await self.put_app_event(
            self.create_update_event({
                "ranges": (begin, end, step),
                "value": self.props.value,
                "min": begin,
                "max": end,
                "step": step,
            }))

    async def update_value(self, value: _T_slider_base_value):
        assert self.validate_value(value)
        await self.put_app_event(self.create_update_event({"value": value}))
        self.props.value = value

class Slider(_SliderBase[SliderProps, NumberType]):

    def __init__(self,
                 begin: NumberType,
                 end: NumberType,
                 step: NumberType | None = None,
                 callback: Callable[[NumberType], _CORO_NONE] | None = None,
                 label: Undefined | str = undefined,
                 init_value: NumberType | None = None) -> None:
        super().__init__(UIType.Slider, begin, end, step, SliderProps,
                         init_value)
        self.props.label = label
        self.callback = callback
        self.event_change = self._create_event_slot(FrontendEventType.Change)
        if callback is not None:
            self.event_change.on(callback)

    @property
    def value(self):
        return self.props.value

    def state_change_callback(
            self,
            value: NumberType,
            type: ValueType = FrontendEventType.Change.value):
        self.props.value = value

    async def headless_change(self, value: NumberType):
        uiev = UIEvent(
            {self._flow_uid_encoded: (FrontendEventType.Change.value, value)})
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    def bind_draft_change(self, draft: Any):
        # TODO validate type
        assert isinstance(draft, DraftBase)
        assert not isinstance(self.value,
                              Undefined), "must be controlled component"
        return self._bind_field_with_change_event("value", draft)

@dataclasses.dataclass
class RangeSliderProps(_MUISliderBaseProps[tuple[NumberType, NumberType]]):
    pass

class RangeSlider(_SliderBase[RangeSliderProps, tuple[NumberType, NumberType]]):

    def __init__(
            self,
            begin: NumberType,
            end: NumberType,
            step: NumberType | None = None,
            callback: Callable[[NumberType], _CORO_NONE] | None = None,
            label: Undefined | str = undefined,
            init_value: tuple[NumberType, NumberType] | None = None) -> None:
        super().__init__(UIType.Slider, begin, end, step, RangeSliderProps,
                         init_value)
        self.props.label = label
        self.callback = callback
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    @property
    def value(self):
        return self.props.value

    def state_change_callback(
            self,
            value: tuple[NumberType, NumberType],
            type: ValueType = FrontendEventType.Change.value):
        self.props.value = value

    async def headless_change(self, value: NumberType):
        uiev = UIEvent(
            {self._flow_uid_encoded: (FrontendEventType.Change.value, value)})
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class BlenderSliderProps(_SliderBaseProps[NumberType]):
    dragSpeed: Undefined | NumberType = undefined
    debounce: Undefined | NumberType = undefined
    infSlider: Undefined | bool = undefined
    showControlButton: Undefined | bool = undefined
    idleColor: Undefined | str = undefined
    hoverColor: Undefined | str = undefined
    clickColor: Undefined | str = undefined
    indicatorColor: Undefined | str = undefined
    iconColor: Undefined | str = undefined
    fractionDigits: Undefined | int = undefined
    isInteger: Undefined | bool = undefined
    showTotal: Undefined | bool = undefined
    showStep: Undefined | bool = undefined
    forwardOnly: Undefined | bool = undefined
    disabled: Undefined | bool = undefined
    # for inline component in monaco editor.
    alwaysShowButton: Undefined | bool = undefined


class BlenderSlider(_SliderBase[BlenderSliderProps, NumberType]):

    def __init__(self,
                 begin: NumberType | None = None,
                 end: NumberType | None = None,
                 step: NumberType | None = None,
                 callback: Callable[[NumberType], _CORO_NONE] | None = None,
                 init_value: NumberType | None = None) -> None:
        is_inf_slider = begin is None or end is None
        if is_inf_slider:
            begin = 0
            end = 0
        else:
            assert begin is not None and end is not None
        super().__init__(UIType.BlenderSlider, begin, end, step, BlenderSliderProps,
                         init_value)
        if is_inf_slider:
            self.props.infSlider = True

        self.callback = callback
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    @property
    def value(self):
        return self.props.value

    def int(self) -> int:
        assert self.props.isInteger == True and isinstance(
            self.props.value, int)
        return self.props.value

    def is_integer(self) -> bool:
        return self.props.isInteger == True



    @property
    def is_inf_slider(self) -> bool:
        return not is_undefined(self.props.infSlider) and self.props.infSlider == True

    def state_change_callback(
            self,
            value: NumberType,
            type: ValueType = FrontendEventType.Change.value):
        self.props.value = value

    async def headless_change(self, value: NumberType):
        uiev = UIEvent(
            {self._flow_uid_encoded: (FrontendEventType.Change.value, value)})
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    def bind_draft_change(self, draft: Any):
        # TODO validate type
        assert isinstance(draft, DraftBase)
        assert not isinstance(self.value,
                              Undefined), "must be controlled component"
        return self._bind_field_with_change_event("value", draft)

@dataclasses.dataclass
class NumberFieldProps(_SliderBaseProps[NumberType]):
    size: Undefined | Literal["small", "medium"] = undefined
    disabled: Undefined | bool = undefined
    error: Undefined | bool = undefined
    debounce: Undefined | NumberType = undefined
    label: Undefined | str = undefined


class NumberField(_SliderBase[NumberFieldProps, NumberType]):

    def __init__(self,
                 begin: NumberType,
                 end: NumberType,
                 step: NumberType | None = None,
                 callback: Callable[[NumberType], _CORO_NONE] | None = None,
                 init_value: NumberType | None = None) -> None:
        super().__init__(UIType.NumberField, begin, end, step, NumberFieldProps,
                         init_value)
        self.callback = callback
        self.event_change = self._create_event_slot(FrontendEventType.Change)
        if callback is not None:
            self.event_change.on(callback)

    @property
    def value(self):
        return self.props.value

    def state_change_callback(
            self,
            value: NumberType,
            type: ValueType = FrontendEventType.Change.value):
        self.props.value = value

    async def headless_change(self, value: NumberType):
        uiev = UIEvent(
            {self._flow_uid_encoded: (FrontendEventType.Change.value, value)})
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    def bind_draft_change(self, draft: Any):
        # TODO validate type
        assert isinstance(draft, DraftBase)
        assert not isinstance(self.value,
                              Undefined), "must be controlled component"
        return self._bind_field_with_change_event("value", draft)

_T = TypeVar("_T")


@dataclasses.dataclass
class TaskLoopProps(MUIComponentBaseProps):
    label: str = ""
    progresses: list[float] = dataclasses.field(default_factory=list)
    linear: Undefined | bool = undefined
    taskStatus: Undefined | int = undefined


class TaskLoop(MUIComponentBase[TaskLoopProps]):
    """task loop that user use task_loop to start task.
    """

    def __init__(self,
                 label: str,
                 loop_callbcak: Callable[[], _CORO_NONE] | None = None,
                 update_period: float = 0.2,
                 raw_update: bool = False) -> None:
        super().__init__(UIType.TaskLoop, TaskLoopProps)
        self.props.label = label
        # self.loop_callbcak = loop_callbcak
        self.__callback_key = "list_slider_ev_handler"
        if loop_callbcak is not None:
            self.register_event_handler(self.__callback_key,
                                        loop_callbcak,
                                        backend_only=True)

        self.props.progresses = [0.0]
        self.stack_count = 0
        self.pause_event = asyncio.Event()
        self.pause_event.set()
        self.update_period = update_period
        self._raw_update = raw_update

    async def task_loop(self,
                        it: Iterable[_T] | AsyncIterable[_T],
                        total: int = -1,
                        start: int = -1) -> AsyncGenerator[_T, None]:
        if self._raw_update:
            raise ValueError(
                "when raw update enabled, you can't use this function")
        if isinstance(it, list):
            total = len(it)
        try:
            cnt = 0 if start < 0 else start
            t = time.time()
            dura = 0.0
            if self.stack_count > 0:
                # keep root progress
                self.props.progresses.append(0.0)
            else:
                # reset states
                await self.update_progress(0.0, 0)
            self.stack_count += 1
            if inspect.isasyncgen(it):
                async for item in it:
                    yield item
                    # await asyncio.sleep(0)
                    await self.pause_event.wait()
                    cnt += 1
                    dura += time.time() - t

                    if total > 0 and dura > self.update_period:
                        dura = 0
                        prog = cnt / total
                        await self.update_progress(prog, self.stack_count - 1)
                    t = time.time()
            else:
                for item in it:  # type: ignore
                    yield item
                    # await asyncio.sleep(0)
                    await self.pause_event.wait()
                    cnt += 1
                    dura += time.time() - t

                    if total > 0 and dura > self.update_period:
                        dura = 0
                        prog = cnt / total
                        await self.update_progress(prog, self.stack_count - 1)
                    t = time.time()
            await self.update_progress(1.0, self.stack_count - 1)
        finally:
            self.stack_count -= 1
            self.pause_event.set()
            if len(self.props.progresses) > 1:
                self.props.progresses.pop()

    async def update_progress(self, progress: float, index: int):
        progress = max(0, min(progress, 1))
        self.props.progresses[index] = progress
        await self.send_and_wait(
            self.update_event(progresses=self.props.progresses))

    async def update_label(self, label: str):
        await self.send_and_wait(self.update_event(label=label))
        self.props.label = label

    async def set_raw_update(self, enable: bool):
        if self._flow_comp_status != UIRunStatus.Stop.value:
            raise ValueError("you must set raw_update in stop status")
        if enable != self._raw_update:
            await self.clear()
        self._raw_update = enable

    async def clear(self):
        await cancel_task(self._task)
        await self.send_and_wait(
            self.update_event(taskStatus=UIRunStatus.Stop.value,
                              progresses=[0]))

    async def headless_run(self):
        uiev = UIEvent({
            self._flow_uid_encoded:
            (FrontendEventType.Change.value, TaskLoopEvent.Start.value)
        })
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    async def headless_stop(self):
        uiev = UIEvent({
            self._flow_uid_encoded:
            (FrontendEventType.Change.value, TaskLoopEvent.Stop.value)
        })
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        if self._raw_update:
            return await handle_standard_event(self, ev, is_sync=is_sync)
        data = ev.data
        if data == TaskLoopEvent.Start.value:
            if self._flow_comp_status == UIRunStatus.Stop.value:
                handlers = self.get_event_handlers(self.__callback_key)
                if handlers is not None:
                    self._task = asyncio.create_task(
                        self.run_callbacks(
                            handlers.get_bind_event_handlers_noarg(ev),
                            True,
                            sync_status_first=True,
                            change_status=True))
                    self._flow_comp_status = UIRunStatus.Running.value
            else:
                print("IGNORE TaskLoop EVENT", self._flow_comp_status)
        elif data == TaskLoopEvent.Pause.value:
            if self._flow_comp_status == UIRunStatus.Running.value:
                # pause
                self.pause_event.clear()
                self._flow_comp_status = UIRunStatus.Pause.value
            elif self._flow_comp_status == UIRunStatus.Pause.value:
                self.pause_event.set()
                self._flow_comp_status = UIRunStatus.Running.value
            else:
                print("IGNORE TaskLoop EVENT", self._flow_comp_status)
        elif data == TaskLoopEvent.Stop.value:
            if self._flow_comp_status == UIRunStatus.Running.value:
                await cancel_task(self._task)
                self._flow_comp_status = UIRunStatus.Stop.value
            elif self._flow_comp_status == UIRunStatus.Pause.value:
                self.pause_event.set()
                await cancel_task(self._task)
                self._flow_comp_status = UIRunStatus.Stop.value
            else:
                print("IGNORE TaskLoop EVENT", self._flow_comp_status)
        else:
            raise NotImplementedError
        await self.sync_status(True)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


class RawTaskLoop(MUIComponentBase[TaskLoopProps]):
    """task loop that user control all events.
    """

    def __init__(self,
                 label: str,
                 callback: Callable[[int], _CORO_NONE],
                 update_period: float = 0.2) -> None:
        super().__init__(UIType.TaskLoop, TaskLoopProps,
                         [FrontendEventType.Change.value])
        self.props.label = label
        self.callback = callback

        self.props.progresses = [0.0]
        self.stack_count = 0
        self.pause_event = asyncio.Event()
        self.pause_event.set()
        self.update_period = update_period
        self.register_event_handler(FrontendEventType.Change.value, callback)

    async def update_progress(self, progress: float, index: int):
        progress = max(0, min(progress, 1))
        self.props.progresses[index] = progress
        await self.send_and_wait(
            self.update_event(progresses=self.props.progresses))

    async def update_label(self, label: str):
        await self.send_and_wait(self.update_event(label=label))
        self.props.label = label

    async def headless_event(self, ev: TaskLoopEvent):
        uiev = UIEvent({
            self._flow_uid_encoded: (FrontendEventType.Change.value, ev.value)
        })
        return await self.put_app_event(
            AppEvent("", [(AppEventType.UIEvent, uiev)]))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class TypographyProps(MUIComponentBaseProps):
    align: Literal["center", "inherit", "justify", "left", "right"] | Undefined = undefined
    gutterBottom: bool | Undefined = undefined
    noWrap: bool | Undefined = undefined
    variant: _TypographyVarient | Undefined = undefined
    muiColor: StdColorNoDefault | Undefined = undefined
    value: str | NumberType = ""
    # if value is number, will apply this to number
    # we check fixed first, then precision
    fixedDigits: Undefined | int = undefined
    precisionDigits: Undefined | int = undefined
    enableTooltipWhenOverflow: Undefined | bool = undefined
    tooltipPlacement: _TooltipPlacement | Undefined = undefined
    tooltipEnterDelay: Undefined | NumberType = undefined
    tooltipEnterNextDelay: Undefined | NumberType = undefined
    tooltipLeaveDelay: Undefined | NumberType = undefined
    className: Undefined | str = undefined


@dataclasses.dataclass
class ListItemTextProps(MUIComponentBaseProps):
    value: str = ""
    disableTypography: bool | Undefined = undefined
    inset: bool | Undefined = undefined
    secondary: Undefined | str = undefined
    primaryTypographyProps: TypographyProps | Undefined = undefined
    secondaryTypographyProps: TypographyProps | Undefined = undefined
    primaryColor: StdColorNoDefault | Undefined = undefined
    secondaryColor: StdColorNoDefault | Undefined = undefined


class ListItemText(MUIComponentBase[ListItemTextProps]):

    def __init__(self, init: str = "") -> None:
        super().__init__(UIType.ListItemText, ListItemTextProps)
        self.props.value = init

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    @property
    def value(self):
        return self.props.value


@dataclasses.dataclass
class LinkProps(MUIComponentBaseProps):
    value: str = ""
    href: Undefined | str = undefined
    underline: Undefined | Literal["always", "hover", "none"] = undefined
    variant: Undefined | _TypographyVarient = undefined
    muiColor: Undefined | StdColorNoDefault = undefined
    rel: Undefined | str = undefined
    target: Undefined | str = undefined
    download: Undefined | str = undefined
    isTensoRPCUri: Undefined | bool = undefined
    isButton: Undefined | bool = undefined


class Link(MUIComponentBase[LinkProps]):

    def __init__(self, value: str, href: str = "#") -> None:
        super().__init__(UIType.Link, LinkProps,
                         [FrontendEventType.Click.value])
        self.props.value = value
        self.props.href = href
        self.event_click = self._create_event_slot_noarg(
            FrontendEventType.Click)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    @classmethod
    def safe_download_link(cls, value: str, href: str):
        link = cls(value, href)
        link.props.rel = "noopener noreferrer"
        link.props.target = "_blank"
        return link

    @classmethod
    def app_download_link(cls, value: str, key: str):
        link = cls(value, cls.encode_app_link(key))
        link.props.rel = "noopener noreferrer"
        link.props.target = "_blank"
        link.props.isTensoRPCUri = True
        return link

    @staticmethod
    def encode_app_link(key: str):
        import urllib.parse
        master_meta = MasterMeta()
        params = {
            "nodeUid": f"{master_meta.graph_id}@{master_meta.node_id}",
            "key": key
        }
        return urllib.parse.urlencode(params, doseq=True)

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)


class Typography(MUIComponentBase[TypographyProps]):

    def __init__(self, init: str | NumberType = "") -> None:
        super().__init__(UIType.Typography, TypographyProps)
        self.props.value = init

    async def write(self, content: str | NumberType):
        assert isinstance(content, (str, int, float))
        self.props.value = content
        await self.put_app_event(
            self.create_update_event({"value": self.props.value}))

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class MarkdownProps(MUIFlexBoxProps):
    katex: bool | Undefined = undefined
    codeHighlight: bool | Undefined = undefined
    emoji: bool | Undefined = undefined
    codeLangAlias: Undefined | dict[str, str] = undefined
    value: str = ""


class Markdown(MUIContainerBase[MarkdownProps, MUIComponentType]):
    r"""markdown with color support, gfm, latex math,
    code highlight, :emoji: support and nested component. note that only colored
    text and gfm are enabled by default, other features need to be
    enabled explicitly.

    * Colored text: using the syntax :color[text to be colored], where color needs to be replaced with any of the color string in tensorpc.dock.flowapp.colors (e.g. :green[green text]).

    * LaTeX expressions: by wrapping them in "$" or "$$" (the "$$" must be on their own lines). Supported LaTeX functions are listed at https://katex.org/docs/supported.html.

    * Emoji: :EMOJICODE:. see https://github.com/ikatyang/emoji-cheat-sheet

    * Nested Component: firstly you need to provide all childs via `comp_map` (Markdown.ChildDef), then use `:component{#key_in_comp_map}` to render inline component
        or use block syntax `:::component{#key_in_comp_map}\n:::` to render inside block.
        **the start and the end of the block must be in different line**.
        see https://github.com/remarkjs/remark-directive for grammar.

    WARNING: When you use nested component, styles inside github markdown css can affect some nested component,
        so you may need to provide your own css to fix this.

    Examples:
        ":green[$\\sqrt{x^2+y^2}=1$] is a Pythagorean identity. :+1:"
        contains a colored text, a latex expression and a emoji.
    """

    @dataclasses.dataclass
    class ChildDef:
        componentMap: dict[str, MUIComponentType] | Undefined = undefined

    def __init__(
        self,
        init: str = "",
        comp_map: dict[str, MUIComponentType] | Undefined = undefined
    ) -> None:
        super().__init__(UIType.Markdown, MarkdownProps,
                         Markdown.ChildDef(comp_map))
        self.props.value = init

    async def write(self, content: str):
        assert isinstance(content, str)
        self.props.value = content
        await self.put_app_event(
            self.create_update_event({"value": self.props.value}))

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    async def set_new_component_map(self, comp_map: dict[str,
                                                         MUIComponentType]):
        await self.set_new_layout(Markdown.ChildDef(comp_map))


@dataclasses.dataclass
class PaperProps(MUIFlexBoxProps):
    elevation: int | Undefined = undefined
    square: bool | Undefined = undefined
    variant: Literal["elevation", "outlined"] | Undefined = undefined


class Paper(MUIContainerBase[PaperProps, MUIComponentType]):

    def __init__(self, children: LayoutType | None = None) -> None:
        if children is not None and isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.Paper, PaperProps, children, allowed_events=list(ALL_POINTER_EVENTS))
        self.event_click = self._create_event_slot_noarg(
            FrontendEventType.Click)
        self.event_double_click = self._create_event_slot(
            FrontendEventType.DoubleClick)
        self.event_pointer_enter = self._create_event_slot(
            FrontendEventType.Enter, lambda x: PointerEvent(**x))
        self.event_pointer_leave = self._create_event_slot(
            FrontendEventType.Leave, lambda x: PointerEvent(**x))
        self.event_pointer_down = self._create_event_slot(
            FrontendEventType.Down, lambda x: PointerEvent(**x))
        self.event_pointer_up = self._create_event_slot(
            FrontendEventType.Up, lambda x: PointerEvent(**x))
        self.event_pointer_move = self._create_event_slot(
            FrontendEventType.Move, lambda x: PointerEvent(**x))
        self.event_pointer_over = self._create_event_slot(
            FrontendEventType.Over, lambda x: PointerEvent(**x))
        self.event_pointer_out = self._create_event_slot(
            FrontendEventType.Out, lambda x: PointerEvent(**x))
        self.event_pointer_context_menu = self._create_event_slot(
            FrontendEventType.ContextMenu)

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
                                           sync_status_first=False,
                                           is_sync=is_sync)

@dataclasses.dataclass
class FormControlProps(MUIFlexBoxProps):
    size: Undefined | Literal["small", "medium"] = undefined
    muiMargin: Undefined | Literal["dense", "none", "normal"] = undefined


class FormControl(MUIContainerBase[FormControlProps, MUIComponentType]):

    def __init__(self, children: dict[str, MUIComponentType]) -> None:
        super().__init__(UIType.Paper, FormControlProps, children)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class CollapseProps(MUIFlexBoxProps):
    triggered: bool | Undefined = undefined

    orientation: Literal["horizontal", "vertical"] | Undefined = undefined
    timeout: NumberType | Undefined | Literal["auto"] = undefined
    collapsedSize: NumberType | Undefined = undefined
    unmountOnExit: bool | Undefined = undefined


class Collapse(MUIContainerBase[CollapseProps, MUIComponentType]):

    def __init__(self, children: LayoutType | None = None) -> None:
        if children is not None and isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.Collapse, CollapseProps, children)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


# @dataclasses.dataclass
# class AccordionProps(MUIFlexBoxProps):
#     orientation: Union[Literal["horizontal", "vertical"],
#                        Undefined] = undefined
#     timeout: Union[NumberType, Undefined] = undefined

# class Accordion(MUIContainerBase[AccordionProps, MUIComponentType]):

#     def __init__(self,
#                  children: Dict[str, MUIComponentType],
#                  uid: str = "",
#                  queue: Optional[asyncio.Queue] = None,
#                  inited: bool = False) -> None:
#         super().__init__(UIType.Accordion, AccordionProps,
#                          children, inited)

#     @property
#     def prop(self):
#         propcls = self.propcls
#         return self._prop_base(propcls, self)
@dataclasses.dataclass
class ChipGroupItem:
    id: str | Undefined = undefined
    clickable: bool | Undefined = undefined
    deletable: bool | Undefined = undefined
    muiColor: _StdColor | str | Undefined = undefined
    label: str | Undefined = undefined
    deleteIcon: IconType | Undefined = undefined
    icon: IconType | Undefined = undefined

    @model_validator(mode="after")
    def validate(self):
        # id or label is required
        if is_undefined(self.id) and is_undefined(self.label):
            raise ValueError("id or label is required for ChipGroupItem")
        return self

@dataclasses.dataclass
class ChipProps(MUIComponentBaseProps):
    muiColor: _StdColor | str | Undefined = undefined
    clickable: bool | Undefined = undefined
    deletable: bool | Undefined = undefined
    size: Literal["small", "medium"] | Undefined = undefined
    variant: Literal["filled", "outlined"] | Undefined = undefined
    label: str = ""
    deleteIcon: IconType | Undefined = undefined
    # if items is provided, this component will render as a chip group, and label will be ignored.
    # otherwise it will render as a single chip.
    items: list[ChipGroupItem] | Undefined = undefined
    containerProps: FlexBoxProps | Undefined = undefined
    icon: IconType | Undefined = undefined
    iconSize: Literal["small", "medium", "large", "inherit"] | Undefined = undefined
    iconFontSize: ValueType | Undefined = undefined

class Chip(MUIComponentBase[ChipProps]):

    def __init__(
        self,
        label: str | None = None,
        callback: Callable[[], _CORO_NONE] | None = None,
        delete_callback: Callable[[], _CORO_NONE] | None = None,
    ) -> None:
        super().__init__(
            UIType.Chip, ChipProps,
            [FrontendEventType.Click.value, FrontendEventType.Delete.value])
        if label is not None:
            self.props.label = label
        self.callback = callback
        self.delete_callback = delete_callback
        if callback is not None:
            self.register_event_handler(FrontendEventType.Click.value,
                                        callback)
        if delete_callback is not None:
            self.register_event_handler(FrontendEventType.Delete.value,
                                        delete_callback)
        self.event_click = self._create_event_slot_noarg(
            FrontendEventType.Click)
        self.event_delete = self._create_event_slot(FrontendEventType.Delete)

    def to_dict(self):
        res = super().to_dict()
        res["label"] = self.props.label
        return res

    async def headless_click(self):
        return await self.put_loopback_ui_event(
            (FrontendEventType.Click.value, None))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self, ev, is_sync=is_sync)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


def get_control_value(comp: Input | Switch | RadioGroup | Select | MultipleSelect | Slider | BlenderSlider):
    if isinstance(comp, Input):
        return comp.value
    elif isinstance(comp, Switch):
        return comp.checked
    elif isinstance(comp, RadioGroup):
        return comp.value
    elif isinstance(comp, Select):
        return comp.value
    elif isinstance(comp, MultipleSelect):
        return comp.values
    elif isinstance(comp, (Slider, BlenderSlider)):
        return comp.value
    else:
        raise NotImplementedError("not a control ui")


@dataclasses.dataclass
class AppTerminalProps(MUIFlexBoxProps):
    pass


class AppTerminal(MUIComponentBase[AppTerminalProps]):

    def __init__(self) -> None:
        super().__init__(UIType.AppTerminal, AppTerminalProps)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class Theme:
    # TODO add detailed annotations
    components: dict[str, Any] | Undefined = undefined
    palette: dict[str, Any] | Undefined = undefined
    typography: dict[str, Any] | Undefined = undefined
    spacing: dict[str, Any] | Undefined = undefined
    breakpoints: dict[str, Any] | Undefined = undefined
    shadows: dict[str, Any] | Undefined = undefined
    transitions: dict[str, Any] | Undefined = undefined
    zIndex: dict[str, Any] | Undefined = undefined
    mixins: dict[str, Any] | Undefined = undefined
    shape: dict[str, Any] | Undefined = undefined


@dataclasses.dataclass
class ThemeProviderProps(MUIBasicProps, ContainerBaseProps):
    theme: Theme = dataclasses.field(default_factory=Theme)


class ThemeProvider(MUIContainerBase[ThemeProviderProps, MUIComponentType]):
    """see https://material-ui.com/customization/theming/ for more details.
    we only support static theme in this component.
    """

    def __init__(self, children: LayoutType, theme: Theme) -> None:
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.ThemeProvider, ThemeProviderProps, children)
        self.props.theme = theme

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class TabsProps(MUIFlexBoxProps):
    value: str = ""
    textColor: Literal["inherit", "primary", "secondary"] | Undefined = undefined
    indicatorColor: Literal["primary", "secondary"] | Undefined = undefined
    orientation: Literal["horizontal", "vertical"] | Undefined = undefined
    variant: Literal["scrollable", "vertical", "fullWidth"] | Undefined = undefined
    visibleScrollbar: Undefined | bool = undefined
    centered: Undefined | bool = undefined
    scrollButtons: Literal["auto"] | bool | Undefined = undefined
    selectionFollowsFocus: Undefined | bool = undefined
    panelProps: FlexBoxProps | Undefined = undefined
    tooltipPlacement: _TooltipPlacement | Undefined = undefined
    tooltipMultiline: bool | Undefined = undefined
    # 300 by default
    tooltipEnterDelay: NumberType | Undefined = undefined
    tooltipLeaveDelay: NumberType | Undefined = undefined
    tooltipEnterNextDelay: NumberType | Undefined = undefined


@dataclasses.dataclass
class TabDef:
    label: str
    value: str
    component: Component
    wrapped: Undefined | bool = undefined
    disabled: Undefined | bool = undefined
    icon: IconType | str | Undefined = undefined
    iconPosition: Literal["start", "end", "bottom", "top"] | Undefined = undefined
    disableFocusRipple: Undefined | bool = undefined
    disableRipple: Undefined | bool = undefined
    iconSize: Literal["small", "medium", "large", "inherit"] | Undefined = undefined
    iconFontSize: ValueType | Undefined = undefined
    tooltip: str | Undefined = undefined
    tooltipPlacement: _TooltipPlacement | Undefined = undefined
    tooltipMultiline: bool | Undefined = undefined
    tooltipEnterDelay: NumberType | Undefined = undefined
    tooltipLeaveDelay: NumberType | Undefined = undefined
    labelComponent: Component | Undefined = undefined


class Tabs(MUIContainerBase[TabsProps, MUIComponentType]):

    @dataclasses.dataclass
    class ChildDef:
        tabDefs: list["TabDef"]
        # components before tab list
        before: Undefined | list[Component] = undefined
        # components after tab list
        after: Undefined | list[Component] = undefined

    def __init__(self,
                 tab_defs: list["TabDef"],
                 init_value: str | None = None,
                 before: list[Component] | None = None,
                 after: list[Component] | None = None) -> None:
        all_values = [x.value for x in tab_defs]
        cdef = Tabs.ChildDef(tab_defs)
        if before is not None:
            cdef.before = before
        if after is not None:
            cdef.after = after
        assert len(all_values) == len(set(all_values)), "values must be unique"
        super().__init__(UIType.Tabs,
                         TabsProps,
                         cdef,
                         allowed_events=[
                             FrontendEventType.Change,
                         ])
        if init_value is not None:
            assert init_value in all_values
            self.props.value = init_value
        else:
            self.props.value = all_values[0]

        self.event_change = self._create_event_slot(FrontendEventType.Change)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    def state_change_callback(
            self,
            value: str,
            type: ValueType = FrontendEventType.Change.value):
        self.props.value = value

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
                                           is_sync=is_sync,
                                           sync_status_first=False,
                                           change_status=False)

    @property
    def childs_complex(self):
        assert isinstance(self._child_structure, Tabs.ChildDef)
        return self._child_structure

    async def update_tab_props(self, index: int, props: dict[str, Any]):
        # do validation
        if "label" not in props:
            props["label"] = self.childs_complex.tabDefs[index].label
        if "value" not in props:
            props["value"] = self.childs_complex.tabDefs[index].value
        props["component"] = self.childs_complex.tabDefs[index].component
        TabDef(**props)
        for k, v in props.items():
            setattr(self.childs_complex.tabDefs[index], k, v)
        await self.update_childs_complex()

    async def set_value(self, value: str):
        assert value in [x.value for x in self.childs_complex.tabDefs]
        await self.send_and_wait(self.update_event(value=value))


@dataclasses.dataclass
class AllotmentProps(ContainerBaseProps):
    defaultSizes: list[NumberType] | Undefined = undefined
    maxSize: NumberType | Undefined = undefined
    minSize: NumberType | Undefined = undefined
    proportionalLayout: bool | Undefined = undefined
    separator: bool | Undefined = undefined
    snap: bool | Undefined = undefined
    vertical: bool | Undefined = undefined
    visibles: list[bool] | Undefined = undefined


class Allotment(MUIContainerBase[AllotmentProps, MUIComponentType]):

    @dataclasses.dataclass
    class Pane:
        component: Component
        maxSize: NumberType | Undefined = undefined
        minSize: NumberType | Undefined = undefined
        priority: NumberType | Undefined = undefined
        preferredSize: ValueType | Undefined = undefined
        snap: bool | Undefined = undefined
        visible: bool | Undefined = undefined

    @dataclasses.dataclass
    class ChildDef:
        paneDefs: list["Allotment.Pane"]

    def __init__(self, children: "LayoutType | Allotment.ChildDef") -> None:
        if not isinstance(children, Allotment.ChildDef):
            if isinstance(children, Sequence):
                children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.Allotment, AllotmentProps, children, False)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    @property
    def childs_complex(self):
        assert isinstance(self._child_structure, Allotment.ChildDef)
        return self._child_structure

    def update_pane_props_event(self, index: int, props: dict[str, Any]):
        # do validation
        props["component"] = self.childs_complex.paneDefs[index].component
        Allotment.Pane(**props)
        for k, v in props.items():
            setattr(self.childs_complex.paneDefs[index], k, v)
        return self.update_childs_complex_event()

    async def update_pane_props(self, index: int, props: dict[str, Any]):
        return await self.send_and_wait(
            self.update_pane_props_event(index, props))

    async def update_panes_props(self, index_to_props: dict[int, dict[str,
                                                                      Any]]):
        for index, props in index_to_props.items():
            props["component"] = self.childs_complex.paneDefs[index].component
            Allotment.Pane(**props)
            for k, v in props.items():
                setattr(self.childs_complex.paneDefs[index], k, v)
        return await self.send_and_wait(self.update_childs_complex_event())


@dataclasses.dataclass
class FlexLayoutFontProps:
    size: str | Undefined = undefined
    family: str | Undefined = undefined
    style: str | Undefined = undefined
    weight: str | Undefined = undefined


@dataclasses.dataclass
class FlexLayoutProps(ContainerBaseProps):
    modelJson: Any | Undefined = undefined
    # model change save debounce.
    debounce: NumberType | Undefined = undefined
    font: FlexLayoutFontProps | Undefined = undefined
    allowedDndTypes: list[str] | Undefined = undefined
    tabNameKey: str | Undefined = undefined


class FlexLayout(MUIContainerBase[FlexLayoutProps, MUIComponentType]):
    """TODO currently we can't programatically configure FlexLayout
    after it's been initialized. After init, we only support dnd to add new component
    from other components.

    TODO support add new tab to a tabset.
    FL.HBox([
        component/tab/tabset,
        FL.HBox([

        ])
    ])
    """

    class Row:

        def __init__(self,
                     children: list["FlexLayout.Row | FlexLayout.TabSet | FlexLayout.Tab"],
                     weight: NumberType = 100) -> None:
            new_children: list["FlexLayout.Row" | "FlexLayout.TabSet"] = []
            for c in children:
                if isinstance(c, FlexLayout.Tab):
                    new_children.append(FlexLayout.TabSet([c]))
                elif isinstance(c, (FlexLayout.TabSet, FlexLayout.Row)):
                    new_children.append(c)
                else:
                    assert not isinstance(c,
                                          (FlexLayout.HBox, FlexLayout.VBox))
                    new_children.append(FlexLayout.TabSet([c]))
            self.children = new_children
            self.weight = weight

        def get_components(self):
            res: list[MUIComponentType] = []
            for c in self.children:
                res.extend(c.get_components())
            return res

        def get_model_dict(self):
            return {
                "type": "row",
                "weight": self.weight,
                "children": [c.get_model_dict() for c in self.children]
            }

    class TabSet:

        def __init__(self,
                     children: list["MUIComponentType | FlexLayout.Tab"],
                     weight: NumberType = 100) -> None:
            new_children: list[FlexLayout.Tab] = []
            for c in children:
                if isinstance(c, FlexLayout.Tab):
                    new_children.append(c)
                else:
                    new_children.append(FlexLayout.Tab(c))
            self.children = new_children
            self.weight = weight

        def get_model_dict(self):
            return {
                "type": "tabset",
                "weight": self.weight,
                "children": [c.get_model_dict() for c in self.children]
            }

        def get_components(self):
            res: list[MUIComponentType] = []
            for c in self.children:
                res.append(c.comp)
            return res

    class Tab:

        def __init__(self,
                     comp: MUIComponentType,
                     name: str | None = None) -> None:
            self.comp = comp
            if name is None:
                name = type(comp).__name__
            self.name = name

        def get_model_dict(self):
            assert self.comp._flow_uid is not None
            comp_last_uid = self.comp._flow_uid.parts[-1]
            return {
                "type": "tab",
                "id": comp_last_uid,
                "name": self.name,
                "component": "app",
                "config": {
                    "uid": self.comp._flow_uid_encoded
                }
            }

    class HBox:
        """will be parsed to row/tab/tabset
        """

        def __init__(self,
                     children: list["FlexLayout.Row | FlexLayout.TabSet | FlexLayout.Tab | FlexLayout.HBox | FlexLayout.VBox | MUIComponentType"],
                     weight: NumberType = 100) -> None:
            self.children = children
            self.weight = weight

    class VBox:
        """will be parsed to row/tab/tabset
        """

        def __init__(self,
                     children: list["FlexLayout.Row | FlexLayout.TabSet | FlexLayout.Tab | FlexLayout.HBox | FlexLayout.VBox | MUIComponentType"],
                     weight: NumberType = 100) -> None:
            self.children = children
            self.weight = weight

    @staticmethod
    def _parse_init_children_recursive(
            children: "MUIComponentType | FlexLayout.HBox | FlexLayout.VBox | FlexLayout.Row | FlexLayout.TabSet | FlexLayout.Tab",
            level: int = 0):
        if not isinstance(children, (FlexLayout.HBox, FlexLayout.VBox)):
            return children
        if level % 2 == 0:
            # row
            if isinstance(children, FlexLayout.HBox):
                new_children = []
                for c in children.children:
                    new_children.append(
                        FlexLayout._parse_init_children_recursive(
                            c, level + 1))
                return FlexLayout.Row(new_children, children.weight)
            else:
                new_children = []
                for c in children.children:
                    new_children.append(
                        FlexLayout._parse_init_children_recursive(
                            c, level + 2))
                return FlexLayout.Row([FlexLayout.Row(new_children)],
                                      children.weight)
        else:
            # tabset
            if isinstance(children, FlexLayout.VBox):
                new_children = []
                for c in children.children:
                    new_children.append(
                        FlexLayout._parse_init_children_recursive(
                            c, level + 1))
                return FlexLayout.Row(new_children, children.weight)
            else:
                new_children = []
                for c in children.children:
                    new_children.append(
                        FlexLayout._parse_init_children_recursive(
                            c, level + 2))
                return FlexLayout.Row([FlexLayout.Row(new_children)],
                                      children.weight)

    @staticmethod
    def _parse_init_children(children: "FlexLayout.HBox | FlexLayout.VBox",
                             level: int = 0):
        if level % 2 == 0:
            # row
            if isinstance(children, FlexLayout.HBox):
                new_children = []
                for c in children.children:
                    new_children.append(
                        FlexLayout._parse_init_children_recursive(
                            c, level + 1))
                return FlexLayout.Row(new_children, children.weight)
            else:
                new_children = []
                for c in children.children:
                    new_children.append(
                        FlexLayout._parse_init_children_recursive(
                            c, level + 2))
                return FlexLayout.Row([FlexLayout.Row(new_children)],
                                      children.weight)
        else:
            # tabset
            if isinstance(children, FlexLayout.VBox):
                new_children = []
                for c in children.children:
                    new_children.append(
                        FlexLayout._parse_init_children_recursive(
                            c, level + 1))
                return FlexLayout.Row(new_children, children.weight)
            else:
                new_children = []
                for c in children.children:
                    new_children.append(
                        FlexLayout._parse_init_children_recursive(
                            c, level + 2))
                return FlexLayout.Row([FlexLayout.Row(new_children)],
                                      children.weight)

    def __init__(
        self,
        children: "list[FlexLayout.Row | FlexLayout.TabSet] | FlexLayout.Row | FlexLayout.TabSet | FlexLayout.Tab | FlexLayout.HBox | FlexLayout.VBox | MUIComponentType"
    ) -> None:
        events = [
            FrontendEventType.ComplexLayoutCloseTab,
            FrontendEventType.ComplexLayoutSelectTab,
            FrontendEventType.ComplexLayoutSelectTabSet,
            FrontendEventType.ComplexLayoutTabReload,
            FrontendEventType.ComplexLayoutStoreModel,
            FrontendEventType.Drop,
        ]
        if isinstance(children, FlexLayout.Row):
            self._init_children_row = children
        elif isinstance(children, FlexLayout.TabSet):
            self._init_children_row = FlexLayout.Row([children])
        elif isinstance(children, FlexLayout.Tab):
            self._init_children_row = FlexLayout.Row(
                [FlexLayout.TabSet([children])])
        elif isinstance(children, (FlexLayout.HBox, FlexLayout.VBox)):
            self._init_children_row = FlexLayout._parse_init_children(children)
        elif isinstance(children, Sequence):
            self._init_children_row = FlexLayout._parse_init_children(
                FlexLayout.HBox([*children]))
        else:
            self._init_children_row = FlexLayout.Row(
                [FlexLayout.TabSet([children])])
        comp_children = self._init_children_row.get_components()
        # we must generate uuid here because tab in FlexLayout need to have same id with component uid
        comp_children_dict = {str(uuid.uuid4()): v for v in comp_children}

        super().__init__(UIType.FlexLayout,
                         FlexLayoutProps,
                         comp_children_dict,
                         False,
                         allowed_events=[x.value for x in events])

        self.register_event_handler(
            FrontendEventType.ComplexLayoutStoreModel.value,
            self._on_save_model)

        self.event_close_tab = self._create_event_slot(
            FrontendEventType.ComplexLayoutCloseTab)
        self.event_select_tab = self._create_event_slot(
            FrontendEventType.ComplexLayoutSelectTab)
        self.event_select_tabset = self._create_event_slot(
            FrontendEventType.ComplexLayoutSelectTabSet)
        self.event_drop = self._create_event_slot(FrontendEventType.Drop)
        self.event_reload = self._create_event_slot(
            FrontendEventType.ComplexLayoutTabReload)

    def _on_save_model(self, model):
        self.props.modelJson = model

    def get_props_dict(self):
        res = super().get_props_dict()
        # we delay init model here because we need
        # to wait for all components to be initialized
        # to get uid of child components.
        if isinstance(self.props.modelJson, Undefined):
            res["modelJson"] = {
                "global": {
                    "tabEnableClose": True
                },
                "borders": [],
                "layout": self._init_children_row.get_model_dict()
            }
        return res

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
                                           sync_status_first=False,
                                           is_sync=is_sync,
                                           sync_state_after_change=False,
                                           change_status=False)

@dataclasses.dataclass
class DockViewLayoutProps(ContainerBaseProps):
    modelJson: Any | Undefined = undefined
    # model change save debounce.
    debounce: NumberType | Undefined = undefined
    allowedDndTypes: list[str] | Undefined = undefined
    # when you drop a item, we will look for tab name (title) by `dragData[tabNameKey]`
    # if you provide `tabNameKey`.
    tabNameKey: str | Undefined = undefined
    # when you drop a item, we will look for tab id by `dragData[tabIdKey]`
    # if you provide `tabIdKey`. otherwise use uuidv4 to generate a id.
    tabIdKey: str | Undefined = undefined


class DockViewLayout(MUIContainerBase[DockViewLayoutProps, MUIComponentType]):
    def __init__(
        self,
    ) -> None:
        events = [
            FrontendEventType.ComplexLayoutCloseTab,
            FrontendEventType.ComplexLayoutSelectTab,
            FrontendEventType.ComplexLayoutSelectTabSet,
            FrontendEventType.ComplexLayoutTabReload,
            FrontendEventType.ComplexLayoutStoreModel,
            FrontendEventType.Drop,
        ]
        super().__init__(UIType.DockViewLayout,
                         DockViewLayoutProps,
                         {},
                         False,
                         allowed_events=[x.value for x in events])

        self.register_event_handler(
            FrontendEventType.ComplexLayoutStoreModel.value,
            self._on_save_model)

        self.event_close_tab = self._create_event_slot(
            FrontendEventType.ComplexLayoutCloseTab)
        self.event_select_tab = self._create_event_slot(
            FrontendEventType.ComplexLayoutSelectTab)
        self.event_select_tabset = self._create_event_slot(
            FrontendEventType.ComplexLayoutSelectTabSet)
        self.event_drop = self._create_event_slot(FrontendEventType.Drop)
        self.event_reload = self._create_event_slot(
            FrontendEventType.ComplexLayoutTabReload)

    def _on_save_model(self, model):
        self.props.modelJson = model

    def get_props_dict(self):
        res = super().get_props_dict()
        return res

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
                                           sync_status_first=False,
                                           is_sync=is_sync,
                                           sync_state_after_change=False,
                                           change_status=False)

@dataclasses.dataclass
class CircularProgressProps(MUIFlexBoxProps):
    value: NumberType | Undefined = undefined
    withLabel: Undefined | bool = undefined
    labelColor: Undefined | str = undefined
    muiColor: _BtnGroupColor | Undefined = undefined
    labelVariant: _TypographyVarient | Undefined = undefined
    size: Undefined | str | NumberType = undefined
    variant: Undefined | Literal["determinate", "indeterminate"] = undefined
    thickness: Undefined | NumberType = undefined


class CircularProgress(MUIComponentBase[CircularProgressProps]):

    def __init__(self,
                 init_value: NumberType | Undefined = undefined) -> None:
        super().__init__(UIType.CircularProgress, CircularProgressProps)
        self.props.value = init_value

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    async def update_value(self, value: NumberType):
        value = min(max(value, 0), 100)
        await self.send_and_wait(self.update_event(value=value))


@dataclasses.dataclass
class LinearProgressProps(MUIFlexBoxProps):
    value: NumberType | Undefined = undefined
    valueBuffer: NumberType | Undefined = undefined
    withLabel: Undefined | bool = undefined
    labelColor: Undefined | str = undefined
    muiColor: _BtnGroupColor | Undefined = undefined
    labelVariant: _TypographyVarient | Undefined = undefined
    variant: Undefined | Literal["determinate", "indeterminate", "buffer", "query"] = undefined


class LinearProgress(MUIComponentBase[LinearProgressProps]):

    def __init__(
        self,
        init_value: NumberType | Undefined = undefined,
    ) -> None:
        super().__init__(UIType.LinearProgress, LinearProgressProps)
        self.props.value = init_value

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    async def update_value(self, value: NumberType):
        value = min(max(value, 0), 100)
        await self.send_and_wait(self.update_event(value=value))


@dataclasses.dataclass
class JsonViewerProps(BasicProps):
    data: Any = None


class JsonViewer(MUIComponentBase[JsonViewerProps]):

    def __init__(
        self,
        init_data: Any = None,
    ) -> None:
        super().__init__(UIType.JsonViewer, JsonViewerProps)
        self.props.data = init_data

    async def write(self, data: Any):
        await self.send_and_wait(self.update_event(data=data))

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

@dataclasses.dataclass
class JsonEditorProps(JsonViewerProps):
    restrictEdit: Undefined | bool = undefined
    restrictDelete: Undefined | bool = undefined
    restrictAdd: Undefined | bool = undefined
    restrictDrag: Undefined | bool = undefined
    indent: Undefined | int = undefined
    collapse: Undefined | bool | int = undefined
    rootName: Undefined | str = undefined
    containerProps: Undefined | FlexBoxProps = undefined

class JsonEditor(MUIComponentBase[JsonViewerProps]):

    def __init__(
        self,
        init_data: Any = None,
    ) -> None:
        super().__init__(UIType.JsonEditor, JsonViewerProps)
        self.props.data = init_data

    async def write(self, data: Any):
        await self.send_and_wait(self.update_event(data=data))

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

class JsonFastViewer(MUIComponentBase[JsonViewerProps]):

    def __init__(
        self,
        init_data: Any = None,
    ) -> None:
        super().__init__(UIType.JsonFastViewer, JsonViewerProps)
        self.props.data = init_data

    async def write(self, data: Any):
        await self.send_and_wait(self.update_event(data=data))

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

class _TreeControlType(enum.IntEnum):
    UpdateSubTree = 0
    ExpandAll = 1


@dataclasses.dataclass
class JsonLikeTreeFieldMap:
    name: Undefined | dict[str, str] = undefined
    typeStr: Undefined | dict[str, str] = undefined
    value: Undefined | dict[str, ValueType] = undefined


@dataclasses.dataclass
class JsonLikeTreePropsBase(MUIFlexBoxProps):
    tree: JsonLikeNode = dataclasses.field(
        default_factory=JsonLikeNode.create_dummy)
    multiSelect: Undefined | bool = undefined
    disableSelection: Undefined | bool = undefined
    ignoreRoot: Undefined | bool = undefined
    # useFastTree: Union[Undefined, bool] = undefined
    contextMenus: Undefined | list[MenuItem] = undefined
    fixedSize: Undefined | bool = undefined
    expansionIconTrigger: Undefined | bool = undefined
    showLazyExpandButton: Undefined | bool = undefined
    fieldMap: Undefined | JsonLikeTreeFieldMap = undefined


@dataclasses.dataclass
class JsonLikeTreeProps(JsonLikeTreePropsBase):
    disabledItemsFocusable: Undefined | bool = undefined
    rowSelection: list[str] = dataclasses.field(default_factory=list)
    expanded: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class TanstackJsonLikeTreeProps(JsonLikeTreePropsBase):
    rowSelection: dict[str, bool] = dataclasses.field(default_factory=dict)
    expanded: bool | dict[str, bool] = dataclasses.field(default_factory=dict)
    globalFilter: Undefined | str = undefined
    maxLeafRowFilterDepth: Undefined | int = undefined
    filterFromLeafRows: Undefined | bool = undefined
    # global filter only filter node.name by default
    # if filterNameTypeValue set to true, filter node.value as well
    filterNameTypeValue: Undefined | bool = undefined
    # when your tree id is UniqueTreeId, you can use FQN of tree id
    # instead of name during filtering. note that this only valid
    # when filterFromLeafRows is set.
    filterFQNAsName: Undefined | bool = undefined
    rowFilterMatchProps: Undefined | FlexBoxProps = undefined
    globalFilterContiguousOnly: Undefined | bool = undefined


T_tview_base_props = TypeVar("T_tview_base_props", bound=JsonLikeTreePropsBase)


@dataclasses.dataclass
class RawJsonLikeTreePropsBase(MUIFlexBoxProps):
    tree: dict[str, Any] | bytes = dataclasses.field(default_factory=dict)
    multiSelect: Undefined | bool = undefined
    disableSelection: Undefined | bool = undefined
    ignoreRoot: Undefined | bool = undefined
    # useFastTree: Union[Undefined, bool] = undefined
    contextMenus: Undefined | list[MenuItem] = undefined
    fixedSize: Undefined | bool = undefined
    expansionIconTrigger: Undefined | bool = undefined
    showLazyExpandButton: Undefined | bool = undefined
    fieldMap: Undefined | JsonLikeTreeFieldMap = undefined


@dataclasses.dataclass
class RawTanstackJsonLikeTreeProps(RawJsonLikeTreePropsBase):
    rowSelection: dict[str, bool] = dataclasses.field(default_factory=dict)
    expanded: bool | dict[str, bool] = dataclasses.field(default_factory=dict)
    globalFilter: Undefined | str = undefined
    maxLeafRowFilterDepth: Undefined | int = undefined
    filterFromLeafRows: Undefined | bool = undefined
    # global filter only filter node.name by default
    # if filterNameTypeValue set to true, filter node.value as well
    filterNameTypeValue: Undefined | bool = undefined
    # when your tree id is UniqueTreeId, you can use FQN of tree id
    # instead of name during filtering. note that this only valid
    # when filterFromLeafRows is set.
    filterFQNAsName: Undefined | bool = undefined
    rowFilterMatchProps: Undefined | FlexBoxProps = undefined
    globalFilterContiguousOnly: Undefined | bool = undefined


T_raw_tview_base_props = TypeVar("T_raw_tview_base_props",
                                 bound=RawJsonLikeTreePropsBase)


class JsonLikeTreeBase(MUIComponentBase[T_tview_base_props]):

    def __init__(self,
                 base_type: UIType,
                 prop_cls: type[T_tview_base_props],
                 tree: JsonLikeNode | None = None) -> None:
        if tree is None:
            tree = JsonLikeNode.create_dummy()
        tview_events = [
            FrontendEventType.Change.value,
            FrontendEventType.TreeItemSelectChange.value,
            FrontendEventType.TreeItemToggle.value,
            FrontendEventType.TreeLazyExpand.value,
            FrontendEventType.TreeItemFocus.value,
            FrontendEventType.TreeItemButton.value,
            FrontendEventType.ContextMenuSelect.value,
            FrontendEventType.TreeItemRename.value,
        ]
        super().__init__(base_type,
                         prop_cls,
                         allowed_events=tview_events,
                         json_only=True)
        self.props.tree = tree

        self.event_select = self._create_event_slot(
            FrontendEventType.TreeItemSelectChange)
        # selection/expand change
        self.event_change = self._create_event_slot(FrontendEventType.Change)

        self.event_toggle = self._create_event_slot(
            FrontendEventType.TreeItemToggle)
        self.event_lazy_expand = self._create_event_slot(
            FrontendEventType.TreeLazyExpand)
        self.event_focus = self._create_event_slot(
            FrontendEventType.TreeItemFocus)
        self.event_icon_button = self._create_event_slot(
            FrontendEventType.TreeItemButton)
        self.event_context_menu = self._create_event_slot(
            FrontendEventType.ContextMenuSelect)
        self.event_rename = self._create_event_slot(
            FrontendEventType.TreeItemRename)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    def _update_subtree_backend_recursive(self, root: JsonLikeNode,
                                          node: JsonLikeNode,
                                          parts: list[str]):
        if len(parts) == 1:
            root.children = list(
                map(lambda x: node if x.id == node.id else x, root.children))
            return root
        root.children = list(
            map(
                lambda x: self._update_subtree_backend_recursive(
                    x, node, parts[1:])
                if x.name == parts[0] else x, root.children))
        return root

    def _update_subtree_backend(self, node: JsonLikeNode):
        parts = node.id.parts
        if len(parts) == 1:
            if node.id == self.props.tree.id:
                self.props.tree = node
            return
        if parts[0] != self.props.tree.name:
            return

        return self._update_subtree_backend_recursive(self.props.tree, node,
                                                      parts[1:])

    async def update_subtree(self, node: JsonLikeNode):
        self._update_subtree_backend(node)
        return await self.send_and_wait(
            self.create_comp_event({
                "type": _TreeControlType.UpdateSubTree,
                "tree": node,
            }))

    def get_all_expandable_node_ids(self, nodes: list[JsonLikeNode]):
        res: list[str] = []
        stack: list[JsonLikeNode] = nodes.copy()
        while stack:
            node = stack.pop()
            if node.children:
                res.append(node.id.uid_encoded)
                stack.extend(node.children)
        return res


class JsonLikeTree(JsonLikeTreeBase[JsonLikeTreeProps]):

    def __init__(self, tree: JsonLikeNode | None = None) -> None:
        super().__init__(UIType.JsonLikeTreeView, JsonLikeTreeProps, tree)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls, json_only=True)

    async def update_tree(self, tree: JsonLikeNode):
        await self.send_and_wait(self.update_event(tree=tree))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=False,
                                           change_status=False,
                                           is_sync=is_sync)

    def state_change_callback(
            self,
            value,
            type: ValueType = FrontendEventType.TreeItemSelectChange.value):
        # this only triggered when dialog closed, so we always set
        # open to false.
        if type == FrontendEventType.TreeItemSelectChange:
            self.prop(rowSelection=value)
        elif type == FrontendEventType.TreeItemExpandChange:
            self.prop(expanded=value)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["rowSelection"] = self.props.rowSelection
        res["expanded"] = self.props.expanded
        return res

    def get_tree_update_event_with_expand(self, new_tree: JsonLikeNode,
                                          expands: list[JsonLikeNode]):
        all_expandable = self.get_all_expandable_node_ids(expands)
        return self.update_event(tree=new_tree, expanded=all_expandable)

    async def select(self, ids: list[str]):
        await self.send_and_wait(self.update_event(rowSelection=ids))

    async def expand_all(self, use_comp_event: bool = False):
        if self.props.ignoreRoot == True:
            all_expandable = self.get_all_expandable_node_ids(
                self.props.tree.children)
        else:
            all_expandable = self.get_all_expandable_node_ids(
                [self.props.tree])
        if use_comp_event:
            self.props.expanded = all_expandable
            return await self.send_and_wait(
                self.create_comp_event({
                    "type": _TreeControlType.ExpandAll,
                }))
        else:
            return await self.send_and_wait(
                self.update_event(expanded=all_expandable))


class TanstackJsonLikeTree(JsonLikeTreeBase[TanstackJsonLikeTreeProps]):

    def __init__(self, tree: JsonLikeNode | None = None) -> None:
        super().__init__(UIType.TanstackJsonLikeTreeView,
                         TanstackJsonLikeTreeProps, tree)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    async def update_tree(self, tree: JsonLikeNode):
        await self.send_and_wait(self.update_event(tree=tree))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        # select and expand event may received at the same time,
        # so we can't change status here.
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=False,
                                           change_status=False,
                                           is_sync=is_sync)

    def state_change_callback(
            self,
            value,
            type: ValueType = FrontendEventType.TreeItemSelectChange.value):
        # this only triggered when dialog closed, so we always set
        # open to false.
        if type == FrontendEventType.TreeItemSelectChange:
            self.prop(rowSelection=value)
        elif type == FrontendEventType.TreeItemExpandChange:
            self.prop(expanded=value)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["rowSelection"] = self.props.rowSelection
        res["expanded"] = self.props.expanded
        return res

    async def select(self, ids: list[str]):
        await self.send_and_wait(
            self.update_event(rowSelection={k: True
                                            for k in ids}))

    async def expand_all(self, use_comp_event: bool = False):
        if self.props.ignoreRoot == True:
            all_expandable = self.get_all_expandable_node_ids(
                self.props.tree.children)
        else:
            all_expandable = self.get_all_expandable_node_ids(
                [self.props.tree])
        if use_comp_event:
            self.props.expanded = {k: True for k in all_expandable}
            return await self.send_and_wait(
                self.create_comp_event({
                    "type": _TreeControlType.ExpandAll,
                }))
        else:
            return await self.send_and_wait(
                self.update_event(expanded={k: True
                                            for k in all_expandable}))

    def get_tree_update_event_with_expand(self, new_tree: JsonLikeNode,
                                          expands: list[JsonLikeNode]):
        all_expandable = self.get_all_expandable_node_ids(expands)
        return self.update_event(tree=new_tree,
                                 expanded={k: True
                                           for k in all_expandable})

    async def clear(self):
        """clear the tree, set tree to empty dict"""
        await self.send_and_wait(self.update_event(tree=JsonLikeNode.create_dummy(), expanded={}))

class RawJsonLikeTreeBase(MUIComponentBase[T_raw_tview_base_props]):

    def __init__(self,
                 base_type: UIType,
                 prop_cls: type[T_raw_tview_base_props],
                 tree: dict | None = None) -> None:
        if tree is None:
            tree = JsonLikeNode.create_dummy_dict()
        tview_events = [
            FrontendEventType.Change.value,
            FrontendEventType.TreeItemSelectChange.value,
            FrontendEventType.TreeItemToggle.value,
            FrontendEventType.TreeLazyExpand.value,
            FrontendEventType.TreeItemFocus.value,
            FrontendEventType.TreeItemButton.value,
            FrontendEventType.ContextMenuSelect.value,
            FrontendEventType.TreeItemRename.value,
        ]
        super().__init__(base_type,
                         prop_cls,
                         allowed_events=tview_events)
        self.props.tree = tree

        self.event_select = self._create_event_slot(
            FrontendEventType.TreeItemSelectChange)
        # selection/expand change
        self.event_change = self._create_event_slot(FrontendEventType.Change)

        self.event_toggle = self._create_event_slot(
            FrontendEventType.TreeItemToggle)
        self.event_lazy_expand = self._create_event_slot(
            FrontendEventType.TreeLazyExpand)
        self.event_focus = self._create_event_slot(
            FrontendEventType.TreeItemFocus)
        self.event_icon_button = self._create_event_slot(
            FrontendEventType.TreeItemButton)
        self.event_context_menu = self._create_event_slot(
            FrontendEventType.ContextMenuSelect)
        self.event_rename = self._create_event_slot(
            FrontendEventType.TreeItemRename)

    @override
    def get_props_dict(self) -> dict[str, Any]:
        # we assume the dict is valid and json serializable
        # so we override standard as_dict to avoid expensive nested asdict
        tree_data = self.props.tree
        self.props.tree = {}
        res = super().get_props_dict()
        self.props.tree = tree_data
        res["tree"] = tree_data
        return res

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    def get_all_expandable_node_ids(self, nodes: list[dict]):
        res: list[str] = []
        stack: list[dict] = nodes.copy()
        while stack:
            node = stack.pop()
            if node.get("children"):
                res.append(node["id"])
                stack.extend(node["children"])
        return res


class RawTanstackJsonLikeTree(RawJsonLikeTreeBase[RawTanstackJsonLikeTreeProps]
                              ):
    """Same as json like tree but use raw dict instead of JsonLikeNode.
    faster, but no validation and no unique-tree-id support, you must
    deal with tree id by yourself.

    check fields of JsonLikeNode for supported fields of raw tree dict.
    e.g.
    tree = {
        "id": "root", # must be str
        "name": "root", # must be str
        "type": mui.JsonLikeType.Object.value, # must be value of enum `JsonLikeType`
        "value": "root", # any type or undefined
    }

    **WARNING**: you must ensure tree is json serializable, dataclass fields in JsonLikeNode
    must be converted to dict by user for performance reason, we don't provide any check
    and auto conversion in this component.
    """

    def __init__(self, tree: dict | None = None) -> None:
        super().__init__(UIType.TanstackJsonLikeTreeView,
                         RawTanstackJsonLikeTreeProps, tree)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls,
                                       ensure_json_keys=["tree"])

    async def handle_event(self, ev: Event, is_sync: bool = False):
        # select and expand event may received at the same time,
        # so we can't change status here.
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=False,
                                           change_status=False,
                                           is_sync=is_sync)

    def state_change_callback(
            self,
            value,
            type: ValueType = FrontendEventType.TreeItemSelectChange.value):
        # this only triggered when dialog closed, so we always set
        # open to false.
        if type == FrontendEventType.TreeItemSelectChange:
            self.prop(rowSelection=value)
        elif type == FrontendEventType.TreeItemExpandChange:
            self.prop(expanded=value)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["rowSelection"] = self.props.rowSelection
        res["expanded"] = self.props.expanded
        return res

    async def select(self, ids: list[str]):
        await self.send_and_wait(
            self.update_event(rowSelection={k: True
                                            for k in ids}))

    async def expand_all(self, use_comp_event: bool = False):
        tree_root = self.props.tree
        if isinstance(tree_root, bytes):
            raise ValueError("expand all not supported for binary data")
        assert isinstance(tree_root, dict)
        if self.props.ignoreRoot == True:
            all_expandable = self.get_all_expandable_node_ids(
                tree_root["children"])
        else:
            all_expandable = self.get_all_expandable_node_ids([tree_root])
        if use_comp_event:
            self.props.expanded = {k: True for k in all_expandable}
            return await self.send_and_wait(
                self.create_comp_event({
                    "type": _TreeControlType.ExpandAll,
                }))
        else:
            return await self.send_and_wait(
                self.update_event(expanded={k: True
                                            for k in all_expandable}))


class ControlNodeType(enum.IntEnum):
    Number = 0
    RangeNumber = 1
    Bool = 2
    Select = 3
    String = 4
    Folder = 5
    Vector2 = 6
    VectorN = 7
    ColorRGB = 8
    ColorRGBA = 9
    Autocomplete = 10


@dataclasses.dataclass
class ControlColorRGB:
    r: NumberType
    g: NumberType
    b: NumberType


@dataclasses.dataclass
class ControlColorRGBA(ControlColorRGB):
    a: float


@dataclasses.dataclass
class ControlNode:
    id: str
    name: str
    type: int
    value: Undefined | NumberType | bool | str | ControlColorRGBA | Vector3Type | list[NumberType] = undefined
    children: "list[ControlNode]" = dataclasses.field(default_factory=list)
    # for range
    min: Undefined | NumberType = undefined
    max: Undefined | NumberType = undefined
    step: Undefined | NumberType = undefined

    # for select
    selects: Undefined | list[tuple[str, ValueType]] = undefined
    # for string
    rows: Undefined | bool | int = undefined

    alias: Undefined | str = undefined
    # for vectorN
    count: Undefined | int = undefined
    isInteger: Undefined | bool = undefined


@dataclasses.dataclass
class SimpleControlsItem:
    type: int
    value: Undefined | NumberType | bool | str | ControlColorRGBA | Vector3Type | list[NumberType] = undefined
    # for range
    min: Undefined | NumberType = undefined
    max: Undefined | NumberType = undefined
    step: Undefined | NumberType = undefined
    # for select
    selects: Undefined | list[tuple[str, ValueType]] = undefined
    # for string
    rows: Undefined | bool | int = undefined
    # for vectorN
    count: Undefined | int = undefined
    isInteger: Undefined | bool = undefined
    tooltip: Undefined | str = undefined


@dataclasses.dataclass
class SimpleControlsProps(MUIFlexBoxProps):
    tree: list[JsonLikeNode] = dataclasses.field(default_factory=list)
    contextMenus: Undefined | list[MenuItem] = undefined
    reactKey: Undefined | str = undefined
    variant: Undefined | Literal["mui", "native"] = undefined  # mui by default
    controlled: Undefined | bool = undefined  # True by default
    expanded: bool | dict[str, bool] = dataclasses.field(default_factory=dict)
    rootExcludedIds: Undefined | list[str] = undefined

class SimpleControls(MUIComponentBase[SimpleControlsProps]):

    def __init__(self,
                 callback: Callable[[tuple[str, Any]], _CORO_NONE] | None = None,
                 init: list[JsonLikeNode] | None = None) -> None:
        super().__init__(UIType.SimpleControls,
                         SimpleControlsProps,
                         allowed_events=[FrontendEventType.Change.value])
        if init is not None:
            self.props.tree = init
        if callback is not None:
            self.register_event_handler(FrontendEventType.Change.value,
                                        callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    async def handle_event(self, ev: Event, is_sync: bool = False):
        sync_state = True
        if ev.type == FrontendEventType.TreeItemSelectChange.value:
            sync_state = False
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=False,
                                           sync_state_after_change=sync_state,
                                           change_status=False,
                                           is_sync=is_sync)

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["tree"] = self.props.tree
        res["expanded"] = self.props.expanded
        return res

    def state_change_callback(
            self,
            value: Any,
            type: ValueType = FrontendEventType.Change.value):
        if type == FrontendEventType.TreeItemSelectChange.value:
            # row selection in simple control is uncontrolled
            return
        if type == FrontendEventType.TreeItemExpandChange:
            self.prop(expanded=value)
            return
        controlled = False
        if isinstance(self.props.controlled, Undefined):
            controlled = True  # by default
        else:
            controlled = self.props.controlled
        if not controlled:
            return
        node_id = UniqueTreeIdForTree(value[0])
        parts = node_id.parts
        # locate node
        nodes = self.props.tree
        node = None
        for part in parts:
            found = False
            for n in nodes:
                if n.id.parts[-1] == part:
                    node = n
                    nodes = node.children
                    found = True
                    break
            if not found:
                raise ValueError(
                    f"node {node_id} not found, should not happen")
        if node is None:
            raise ValueError(f"node {node_id} not found, should not happen")
        node.get_userdata_typed(SimpleControlsItem).value = value[1]


@dataclasses.dataclass
class MUIVirtualizedBoxProps(MUIFlexBoxWithDndProps):
    pass


class VirtualizedBox(MUIContainerBase[MUIVirtualizedBoxProps,
                                      MUIComponentType]):
    """ flex box that use data list and data model component to render
    list of data with same UI components.
    """

    def __init__(self, children: LayoutType | None = None) -> None:
        if children is not None and isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}
        super().__init__(UIType.VirtualizedBox,
                         MUIVirtualizedBoxProps,
                         children,
                         allowed_events=ALL_POINTER_EVENTS)
        self.event_click = self._create_event_slot_noarg(
            FrontendEventType.Click)
        self.event_double_click = self._create_event_slot(
            FrontendEventType.DoubleClick)
        self.event_pointer_enter = self._create_event_slot(
            FrontendEventType.Enter)
        self.event_pointer_leave = self._create_event_slot(
            FrontendEventType.Leave)
        self.event_pointer_down = self._create_event_slot(
            FrontendEventType.Down)
        self.event_pointer_up = self._create_event_slot(FrontendEventType.Up)
        self.event_pointer_move = self._create_event_slot(
            FrontendEventType.Move)
        self.event_pointer_over = self._create_event_slot(
            FrontendEventType.Over)
        self.event_pointer_out = self._create_event_slot(FrontendEventType.Out)
        self.event_pointer_context_menu = self._create_event_slot(
            FrontendEventType.ContextMenu)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


class DataListControlType(enum.IntEnum):
    SetData = 0
    ScrollToIndex = 1
    OperateData = 2
    SetMiscData = 3

@dataclasses.dataclass
class MUIDataFlexBoxWithDndProps(MUIFlexBoxWithDndProps):
    # NOTE: dataList support None in frontend.
    dataList: list[Any] = dataclasses.field(default_factory=list)
    idKey: str = "id"
    virtualized: Undefined | bool = undefined
    # if fragment, all flexbox-related attrs and event handlers
    # are ignored
    variant: Undefined | Literal["default", "list", "fragment"] = undefined
    filter: Undefined | str = undefined
    filterKey: Undefined | str = undefined

    # for list only
    disablePadding: Undefined | bool = undefined
    dense: Undefined | bool = undefined
    divider: Undefined | bool = undefined
    disableGutters: Undefined | bool = undefined
    secondaryIconButtonProps: Undefined | list[IconButtonBaseProps] = undefined


@dataclasses.dataclass
class DataUpdate:
    index: int
    update: Any

_T = TypeVar("_T", bound=DataclassType)

class _DataListUpdateContext(Generic[_T]):
    def __init__(self, draft: _T, current_data_length: int):
        self._update_list: list[tuple[list[int] | int | None, list[DraftUpdateOp]]] = []
        self._already_has_none = False
        self._current_data_length = current_data_length
        self.draft = draft

    @contextlib.contextmanager
    def group(self, index: list[int] | int | None):
        if index is None:
            assert not self._already_has_none, "only one None index is allowed"
            self._already_has_none = True
        elif isinstance(index, int):
            assert index >= 0 and index < self._current_data_length, \
                f"index {index} out of range, current data length is {self._current_data_length}"
        else:
            for i in index:
                assert i >= 0 and i < self._current_data_length, \
                    f"index {i} out of range, current data length is {self._current_data_length}"
        with capture_draft_update() as ctx:
            yield
        self._update_list.append((index, ctx._ops))


class DataFlexBox(MUIContainerBase[MUIDataFlexBoxWithDndProps,
                                   MUIComponentType]):
    """ flex box that use data list and data model component to render
    list of data with same UI components.
    """

    @dataclasses.dataclass
    class ChildDef:
        component: Component

    def __init__(self,
                 children: Component,
                 init_data_list: list[Any] | None = None) -> None:
        super().__init__(
            UIType.DataFlexBox,
            MUIDataFlexBoxWithDndProps,
            DataFlexBox.ChildDef(children),
            allowed_events=[
                FrontendEventType.DataBoxSecondaryActionClick.value,
                FrontendEventType.Drop.value,
                FrontendEventType.DragCollect.value
            ] + list(ALL_POINTER_EVENTS))
        # backend events
        if init_data_list is not None:
            self.props.dataList = init_data_list
        self.event_item_changed = self._create_emitter_event_slot(
            FrontendEventType.DataItemChange)
        self.event_secondary_action_click = self._create_event_slot_noarg(
            FrontendEventType.DataBoxSecondaryActionClick)

        self.event_click = self._create_event_slot_noarg(
            FrontendEventType.Click)
        self.event_double_click = self._create_event_slot(
            FrontendEventType.DoubleClick)
        self.event_pointer_enter = self._create_event_slot(
            FrontendEventType.Enter)
        self.event_pointer_leave = self._create_event_slot(
            FrontendEventType.Leave)
        self.event_pointer_down = self._create_event_slot(
            FrontendEventType.Down)
        self.event_pointer_up = self._create_event_slot(FrontendEventType.Up)
        self.event_pointer_move = self._create_event_slot(
            FrontendEventType.Move)
        self.event_pointer_over = self._create_event_slot(
            FrontendEventType.Over)
        self.event_pointer_out = self._create_event_slot(FrontendEventType.Out)
        self.event_pointer_context_menu = self._create_event_slot(
            FrontendEventType.ContextMenu)
        self.event_drag_collect = self._create_event_slot(
            FrontendEventType.DragCollect)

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
                                           sync_status_first=False,
                                           is_sync=is_sync)

    async def update_data(self, data_list: list[dict[str, Any]]):
        return await self.send_and_wait(self.update_event(dataList=data_list))

    async def update_data_in_index(self, index: int, updates: dict[str, Any]):
        return await self.update_datas_in_index([DataUpdate(index, updates)])

    async def update_datas_in_index(self, updates: list[DataUpdate]):
        for du in updates:
            self.props.dataList[du.index].update(du.update)
        return await self.send_and_wait(
            self.create_comp_event({
                "type":
                DataListControlType.SetData.value,
                "updates": [{
                    "index": x.index,
                    "update": x.update
                } for x in updates],
            }))

    @contextlib.asynccontextmanager
    async def draft_update(self, model_cls: type[_T]) -> AsyncGenerator[_DataListUpdateContext[_T], None]:
        assert dataclasses.is_pydantic_dataclass(model_cls), "only pydantic dataclass is supported"
        assert len(self.props.dataList) != 0, "data list is empty, can't use draft update"
        # validate DataclassType
        if dataclasses.is_dataclass(self.props.dataList[0]):
            assert isinstance(self.props.dataList[0], model_cls)
        else:
            model_cls(**self.props.dataList[0])
        draft = create_draft_type_only(model_cls)
        ctx = _DataListUpdateContext(draft, len(self.props.dataList))
        yield ctx
        none_index_ops: list[DraftUpdateOp] | None = None
        idx_to_ops: dict[int, list[DraftUpdateOp]] = {}
        for index, updates in ctx._update_list:
            if index is None:
                none_index_ops = updates
            elif isinstance(index, int):
                idx_to_ops[index] = updates
            else:
                for ind in index:
                    idx_to_ops[ind] = updates
        if none_index_ops is not None:
            for i in range(len(self.props.dataList)):
                if i not in idx_to_ops:
                    idx_to_ops[i] = none_index_ops
        for ind, updates in idx_to_ops.items():
            obj = self.props.dataList[ind]
            if dataclasses.is_dataclass(obj):
                apply_draft_update_ops(obj, updates)
            else:
                apply_draft_update_ops_to_json(obj, updates)
        updates = [{
            "index": x,
            "ops": [op.to_pfl_path_op().to_dict() for op in ops]
        } for x, ops in ctx._update_list]

        await self.send_and_wait(
            self.create_comp_event({
                "type":
                DataListControlType.OperateData.value,
                "updates": updates,
            }))

    async def _comp_bind_update_data(self, event: Event, prop_name: str):
        key = event.keys
        indexes = event.indexes
        assert not isinstance(key, Undefined) and not isinstance(
            indexes, Undefined)
        assert len(indexes) == 1, "update data list only supports single index"
        data = event.data
        data_item = self.props.dataList[indexes[0]]
        assert prop_name in data_item
        data_item[prop_name] = data
        await self.update_data_in_index(indexes[0], {prop_name: data})
        self.flow_event_emitter.emit(
            FrontendEventType.DataItemChange.value,
            Event(FrontendEventType.DataItemChange.value, (key, indexes[0]),
                  key, indexes))

    def bind_prop(self, comp: Component, prop_name: str):
        """bind a data prop with control component. no type check.
        **WARNING**: don't bind prop in nested data model component, you
        need to handle change event in nested template container
        by yourself.
        """
        if isinstance(comp, (Slider, BlenderSlider, _InputBaseComponent)):
            comp.props.value = undefined
            # assert isinstance(comp.value, Undefined), "slider and input must be uncontrolled."
        # TODO only support subset of all components
        if FrontendEventType.Change.value in comp._flow_allowed_events:
            # TODO change all control components to use value as its data prop name
            if "defaultValue" in comp._prop_field_names:
                comp.bind_fields(defaultValue=prop_name)
            elif "value" in comp._prop_field_names:
                comp.bind_fields(value=prop_name)
            elif "checked" in comp._prop_field_names:
                comp.bind_fields(checked=prop_name)
            comp.register_event_handler(FrontendEventType.Change.value,
                                        partial(self._comp_bind_update_data,
                                                prop_name=prop_name),
                                        simple_event=False)
        else:
            raise ValueError("only support components with change event")


class DataGridColumnSpecialType(enum.IntEnum):
    # master detail can't be used with expand.
    MasterDetail = 0
    Expand = 1
    Checkbox = 2
    Number = 3


@dataclasses.dataclass
class DataGridNumberCell:
    precision: Undefined | int = undefined
    fixed: Undefined | int = undefined
    fontSize: Undefined | ValueType = undefined
    color: Undefined | str = undefined
    fontFamily: Undefined | str = undefined


@dataclasses.dataclass
class DataGridColumnSpecialProps:
    NumberCell: Undefined | DataGridNumberCell = undefined


@dataclasses.dataclass
class DataGridColumnDef:
    """id resolution order: id -> accessorKey -> header
    accessorKey resolution order: accessorKey -> header
    """
    header: Undefined | str = undefined
    accessorKey: Undefined | str = undefined
    cell: Undefined | Component = undefined
    footer: Undefined | str = undefined
    id: Undefined | str = undefined
    columns: "list[DataGridColumnDef]" = dataclasses.field(
        default_factory=list)
    align: Undefined | Literal["center", "inherit", "justify", "left", "right"] = undefined
    editable: Undefined | bool = undefined
    specialType: Undefined | int = undefined
    width: Undefined | int = undefined
    editCell: Undefined | Component = undefined
    specialProps: Undefined | DataGridColumnSpecialProps = undefined

    def _id_resolution(self):
        id_resolu = self.id
        if isinstance(self.id, Undefined):
            if isinstance(self.accessorKey, Undefined):
                assert not isinstance(
                    self.header, Undefined
                ) and self.header != "", "you must provide a id or accessorKey if header is undefined or empty"
                id_resolu = self.header
            else:
                id_resolu = self.accessorKey
        else:
            id_resolu = self.id
        return id_resolu

    @model_validator(mode="after")
    def _check_id_header_accesskey_valid(self) -> Self:
        id_resolu = self._id_resolution()
        assert id_resolu != "", "id can't be empty"
        return self


@dataclasses.dataclass
class DataGridProxy(abc.ABC):
    numRows: int
    numColumns: int
    defaultData: dict[str, Any]
    currentRange: tuple[int, int] = (0, 0)
    currentDataList: list[dict[str,
                               Any]] = dataclasses.field(default_factory=list)

    @abc.abstractmethod
    async def fetch_data(self, start: int, end: int) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abc.abstractmethod
    def fetch_data_sync(self, start: int, end: int) -> list[dict[str, Any]]:
        raise NotImplementedError


@dataclasses.dataclass
class DataGridPropsBase:
    # proxy + lazy load for large dataset. only available with virtualization.
    # we can't put DataGridColumnDef here because
    # it may contain component.
    # WARNING when you use data proxy, id is set by us, not user,
    # it will be str(index) of your data list proxy.
    idKey: Undefined | str = undefined
    rowHover: Undefined | bool = undefined
    virtualized: Undefined | bool = undefined
    virtualizedInfScrolling: Undefined | bool = undefined
    enableRowSelection: Undefined | bool = undefined
    enableMultiRowSelection: Undefined | bool = False
    debugTable: Undefined | bool = undefined
    masterDetailUseFetch: Undefined | bool = undefined
    stickyHeader: Undefined | bool = undefined
    size: Undefined | Literal["small", "medium"] = undefined
    cellEdit: Undefined | bool = undefined
    rowSelection: Undefined | bool = undefined
    enableColumnFilter: Undefined | bool = undefined
    enableGlobalFilter: Undefined | bool = undefined
    globalFilter: Undefined | str = undefined
    fullWidth: Undefined | bool = undefined
    tableLayout: Undefined | Literal["auto", "fixed"] = undefined
    tableSxProps: Undefined | dict[str, Any] = undefined
    # one component for each header.
    # use mui.MatchCase to select real component by id.
    customHeaderDatas: Undefined | list[dict[str, Any]] = undefined
    customFooterDatas: Undefined | list[dict[str, Any]] = undefined
    externalCustomHeaderData: Undefined | bool = undefined
    externalCustomFooterData: Undefined | bool = undefined

    headerMenuItems: Undefined | list[MenuItem] = undefined
    tableContainerProps: Undefined | FlexBoxProps = undefined

@dataclasses.dataclass
class DataGridDataWithMisc:
    # when you need to specify header or footer data, you must use this instead of list.
    dataList: list[Any] = dataclasses.field(default_factory=list)
    headerDatas: Undefined | list[dict[str, Any]] = undefined
    footerDatas: Undefined | list[dict[str, Any]] = undefined

@dataclasses.dataclass
class DataGridProps(MUIFlexBoxProps, DataGridPropsBase):
    # proxy + lazy load for large dataset. only available with virtualization.
    # we can't put DataGridColumnDef here because
    # it may contain component.
    # WARNING when you use data proxy, id is set by us, not user,
    # it will be str(index) of your data list proxy.
    dataList: list[Any] | DataGridDataWithMisc = dataclasses.field(default_factory=list)

    @model_validator(mode='after')
    def _validator_post_root(self) -> Self:
        if isinstance(self.dataList, DataGridProxy):
            assert self.virtualized, "proxy mode only works with virtualized mode"
            assert self.dataList.numRows > 0 and self.dataList.numColumns > 0, "proxy mode must provide valid numRows and numColumns"
        return self


class DataGrid(MUIContainerBase[DataGridProps, MUIComponentType]):
    """data grid, it takes list of data (dict) and render them
    as table. note that this component don't use DataGrid in mui-X,
    it use Tanstack-Table + mui-Table based solution
    we support following pro features in mui-x DataGrid
    without commercial license: row virtualization,
    lazy loading, tree data, header filters and master
    detail.
    """

    @dataclasses.dataclass
    class ChildDef:
        columnDefs: list[DataGridColumnDef]
        masterDetail: Undefined | Component = undefined
        customHeaders: Undefined | list[Component] = undefined
        customFooters: Undefined | list[Component] = undefined
        # only available for no-virtual table.
        customPaginationFooters: Undefined | list[Component] = undefined

        @field_validator('columnDefs')
        def column_def_validator(cls, v: list[DataGridColumnDef]):
            id_set: set[str] = set()
            for cdef in v:
                id_resolu = cdef._id_resolution()
                assert id_resolu not in id_set, f"duplicate id {id_resolu}"
                id_set.add(id_resolu)
            return v

    ColumnDef: TypeAlias = DataGridColumnDef

    def __init__(
        self,
        column_def: list[DataGridColumnDef],
        init_data_list: list[dict[str, Any]] | DataGridDataWithMisc | None = None,
        master_detail: Undefined | Component = undefined,
        customHeaders: Undefined | list[Component] = undefined,
        customFooters: Undefined | list[Component] = undefined,
        customPaginationFooters: Undefined | list[Component] = undefined,
    ) -> None:
        super().__init__(
            UIType.DataGrid,
            DataGridProps,
            DataGrid.ChildDef(column_def, master_detail, customHeaders,
                              customFooters, customPaginationFooters),
            False,
            allowed_events=[
                FrontendEventType.DataGridFetchDetail.value,
                FrontendEventType.DataGridRowSelection.value,
                FrontendEventType.DataGridRowRangeChanged.value,
                FrontendEventType.DataGridProxyLazyLoadRange.value,
                FrontendEventType.ContextMenuSelect.value,
            ])
        # TODO check set_new_layout argument, it must be DataGrid.ChildDef
        if init_data_list is not None:
            self.props.dataList = init_data_list
        self.event_fetch_detail = self._create_event_slot(
            FrontendEventType.DataGridFetchDetail)
        self.event_row_selection = self._create_event_slot(
            FrontendEventType.DataGridRowSelection)
        self.event_header_menu_item_click = self._create_event_slot(
            FrontendEventType.ContextMenuSelect)

        # backend events
        self.event_item_changed = self._create_emitter_event_slot(
            FrontendEventType.DataItemChange)
        self.event_proxy_lazy_load = self._create_event_slot(
            FrontendEventType.DataGridProxyLazyLoadRange)

        self.event_before_mount.on_standard(self._proxy_init)
        self.event_proxy_lazy_load.on(self._data_lazy_load)

    def _proxy_init(self, event: Event):
        datalist = self.props.dataList
        idKey = "id"
        if not isinstance(self.props.idKey, Undefined):
            idKey = self.props.idKey
        if isinstance(datalist, DataGridProxy):
            length = datalist.numRows
            # fetch at least 10 item first
            init_data = datalist.fetch_data_sync(0, min(length, 10))
            for i, item in enumerate(init_data):
                item[idKey] = str(i)
            datalist.currentDataList = init_data
            datalist.currentRange = (0, len(init_data))
            # print(datalist)

    async def _data_lazy_load(self, range: tuple[int, int]):
        datalist = self.props.dataList
        idKey = "id"
        if not isinstance(self.props.idKey, Undefined):
            idKey = self.props.idKey
        if isinstance(datalist, DataGridProxy):
            data = await datalist.fetch_data(range[0], range[1])
            for i, item in enumerate(data):
                item[idKey] = str(i + range[0])
            datalist.currentDataList = data
            datalist.currentRange = range
            await self.send_and_wait(self.update_event(dataList=data))
            return data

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

    async def scroll_to_index(self, index: int):
        return await self.send_and_wait(
            self.create_comp_event({
                "type": DataListControlType.ScrollToIndex.value,
                "index": index,
            }))

    async def update_data_in_index(self, index: int, updates: dict[str, Any]):
        return await self.update_datas_in_index([DataUpdate(index, updates)])

    async def update_datas_in_index(self, updates: list[DataUpdate]):
        assert not isinstance(self.props.dataList,
                              DataGridProxy), "can't update data in proxy mode"
        if isinstance(self.props.dataList, DataGridDataWithMisc):
            real_data_list = self.props.dataList.dataList
        else:
            real_data_list = self.props.dataList
        for du in updates:
            real_data_list[du.index].update(du.update)
        return await self.send_and_wait(
            self.create_comp_event({
                "type":
                DataListControlType.SetData.value,
                "updates": [{
                    "index": x.index,
                    "update": x.update
                } for x in updates],
            }))

    async def update_misc_data(self, header_datas: list[dict[str, Any]] | None = None, footer_datas: list[dict[str, Any]] | None = None):
        if header_datas is None and footer_datas is None:
            return
        upd_ev: dict[str, Any] = {
            "type": DataListControlType.SetMiscData.value,
        }
        if header_datas is not None:
            upd_ev["headerDatas"] = header_datas
        if footer_datas is not None:
            upd_ev["footerDatas"] = footer_datas
        return await self.send_and_wait(
            self.create_comp_event(upd_ev))

    @contextlib.asynccontextmanager
    async def draft_update(self, model_cls: type[_T]) -> AsyncGenerator[_DataListUpdateContext[_T], None]:
        assert dataclasses.is_pydantic_dataclass(model_cls), "only pydantic dataclass is supported"
        assert not isinstance(self.props.dataList, DataGridProxy)
        if isinstance(self.props.dataList, DataGridDataWithMisc):
            real_data_list = self.props.dataList.dataList
        else:
            real_data_list = self.props.dataList
        assert len(real_data_list) != 0, "data list is empty, can't use draft update"
        # validate DataclassType
        if dataclasses.is_dataclass(real_data_list[0]):
            assert isinstance(real_data_list[0], model_cls)
        else:
            model_cls(**real_data_list[0])
        draft = create_draft_type_only(model_cls)
        ctx = _DataListUpdateContext(draft, len(real_data_list))
        yield ctx
        none_index_ops: list[DraftUpdateOp] | None = None
        idx_to_ops: dict[int, list[DraftUpdateOp]] = {}
        for index, updates in ctx._update_list:
            if index is None:
                none_index_ops = updates
            elif isinstance(index, int):
                idx_to_ops[index] = updates
            else:
                for ind in index:
                    idx_to_ops[ind] = updates
        if none_index_ops is not None:
            for i in range(len(real_data_list)):
                if i not in idx_to_ops:
                    idx_to_ops[i] = none_index_ops
        for ind, updates in idx_to_ops.items():
            obj = real_data_list[ind]
            if dataclasses.is_dataclass(obj):
                apply_draft_update_ops(obj, updates)
            else:
                apply_draft_update_ops_to_json(obj, updates)
        updates = [{
            "index": x,
            "ops": [op.to_pfl_path_op().to_dict() for op in ops]
        } for x, ops in ctx._update_list]

        await self.send_and_wait(
            self.create_comp_event({
                "type":
                DataListControlType.OperateData.value,
                "updates": updates,
            }))

    async def _comp_bind_update_data(self, event: Event, prop_name: str):
        assert not isinstance(self.props.dataList,
                              DataGridProxy), "can't update data in proxy mode"
        if isinstance(self.props.dataList, DataGridDataWithMisc):
            real_data_list = self.props.dataList.dataList
        else:
            real_data_list = self.props.dataList

        key = event.keys
        indexes = event.indexes
        # print(event, prop_name)
        assert not isinstance(key, Undefined) and not isinstance(
            indexes, Undefined)
        assert len(indexes) == 1, "update data list only supports single index"
        data = event.data
        data_item = real_data_list[indexes[0]]
        assert prop_name in data_item
        data_item[prop_name] = data
        await self.update_data_in_index(indexes[0], {prop_name: data})
        self.flow_event_emitter.emit(
            FrontendEventType.DataItemChange.value,
            Event(FrontendEventType.DataItemChange.value, (key, indexes[0]),
                  key, indexes))

    def bind_prop(self, comp: Component, prop_name: str):
        """bind a data prop with control component. no type check.
        """
        if isinstance(comp, (Slider, BlenderSlider, _InputBaseComponent)):
            comp.props.value = undefined
            # assert isinstance(comp.props.value, Undefined), "slider and input must be uncontrolled."
        if FrontendEventType.Change.value in comp._flow_allowed_events:
            # TODO change all control components to use value as its data prop name
            if "defaultValue" in comp._prop_field_names:
                comp.bind_fields(defaultValue=prop_name)
            elif "value" in comp._prop_field_names:
                comp.bind_fields(value=prop_name)
            elif "checked" in comp._prop_field_names:
                comp.bind_fields(checked=prop_name)
            comp.register_event_handler(FrontendEventType.Change.value,
                                        partial(self._comp_bind_update_data,
                                                prop_name=prop_name),
                                        simple_event=False)
        else:
            raise ValueError("only support components with change event")


@dataclasses.dataclass(config=dataclasses.PyDanticConfigForAnyObject)
class MatrixDataGridItem:
    array: np.ndarray
    columnOffset: int = 0

@dataclasses.dataclass
class MatrixDataGridDataWithMisc:
    # when you need to specify header or footer data, you must use this instead of list.
    dataList: dict[str, MatrixDataGridItem] = dataclasses.field(default_factory=dict)
    headerDatas: Undefined | list[dict[str, Any]] = undefined
    footerDatas: Undefined | list[dict[str, Any]] = undefined

@dataclasses.dataclass(config=dataclasses.PyDanticConfigForAnyObject)
class MatrixDataGridProps(MUIFlexBoxProps, DataGridPropsBase):
    # dict of matrix with same number of rows.
    dataList: MatrixDataGridDataWithMisc = dataclasses.field(default_factory=MatrixDataGridDataWithMisc)
    rowOffset: Undefined | int = undefined


class MatrixDataGrid(MUIContainerBase[MatrixDataGridProps, MUIComponentType]):
    """matrix data grid, it takes dict of np.ndarray.
    don't support data edit. it should only be used for matrix visualization.
    """
    ChildDef: TypeAlias = DataGrid.ChildDef
    ColumnDef: TypeAlias = DataGridColumnDef

    def __init__(
        self,
        column_def: DataGridColumnDef,
        init_data_list: dict[str, MatrixDataGridItem | np.ndarray],
        master_detail: Undefined | Component = undefined,
        customHeaders: Undefined | list[Component] = undefined,
        customFooters: Undefined | list[Component] = undefined,
        customHeaderDatas: Undefined | list[dict[str, Any]] = undefined,
        customFooterDatas: Undefined | list[dict[str, Any]] = undefined,
    ) -> None:
        super().__init__(
            UIType.MatrixDataGrid,
            MatrixDataGridProps,
            DataGrid.ChildDef([column_def], master_detail, customHeaders,
                              customFooters),
            False,
            allowed_events=[
                FrontendEventType.DataGridFetchDetail.value,
                FrontendEventType.DataGridRowSelection.value,
                FrontendEventType.DataGridRowRangeChanged.value,
                FrontendEventType.DataGridProxyLazyLoadRange.value,
                FrontendEventType.ContextMenuSelect.value,
            ])
        # TODO check set_new_layout argument, it must be DataGrid.ChildDef
        data_list: dict[str, MatrixDataGridItem] = {}
        for k, v in init_data_list.items():
            if isinstance(v, np.ndarray):
                data_list[k] = MatrixDataGridItem(v)
            else:
                data_list[k] = v
        self._check_data(data_list)
        self.props.dataList = MatrixDataGridDataWithMisc(dataList=data_list,
            headerDatas=customHeaderDatas, footerDatas=customFooterDatas)
        self.event_row_selection = self._create_event_slot(
            FrontendEventType.DataGridRowSelection)
        self.event_header_menu_item_click: EventSlot[tuple[
            str, str]] = self._create_event_slot(
                FrontendEventType.ContextMenuSelect)
        # backend events
        self.prop(customHeaderDatas=customHeaderDatas,
                  customFooterDatas=customFooterDatas)

    @staticmethod
    def _check_data(data_list: dict[str, MatrixDataGridItem]):
        assert len(data_list) > 0, "empty data list not allowed"
        init_shape: list[int] = []
        for k, v in data_list.items():
            assert isinstance(
                v, MatrixDataGridItem), "data must be MatrixDataGridItem"
            assert isinstance(v.array,
                              np.ndarray), "data must be MatrixDataGridItem"
            assert v.array.dtype != np.bool_ and v.array.dtype != np.float16, "bool, float16 and object dtype not supported"
            assert v.array.size > 0, "empty array not allowed"
            if not init_shape:
                init_shape = list(v.array.shape)
            else:
                if len(data_list) > 1:
                    assert len(v.array.shape) == len(
                        init_shape
                    ), "all matrix must have same number of dimensions"
                    assert list(v.array.shape[:-1]) == list(
                        init_shape[:-1]
                    ), f"all matrix must have same number of rows, {k} has {v.array.shape[:-1]} while others has {init_shape[:-1]}"

    @staticmethod
    def _check_data_np_dict(data_list: dict[str, np.ndarray]):
        data_list_items: dict[str, MatrixDataGridItem] = {}
        for k, v in data_list.items():
            if isinstance(v, np.ndarray):
                data_list_items[k] = MatrixDataGridItem(v)
            else:
                data_list_items[k] = v

        return MatrixDataGrid._check_data(data_list_items)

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

    @staticmethod
    def get_column_id(arr_key: str, column: int):
        return f"{arr_key}-{column}"

    async def scroll_to_index(self, index: int):
        return await self.send_and_wait(
            self.create_comp_event({
                "type": DataListControlType.ScrollToIndex.value,
                "index": index,
            }))


def flex_wrapper(obj: Any,
                 metas: list[ServFunctionMeta] | None = None,
                 reload_mgr: ObjectReloadManager | None = None):
    """wrap a object which define a layout function "tensorpc_flow_layout"
    enable simple layout creation for arbitrary object without inherit
    """
    # TODO watch added object in watchdog
    if metas is None:
        if reload_mgr is not None:
            metas = reload_mgr.query_type_method_meta(type(obj),
                                                      no_code=True,
                                                      include_base=True)
        else:
            metas = ReloadableDynamicClass.get_metas_of_regular_methods(
                type(obj), True, no_code=True)
    methods = FlowSpecialMethods(metas)
    if methods.create_layout is not None:
        fn = methods.create_layout.bind(obj)
        layout_flex = fn()
        assert isinstance(
            layout_flex, FlexBox
        ), f"create_layout must return a flexbox when use anylayout, {type(layout_flex)}"
        # set _flow_comp_def_path to this object
        layout_flex._flow_comp_def_path = _get_obj_def_path(obj)
        layout_flex._wrapped_obj = obj
        return layout_flex
    raise ValueError(
        f"wrapped object must define a zero-arg function with @marker.mark_create_layout and return a flexbox"
    )


def flex_preview_wrapper(obj: Any,
                         metas: list[ServFunctionMeta] | None = None,
                         reload_mgr: ObjectReloadManager | None = None):
    """wrap a object which define a layout function "tensorpc_flow_preview_layout"
    enable simple layout creation for arbitrary object without inherit
    """
    if metas is None:
        if reload_mgr is not None:
            metas = reload_mgr.query_type_method_meta(type(obj),
                                                      no_code=True,
                                                      include_base=True)
        else:
            metas = ReloadableDynamicClass.get_metas_of_regular_methods(
                type(obj), True, no_code=True)
    methods = FlowSpecialMethods(metas)
    if methods.create_preview_layout is not None:
        fn = methods.create_preview_layout.bind(obj)
        layout_flex = fn()
        assert isinstance(
            layout_flex, FlexBox
        ), f"create_preview_layout must return a flexbox when use anylayout, {type(layout_flex)}"
        # set _flow_comp_def_path to this object
        layout_flex._flow_comp_def_path = _get_obj_def_path(obj)
        layout_flex._wrapped_obj = obj
        return layout_flex
    raise ValueError(
        f"wrapped object must define a zero-arg function with @marker.mark_create_preview_layout and return a flexbox"
    )


@dataclasses.dataclass
class GridItemProps:
    i: str
    x: int
    y: int
    w: int
    h: int
    minW: Undefined | int = undefined
    maxW: Undefined | int = undefined
    minH: Undefined | int = undefined
    maxH: Undefined | int = undefined
    static: Undefined | bool = undefined
    isDraggable: Undefined | bool = undefined
    isResizable: Undefined | bool = undefined
    resizeHandles: Undefined | list[Literal["s", "w", "e", "n", "sw", "nw", "se", "ne"]] = undefined
    isBounded: Undefined | bool = undefined


@dataclasses.dataclass
class GridLayoutProps(MUIFlexBoxProps):
    autoSize: bool | Undefined = undefined
    cols: int | Undefined = undefined
    draggableHandle: Undefined | str = undefined
    rowHeight: Undefined | int = undefined


@dataclasses.dataclass
class GridItem:
    component: Component
    name: str
    props: GridItemProps
    flexProps: Undefined | MUIFlexBoxProps = undefined


class GridLayout(MUIContainerBase[GridLayoutProps, MUIComponentType]):
    # we need to take ref of child, so we must use complex layout here.
    @dataclasses.dataclass
    class ChildDef:
        childs: list[GridItem]

    GridItem: TypeAlias = GridItem

    def __init__(self, children: list[GridItem]) -> None:
        super().__init__(UIType.GridLayout, GridLayoutProps,
                         GridLayout.ChildDef(children))

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class Anchor:
    vertical: Literal["top", "center", "bottom"]
    horizontal: Literal["left", "center", "right"]


@dataclasses.dataclass
class MenuListProps(MUIFlexBoxProps):
    dense: Undefined | bool = undefined
    disablePadding: Undefined | bool = undefined
    paperProps: Undefined | PaperProps = undefined
    boxProps: Undefined | FlexBoxProps = undefined
    triggerMethod: Undefined | Literal["click", "contextmenu"] = undefined
    anchorOrigin: Undefined | Anchor = undefined
    transformOrigin: Undefined | Anchor = undefined
    menuItems: list[MenuItem] | Undefined = undefined
    anchorReference: Undefined | Literal["anchorEl", "anchorPosition", "none"] = undefined
    stopPropagation: Undefined | bool = undefined
    # @model_validator(mode='after')
    # def _validator_post_root(self) -> 'MenuListProps':
    #     assert not isinstance(self.menuItems, Undefined), "menuItems must be provided"
    #     return self


class MenuList(MUIContainerBase[MenuListProps, MUIComponentType]):

    @dataclasses.dataclass
    class ChildDef:
        component: Component

    def __init__(
            self,
            items: list[MenuItem],
            child: Component,
            callback: Callable[[str], _CORO_NONE] | None = None) -> None:
        super().__init__(
            UIType.MenuList,
            MenuListProps,
            MenuList.ChildDef(child),
            allowed_events=[FrontendEventType.ContextMenuSelect.value])
        if callback is not None:
            self.register_event_handler(
                FrontendEventType.ContextMenuSelect.value,
                callback,
                simple_event=True)
        self.event_contextmenu_select = self._create_event_slot(
            FrontendEventType.ContextMenuSelect)
        self.prop(menuItems=items)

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


@dataclasses.dataclass
class IFrameProps(MUIComponentBaseProps):
    url: str | Undefined = undefined
    title: Undefined | str = undefined
    # controlled post message.
    data: Undefined | Any = undefined
    targetOrigin: Undefined | str = undefined
    # if set this, we will set a message handler
    # and wait for some message equal to this
    # then update data instead of
    # rely on onLoad.
    pingPongMessage: Undefined | tuple[str, str] = undefined


class IFrame(MUIComponentBase[IFrameProps]):

    @dataclasses.dataclass
    class ChildDef:
        component: Component

    def __init__(self,
                 url: str,
                 init_data: Any = None,
                 init_target_origin: str | None = None) -> None:
        super().__init__(UIType.IFrame, IFrameProps)
        self.prop(url=url)
        if init_data is not None:
            self.prop(data=init_data)
        if init_target_origin is not None:
            self.prop(targetOrigin=init_target_origin)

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

    async def post_message(self,
                           data: Any,
                           target_origin: str = "*",
                           store_data: bool = True):
        # TODO should we use controlled manner instead of post message?
        # the problem is some component (tabs) won't mount iframe
        # until it's selected, so the component msg handler won't be
        # registered.
        ev = self.create_comp_event({
            "type": 0,
            "data": data,
            "targetOrigin": target_origin,
        })
        if store_data:
            self.prop(data=data, targetOrigin=target_origin)
        await self.send_and_wait(ev)


@dataclasses.dataclass
class PaginationProps(MUIComponentBaseProps):
    value: int = 0
    boundaryCount: Undefined | int = undefined
    muiColor: Undefined | Literal["primary", "secondary", "standard"] = undefined
    count: Undefined | int = undefined
    disabled: Undefined | bool = undefined
    hideNextButton: Undefined | bool = undefined
    hidePrevButton: Undefined | bool = undefined
    shape: Undefined | Literal["circular", "rounded"] = undefined
    showFirstButton: Undefined | bool = undefined
    showLastButton: Undefined | bool = undefined
    siblingCount: Undefined | int = undefined
    size: Undefined | Literal["small", "medium", "large"] = undefined
    variant: Undefined | Literal["text", "outlined"] = undefined


class Pagination(MUIComponentBase[PaginationProps]):

    def __init__(
        self,
        count: int,
        init_value: int = 0,
        callback: Callable[[int], _CORO_NONE] | None = None,
    ) -> None:
        super().__init__(UIType.Pagination, PaginationProps,
                         [FrontendEventType.Change.value])
        assert count > 0, "count must be positive"
        self.prop(count=count, value=init_value)
        self.event_change = self._create_event_slot(FrontendEventType.Change)
        if callback is not None:
            self.event_change.on(callback)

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

    def state_change_callback(
            self,
            value: int,
            type: ValueType = FrontendEventType.Change.value):
        self.props.value = value

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    async def update_count(self, count: int):
        cur_value = self.props.value
        if cur_value >= count:
            cur_value = count - 1
        await self.send_and_wait(
            self.update_event(count=count, value=cur_value))


@dataclasses.dataclass
class VideoPlayerProps(MUIComponentBaseProps):
    src: str | Undefined = undefined
    title: Undefined | str = undefined
    thumbnails: Undefined | str = undefined
    type: Undefined | Literal["video/mp4", "video/webm", "video/3gp", "video/ogg", "video/avi", "video/mpeg", "video/object", "video/youtube"] = undefined

class VideoPlayer(MUIComponentBase[VideoPlayerProps]):

    def __init__(
        self,
        src: str | None = None,
    ) -> None:
        super().__init__(UIType.VideoPlayer, VideoPlayerProps)
        if src is not None:
            self.prop(src=src)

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


@dataclasses.dataclass
class TooltipFlexBoxProps(MUIFlexBoxProps):
    title: str = ""
    placement: Undefined | _TooltipPlacement = undefined
    multiline: Undefined | bool = undefined
    enterDelay: Undefined | NumberType = undefined
    enterNextDelay: Undefined | NumberType = undefined
    leaveDelay: Undefined | NumberType = undefined
    arrow: Undefined | bool = undefined
    followCursor: Undefined | bool = undefined


class TooltipFlexBox(MUIContainerBase[TooltipFlexBoxProps, MUIComponentType]):
    """ TooltipFlexBox is a flexbox with tooltip.
    Don't support pointer events because tooltip need to
    control child (flexbox) events.
    """

    def __init__(
        self,
        title: str,
        children: LayoutType | None = None,
    ) -> None:
        if children is not None and isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}

        super().__init__(UIType.TooltipFlexBox, TooltipFlexBoxProps, children)
        self.prop(title=title)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class BreadcrumbsProps(MUIComponentBaseProps):
    value: list[str] = dataclasses.field(default_factory=list)
    expandText: Undefined | str = undefined
    itemsAfterCollapse: Undefined | int = undefined
    itemsBeforeCollapse: Undefined | int = undefined
    maxItems: Undefined | int = undefined
    separator: Undefined | str = undefined
    typographyProps: Undefined | TypographyProps = undefined
    underline: Undefined | Literal["always", "hover", "none"] = undefined
    variant: Undefined | _TypographyVarient = undefined
    muiColor: Undefined | StdColorNoDefault = undefined
    muiLastColor: Undefined | StdColorNoDefault = undefined
    # if keepHistoryPath is true, we will keep history path if current path is subpath of last path.
    keepHistoryPath: Undefined | bool = undefined


class Breadcrumbs(MUIComponentBase[BreadcrumbsProps]):

    def __init__(self, value: list[str]) -> None:
        super().__init__(UIType.Breadcrumbs,
                         BreadcrumbsProps,
                         allowed_events=[FrontendEventType.Change.value])
        self.prop(value=value)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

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

    def state_change_callback(
            self,
            value: list[str],
            type: ValueType = FrontendEventType.Change.value):
        self.props.value = value

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res
