import asyncio
import json
from typing_extensions import Annotated, Literal, TypeAlias
from typing import (Callable, Union, Any, Optional, Coroutine)
import enum
import base64

import numpy as np
from pydantic import field_validator
import urllib.request

import tensorpc.core.dataclass_dispatch as dataclasses
from tensorpc.core.annolib import Undefined, undefined
from tensorpc.core.datamodel import typemetas
from tensorpc.dock.components.three.geometry import Shape
from tensorpc.dock.core.component import (UIType, FrontendEventType, ContainerBaseProps)
from collections.abc import Sequence
from tensorpc.dock.core import colors
from tensorpc.dock.core.appcore import Event, EventDataType
from tensorpc.dock.core.common import handle_standard_event
from tensorpc.core.datamodel.typemetas import RangedFloat, RangedInt
from tensorpc.dock.components.mui import (Image as MUIImage, PointerEventsProperties, MUIComponentType)
from pydantic import field_validator, model_validator
from typing_extensions import Self

from .base import (PyDanticConfigForNumpy, NumberType, ThreeBasicProps, ThreeComponentBase, Object3dBaseProps, Vector3Type,
    Object3dWithEventBase, InteractableProps, ValueType, ThreeContainerBase, ThreeComponentType,
    Object3dContainerBase, Object3dContainerBaseProps, ThreeLayoutType)
from tensorpc.core.httpservers.core import JS_MAX_SAFE_INT

_CORO_NONE: TypeAlias = Coroutine[None, None, None] | None

@dataclasses.dataclass
class ColorMap:
    type: Literal["jet"] = "jet"
    min: NumberType | Undefined = undefined
    max: NumberType | Undefined = undefined


@dataclasses.dataclass(config=dataclasses.PyDanticConfigForAnyObject)
class PointProps(Object3dBaseProps):
    limit: int = 0
    points: np.ndarray | Undefined = undefined
    colors: np.ndarray | str | Undefined = undefined
    attrs: np.ndarray | Undefined = undefined
    attrFields: Sequence[str] | Undefined = undefined
    labels: np.ndarray | Undefined = undefined
    labelColorArray: Sequence[Vector3Type] | Undefined = undefined
    sizeAttenuation: bool = False
    size: float = 3.0
    sizes: np.ndarray | Undefined = undefined
    encodeMethod: Literal["none", "int16"] | Undefined = undefined
    encodeScale: NumberType | Undefined = undefined
    enableBvh: bool | Undefined = undefined
    colorMap: ColorMap | Undefined = undefined

    @field_validator('points')
    def points_validator(cls, v: np.ndarray | Undefined):
        if not isinstance(v, Undefined):
            assert v.dtype == np.float32 or v.dtype == np.uint8
            assert v.ndim == 2 and v.shape[1] in [3, 4]
        return v

    @field_validator('labelColorArray')
    def label_color_array_validator(cls, v: Sequence[Vector3Type] | Undefined):
        if not isinstance(v, Undefined):
            assert len(v) <= 20, "max 20 label color"
        return v

class PointsControlType(enum.Enum):
    SetColors = 0


class Points(Object3dWithEventBase[PointProps]):

    def __init__(self, limit: int) -> None:
        super().__init__(UIType.ThreePoints, PointProps)
        self.props.points = np.zeros((0, 3), np.float32)
        self.props.limit = limit

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["points"] = self.props.points
        res["labels"] = self.props.labels
        res["colors"] = self.props.colors
        res["sizes"] = self.props.sizes
        res["attrs"] = self.props.attrs
        res["attrFields"] = self.props.attrFields
        res["labelColorArray"] = self.props.labelColorArray
        return res

    def _get_ui_label_color_array(self):
        return [colors.str_to_rgb_float(color) for color in colors.RANDOM_COLORS_FOR_UI]

    def validate_props(self, props: dict[str, Any]):
        if "points" in props:
            return props["points"].shape[0] <= self.props.limit
        return False

    @staticmethod
    def _check_colors(colors, points: np.ndarray | None = None):
        if isinstance(colors, np.ndarray):
            if colors.ndim == 1:
                assert colors.dtype == np.uint8, "when gray, must be uint8"
            else:
                assert colors.ndim == 2 and colors.shape[1] == 3
            if points is not None:
                assert points.shape[0] == colors.shape[0]

    async def set_colors_in_range(self, colors: str | np.ndarray,
                                  begin: int, end: int):
        """
        Args:
            cam2world: camera to world matrix, 4x4 ndaray or 16 list
            distance: camera orbit target distance.
        """
        assert begin >= 0 and end >= begin and end <= self.props.limit
        self._check_colors(colors)
        if isinstance(colors, np.ndarray):
            assert colors.shape[0] == end - begin
        return await self.send_and_wait(
            self.create_comp_event({
                "type": PointsControlType.SetColors.value,
                "offset": [begin, end],
                "colors": colors,
            }))

    async def clear(self):
        self.props.points = np.zeros((0, 3), np.float32)
        self.props.colors = undefined
        self.props.attrs = undefined
        self.props.attrFields = undefined
        self.props.sizes = undefined

        return await self.send_and_wait(
            self.update_event(points=self.props.points,
                              colors=undefined,
                              attrs=undefined,
                              attrFields=undefined,
                              sizes=undefined))

    async def update_points(self,
                            points: np.ndarray,
                            colors: np.ndarray | str | Undefined | None = None,
                            attrs: np.ndarray | Undefined | None = None,
                            attr_fields: list[str] | None = None,
                            limit: int | None = None,
                            sizes: np.ndarray | Undefined | None = None,
                            size_attenuation: bool = False,
                            size: NumberType | Undefined | None = None,
                            encode_method: Literal["none", "int16"] | Undefined | None = None,
                            encode_scale: NumberType | Undefined | None = 50,
                            color_map: ColorMap | Undefined | None = None,
                            labels: np.ndarray | Undefined | None = None,
                            label_color_array: list[tuple[Vector3Type]] | Undefined | None = None):
        # TODO better check, we must handle all errors before sent to frontend.
        assert points.ndim == 2 and points.shape[1] in [
            3, 4
        ], "only support 3 or 4 features for points"
        if limit is not None:
            assert points.shape[
                0] <= limit, f"your points size {points.shape[0]} must smaller than limit {limit}"
        else:
            assert points.shape[
                0] <= self.props.limit, f"your points size {points.shape[0]} must smaller than limit {self.props.limit}"

        assert points.dtype == np.float32, "only support fp32 points"
        if points.shape[1] == 4 and colors is None:
            colors = points[:, 3].astype(np.uint8)
            points = points[:, :3]
        self._check_colors(colors, points)
        if encode_method == "int16":
            upd: dict[str, Any] = {
                "points": (points * encode_scale).astype(np.int16),
                "encodeMethod": "int16",
                "encodeScale": encode_scale,
                "sizeAttenuation": size_attenuation,
            }
        else:
            upd: dict[str, Any] = {
                "points": points,
                "sizeAttenuation": size_attenuation,
            }
        if size is not None:
            upd["size"] = size
        if color_map is not None:
            upd["colorMap"] = color_map
        if label_color_array is not None:
            if not isinstance(label_color_array, Undefined):
                assert len(label_color_array) <= 20, "max 20 label color"
            upd["labelColorArray"] = label_color_array

        if sizes is not None:
            if not isinstance(sizes, Undefined):
                assert sizes.shape[0] == points.shape[
                    0] and sizes.dtype == np.float32
            upd["sizes"] = sizes
            self.props.sizes = sizes
        if labels is not None:
            if not isinstance(labels, Undefined):
                assert labels.shape[0] == points.shape[
                    0] and (labels.dtype == np.int32 or labels.dtype == np.uint8)
                if label_color_array is None and isinstance(self.props.labelColorArray, Undefined):
                    self.props.labelColorArray = self._get_ui_label_color_array()
                    upd["labelColorArray"] = self.props.labelColorArray
            upd["labels"] = labels
            self.props.labels = labels

        if colors is not None:
            upd["colors"] = colors
            self.props.colors = colors
        if attrs is not None:
            self.props.attrs = attrs
            if not isinstance(attrs, Undefined):
                if attrs.ndim == 1:
                    attrs = attrs.reshape(-1, 1)
                if attr_fields is None:
                    attr_fields = [f"{i}" for i in range(attrs.shape[1])]
            upd["attrs"] = attrs
            upd["attrFields"] = attr_fields
            if attr_fields is not None:
                self.props.attrFields = attr_fields
        if limit is not None:
            assert limit > 0
            upd["limit"] = limit
            self.props.limit = limit
        self.props.points = points
        await self.send_and_wait(self.create_update_event(upd))

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass(config=dataclasses.PyDanticConfigForAnyObject)
class SegmentsProps(ThreeBasicProps):
    limit: int = 0
    lines: np.ndarray | Undefined = undefined
    colors: np.ndarray | Undefined = undefined
    lineWidth: float = 1.0
    color: Annotated[str | Undefined, typemetas.ColorRGB()] = undefined
    transparent: bool | Undefined = undefined
    opacity: Annotated[NumberType | Undefined,
                       typemetas.CommonObject(default=1.0)] = undefined
    layers: Annotated[int | Undefined,
                      typemetas.RangedInt(lo=0, hi=31, step=1, default=0)] = undefined

    @staticmethod
    def lines_validator(v: np.ndarray):
        assert v.dtype == np.float32
        assert v.ndim == 3 and v.shape[1] == 2 and v.shape[2] == 3

    @field_validator('lines')
    def _lines_validator(cls, v: np.ndarray | Undefined):
        if not isinstance(v, Undefined):
            cls.lines_validator(v)
        return v


class Segments(ThreeComponentBase[SegmentsProps]):

    def __init__(
        self,
        limit: int,
        line_width: float = 1.0,
        color: Annotated[str | Undefined,
                         typemetas.ColorRGB()] = undefined
    ) -> None:
        super().__init__(UIType.ThreeSegments, SegmentsProps)
        self.props.lines = np.zeros((0, 2, 3), np.float32)
        self.props.lineWidth = line_width
        self.props.limit = limit
        self.props.colors = undefined
        self.props.color = color

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["lines"] = self.props.lines
        res["colors"] = self.props.colors
        return res

    def validate_props(self, props: dict[str, Any]):
        if "lines" in props:
            return props["lines"].shape[0] <= self.props.limit
        return False

    async def clear(self):
        self.props.lines = np.zeros((0, 2, 3), np.float32)
        self.props.colors = undefined
        return self.send_and_wait(
            self.update_event(lines=undefined, colors=undefined))

    async def update_lines(self,
                           lines: np.ndarray,
                           colors: np.ndarray | Undefined | None = None,
                           limit: int | None = None):
        assert lines.ndim == 3 and lines.shape[1] == 2 and lines.shape[
            2] == 3, f"{lines.shape} lines must be [N, 2, 3]"
        if limit is not None:
            assert lines.shape[
                0] <= limit, f"your points size {lines.shape[0]} must smaller than limit {limit}"
        else:
            assert lines.shape[
                0] <= self.props.limit, f"your points size {lines.shape[0]} must smaller than limit {self.props.limit}"
        upd: dict[str, Any] = {
            "lines": lines,
        }
        if colors is not None:
            if not isinstance(colors, Undefined):
                assert colors.shape[0] == lines.shape[
                    0], "color shape not valid"
            upd["colors"] = colors
            self.props.colors = colors
        if limit is not None:
            assert limit > 0
            upd["limit"] = limit
            self.props.limit = limit

        self.props.lines = lines.astype(np.float32)

        await self.send_and_wait(self.create_update_event(upd))

    async def update_mesh_lines(self, mesh: np.ndarray):
        mesh = mesh.reshape(-1, 3, 3)
        indexes = [0, 1, 1, 2, 2, 0]
        lines = np.stack([mesh[:, i] for i in indexes],
                         axis=1).reshape(-1, 2, 3)
        await self.update_lines(lines)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass(config=dataclasses.PyDanticConfigForAnyObject)
class Boxes2DProps(Object3dBaseProps):
    centers: np.ndarray | Undefined = undefined
    dimensions: np.ndarray | Undefined = undefined
    colors: np.ndarray | Undefined = undefined
    attrs: list[str] | Undefined = undefined
    color: Annotated[str | Undefined, typemetas.ColorRGB()] = undefined
    alpha: NumberType | Undefined = undefined
    lineColor: str | Undefined = undefined
    lineWidth: NumberType | Undefined = undefined
    hoverLineColor: str | Undefined = undefined
    hoverLineWidth: NumberType | Undefined = undefined


class Boxes2D(Object3dWithEventBase[Boxes2DProps]):

    def __init__(self, limit: int) -> None:
        super().__init__(UIType.ThreeBoxes2D, Boxes2DProps)
        self.props.centers = np.zeros((0, 2), np.float32)
        self.props.dimensions = np.zeros((0, 2), np.float32)
        self.limit = limit

    def to_dict(self):
        res = super().to_dict()
        res["limit"] = self.limit
        return res

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["centers"] = self.props.centers
        res["dimensions"] = self.props.dimensions
        res["colors"] = self.props.colors
        return res

    def validate_props(self, props: dict[str, Any]):
        if "centers" in props:
            res = props["centers"].shape[0] <= self.limit
        else:
            res = False
        return res

    async def update_boxes(self,
                           centers: np.ndarray | None = None,
                           dimensions: np.ndarray | None = None,
                           colors: np.ndarray | Undefined | None = None,
                           attrs: list[str] | Undefined | None = None):
        # TODO check props in
        assert not isinstance(self.props.centers, Undefined)
        upd: dict[str, Any] = {}
        if centers is not None:
            assert centers.shape[
                0] <= self.limit, f"your centers size must smaller than limit {self.limit}"
            self.props.centers = centers
            upd["centers"] = centers
        if dimensions is not None:
            if dimensions.ndim == 1:
                assert dimensions.shape[0] in [
                    1, 2
                ], "dimersion must be [1] or [2]"
            else:
                assert dimensions.shape[
                    0] <= self.limit, f"your dimensions size must smaller than limit {self.limit}"
            self.props.dimensions = dimensions
            if dimensions.shape != self.props.centers.shape:
                # check broadcastable
                np.broadcast_shapes(self.props.centers.shape, dimensions.shape)
            upd["dimensions"] = dimensions
        if colors is not None:
            if not isinstance(colors, Undefined):
                assert colors.shape[
                    0] <= self.limit, f"your colors size must smaller than limit {self.limit}"
            self.props.colors = colors
            upd["colors"] = colors
        if attrs is not None:
            self.props.attrs = attrs
            upd["attrs"] = attrs
        await self.send_and_wait(self.create_update_event(upd))

    def get_props_dict(self):
        state = super().get_props_dict()
        dims = self.props.dimensions
        centers = self.props.centers
        if not isinstance(dims, Undefined) and not isinstance(
                centers, Undefined):
            if dims.shape != centers.shape:
                dims = np.broadcast_to(dims, centers.shape)
        state.update({
            "colors": self.props.colors,
            "centers": self.props.centers,
            "dimensions": dims,
            "attrs": self.props.attrs,
        })
        return state

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class BoundingBoxProps(Object3dBaseProps, InteractableProps):
    dimension: Vector3Type | Undefined = undefined
    edgeWidth: float | Undefined = undefined
    edgeColor: Annotated[str | int | Undefined,
                         typemetas.ColorRGB(default="green")] = undefined
    emissive: Annotated[str | int | Undefined,
                        typemetas.ColorRGB(default="red")] = undefined
    color: Annotated[str | int | Undefined,
                     typemetas.ColorRGB(default="red")] = undefined
    opacity: Annotated[NumberType | Undefined,
                       typemetas.CommonObject(default=0.3)] = undefined
    edgeOpacity: Annotated[NumberType | Undefined,
                           typemetas.CommonObject(default=0.5)] = undefined
    checked: bool = False
    addCross: bool = True


class BoundingBox(Object3dWithEventBase[BoundingBoxProps]):

    def __init__(self,
                 dimension: Vector3Type,
                 edge_width: float = 1,
                 edge_color: str = "green",
                 emissive: str = "red",
                 color: str = "red",
                 opacity: float = 0.3,
                 edge_opacity: float = 0.5) -> None:
        super().__init__(UIType.ThreeBoundingBox, BoundingBoxProps)
        self.props.dimension = dimension
        self.props.edgeWidth = edge_width
        self.props.edgeColor = edge_color
        self.props.emissive = emissive
        self.props.color = color
        self.props.opacity = opacity
        self.props.edgeOpacity = edge_opacity

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["dimension"] = self.props.dimension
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
        await handle_standard_event(self, ev, is_sync=is_sync)

    def state_change_callback(
            self,
            value: bool,
            type: ValueType = FrontendEventType.Change.value):
        if isinstance(value, bool):
            self.props.checked = value
        elif isinstance(value, dict):
            assert "position" in value
            assert "rotation" in value
            self.props.position = value["position"]
            self.props.rotation = value["rotation"]


@dataclasses.dataclass
class AxesHelperProps(Object3dBaseProps):
    length: NumberType = 10


class AxesHelper(ThreeComponentBase[AxesHelperProps]):

    def __init__(self, length: float) -> None:
        super().__init__(UIType.ThreeAxesHelper, AxesHelperProps)
        self.props.length = length

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class EdgesProps(ThreeBasicProps):
    threshold: NumberType | Undefined = undefined
    color: ValueType | Undefined = undefined
    scale: NumberType | Undefined = undefined


class Edges(ThreeComponentBase[EdgesProps]):

    def __init__(
        self,
        threshold: NumberType | Undefined = undefined,
        color: ValueType | Undefined = undefined,
        scale: NumberType | Undefined = undefined,
    ) -> None:
        super().__init__(UIType.ThreeEdges, EdgesProps)
        self.props.threshold = threshold
        self.props.color = color
        self.props.scale = scale

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class WireframeProps(ThreeBasicProps):
    fillOpacity: NumberType | Undefined = undefined
    fillMix: NumberType | Undefined = undefined
    strokeOpacity: NumberType | Undefined = undefined
    thickness: NumberType | Undefined = undefined
    colorBackfaces: bool | Undefined = undefined
    dashInvert: bool | Undefined = undefined
    dash: bool | Undefined = undefined
    dashRepeats: NumberType | Undefined = undefined
    dashLength: NumberType | Undefined = undefined
    squeeze: bool | Undefined = undefined
    squeezeMin: NumberType | Undefined = undefined
    squeezeMax: NumberType | Undefined = undefined
    stroke: ValueType | Undefined = undefined
    backfaceStroke: ValueType | Undefined = undefined
    fill: ValueType | Undefined = undefined


class Wireframe(ThreeComponentBase[WireframeProps]):
    """used in Mesh childs.
    """

    def __init__(self) -> None:
        super().__init__(UIType.ThreeWireframe, WireframeProps)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class InfiniteGridHelperProps(Object3dBaseProps):
    size1: Annotated[NumberType | Undefined,
                     RangedFloat(lo=1, hi=50, step=0.1)] = undefined
    size2: Annotated[NumberType | Undefined,
                     RangedFloat(lo=1, hi=200, step=0.5)] = undefined
    color: Annotated[str | Undefined, typemetas.ColorRGB()] = undefined
    distance: NumberType | Undefined = undefined
    axes: str | Undefined = undefined


class InfiniteGridHelper(ThreeComponentBase[InfiniteGridHelperProps]):

    def __init__(self,
                 size1: float,
                 size2: float,
                 color: str,
                 distance: float = 8000) -> None:
        super().__init__(UIType.ThreeInfiniteGridHelper,
                         InfiniteGridHelperProps)
        self.props.size1 = size1
        self.props.size2 = size2
        self.props.color = color
        self.props.distance = distance

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass(config=dataclasses.PyDanticConfigForAnyObject)
class ImageProps(Object3dBaseProps, InteractableProps):
    image: np.ndarray | str | bytes = dataclasses.field(default_factory=str)
    segments: NumberType | Undefined = undefined
    color: Annotated[str | int | Undefined,
                     typemetas.ColorRGB()] = undefined
    zoom: NumberType | Undefined = undefined
    grayscale: NumberType | Undefined = undefined
    toneMapped: bool | Undefined = undefined
    transparent: bool | Undefined = undefined
    opacity: NumberType | Undefined = undefined
    # if image isn't dynamic, you should cache it, otherwise
    # don't cache it. False by default.
    cached: bool | Undefined = undefined

class Image(Object3dWithEventBase[ImageProps]):

    def __init__(self) -> None:
        super().__init__(UIType.ThreeImage, ImageProps)

    async def show(self, image: np.ndarray):
        encoded = MUIImage.encode_image_bytes(image)
        self.props.image = encoded
        await self.send_and_wait(self.create_update_event({
            "image": encoded,
        }))

    async def clear(self):
        self.props.image = b''
        await self.send_and_wait(self.update_event(image=b''))

    async def show_raw(self, image_bytes: bytes, suffix: str):
        await self.send_and_wait(self.show_raw_event(image_bytes, suffix))

    def encode_raw_to_web(self, raw: bytes, suffix: str):
        return b'data:image/' + suffix.encode(
            "utf-8") + b';base64,' + base64.b64encode(raw)

    def show_raw_event(self, image_bytes: bytes, suffix: str):
        raw = b'data:image/' + suffix.encode(
            "utf-8") + b';base64,' + base64.b64encode(image_bytes)
        self.props.image = raw
        return self.create_update_event({
            "image": raw,
        })

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["image"] = self.props.image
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
class ScreenShotProps(ThreeBasicProps):
    pass


class ScreenShot(ThreeComponentBase[ScreenShotProps]):
    """a special ui to get screen shot. steps:
    1. use trigger_screen_shot with userdata
    2. get image and userdata you provided from callback.
    currently impossible to get image from one function call.
    """

    def __init__(self, callback: Callable[[tuple[str, Any]],
                                          _CORO_NONE]) -> None:
        super().__init__(UIType.ThreeScreenShot,
                         ScreenShotProps,
                         allowed_events=[FrontendEventType.Change.value])
        self.register_event_handler(FrontendEventType.Change.value, callback)
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    async def trigger_screen_shot(self, data: Any | None = None):
        """when you provide a data, we will use image and
        this data to call your callback
        """
        # check data is can be converted to json
        x = json.dumps(data)
        assert len(x) < 1000 * 1000
        await self.send_and_wait(
            self.create_comp_event({
                "type": 0,
                "data": data,
            }))

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=True,
                                           is_sync=is_sync)


class _PendingState:

    def __init__(self,
                 ev: asyncio.Event,
                 result: Any | None = None) -> None:
        self.ev = ev
        self.result = result


class ScreenShotSyncReturn(ThreeComponentBase[ScreenShotProps]):
    """a special ui to get screen shot. steps:
    1. use trigger_screen_shot with userdata
    2. get image and userdata you provided from callback.
    currently impossible to get image from one function call.
    """

    def __init__(self) -> None:
        super().__init__(UIType.ThreeScreenShot,
                         ScreenShotProps,
                         allowed_events=[FrontendEventType.Change.value])
        self.register_event_handler(FrontendEventType.Change.value,
                                    self._on_callback)
        self._pending_rpc: dict[int, _PendingState] = {}
        self._uid_index = 0
        self.event_change = self._create_event_slot(FrontendEventType.Change)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    async def _on_callback(self, data: tuple[str, Any]):
        img_data = data[0]
        uid = data[1]
        if uid in self._pending_rpc:
            self._pending_rpc[uid].ev.set()
            self._pending_rpc[uid].result = img_data

    async def get_screen_shot(self, timeout=2):
        uid = self._uid_index % JS_MAX_SAFE_INT
        await self.send_and_wait(
            self.create_comp_event({
                "type": 0,
                "data": uid,
            }))
        self._uid_index += 1
        ev = asyncio.Event()
        self._pending_rpc[uid] = _PendingState(ev, None)
        try:
            await asyncio.wait_for(ev.wait(), timeout=timeout)
            res = self._pending_rpc.pop(uid).result
            assert res is not None
            if isinstance(res, bytes):
                return res
            return urllib.request.urlopen(res).read()
        except:
            if uid in self._pending_rpc:
                self._pending_rpc.pop(uid)
            raise

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=True,
                                           sync_state_after_change=False,
                                           is_sync=is_sync)

@dataclasses.dataclass
class HtmlProps(Object3dContainerBaseProps):
    prepend: bool | Undefined = undefined
    center: bool | Undefined = undefined
    fullscreen: bool | Undefined = undefined
    eps: float | Undefined = undefined
    distanceFactor: float | Undefined = undefined
    sprite: bool | Undefined = undefined
    transform: bool | Undefined = undefined
    zIndexRange: list[int | float] | Undefined = undefined
    wrapperClass: str | Undefined = undefined
    pointerEvents: PointerEventsProperties | Undefined = undefined
    occlude: bool | Undefined = undefined
    insideFlex: bool | Undefined = undefined


class Html(Object3dContainerBase[HtmlProps, MUIComponentType]):
    """we can use MUI components only in Html.
    TODO reject invalid component
    """

    def __init__(self, children: dict[str, MUIComponentType]) -> None:
        super().__init__(UIType.ThreeHtml, HtmlProps, children)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

@dataclasses.dataclass(config=dataclasses.PyDanticConfigForAnyObject)
class TextProps(Object3dBaseProps):
    value: str | list[str] = ""
    positions: np.ndarray | list[Vector3Type] | Undefined = undefined
    colors: np.ndarray | list[Vector3Type] | Undefined = undefined
    characters: str | Undefined = undefined
    color: Annotated[str | int | Undefined,
                     typemetas.ColorRGB(default="white")] = undefined
    fontSize: Annotated[
        NumberType | Undefined,
        typemetas.RangedFloat(lo=0.1, hi=20, step=0.02, default=1)] = undefined
    maxWidth: NumberType | Undefined = undefined
    lineHeight: NumberType | Undefined = undefined
    letterSpacing: NumberType | Undefined = undefined
    textAlign: Literal["left", "right", "center", "justify"] | Undefined = undefined
    font: str | Undefined = undefined
    anchorX: NumberType | Literal["left", "center", "right"] | Undefined = undefined
    anchorY: NumberType | Literal["top", "top-baseline", "middle", "bottom-baseline", "bottom"] | Undefined = undefined
    clipRect: tuple[NumberType, NumberType, NumberType, NumberType] | Undefined = undefined
    depthOffset: NumberType | Undefined = undefined
    direction: Literal["auto", "ltr", "rtl"] | Undefined = undefined
    overflowWrap: Literal["normal", "break-word"] | Undefined = undefined
    whiteSpace: Literal['normal', 'nowrap'] | Undefined = undefined
    outlineWidth: ValueType | Undefined = undefined
    outlineOffsetX: ValueType | Undefined = undefined
    outlineOffsetY: ValueType | Undefined = undefined
    outlineBlur: ValueType | Undefined = undefined
    outlineColor: str | Undefined = undefined
    outlineOpacity: NumberType | Undefined = undefined
    strokeWidth: ValueType | Undefined = undefined
    strokeColor: NumberType | Undefined = undefined
    strokeOpacity: NumberType | Undefined = undefined
    fillOpacity: NumberType | Undefined = undefined

    @model_validator(mode="after")
    def _check_value(self) -> Self:
        if not isinstance(self.value, str):
            assert isinstance(self.value, list)
            assert isinstance(self.positions, (list, np.ndarray))
            assert len(self.value) == len(self.positions), "value and positions must have same length"
            if isinstance(self.positions, np.ndarray):
                assert self.positions.ndim == 2 and self.positions.shape[1] in [2, 3], "positions must be [N, 2/3] array"
        return self

class Text(Object3dWithEventBase[TextProps]):

    def __init__(self, init: str | list[str], positions: np.ndarray | list[Vector3Type] | None = None) -> None:
        super().__init__(UIType.ThreeText, TextProps)
        if isinstance(init, str):
            assert positions is None
        else:
            assert positions is not None
        self.props.value = init
        if positions is not None:
            self.props.positions = positions

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["value"] = self.props.value
        return res

    async def update_value(self, value: str):
        assert isinstance(value, str)
        self.props.value = value
        upd: dict[str, Any] = {"value": value}
        await self.send_and_wait(self.create_update_event(upd))

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass(config=dataclasses.PyDanticConfigForAnyObject)
class LineProps(Object3dBaseProps):
    points: list[tuple[NumberType, NumberType, NumberType]] | np.ndarray = dataclasses.field(default_factory=list)
    color: Annotated[str | Undefined, typemetas.ColorRGB()] = undefined
    dashed: bool | Undefined = undefined
    dashSize: NumberType | Undefined = undefined
    gapSize: NumberType | Undefined = undefined
    vertexColors: tuple[NumberType, NumberType, NumberType] | np.ndarray | Undefined = undefined
    lineWidth: NumberType | Undefined = undefined
    segments: bool | Undefined = undefined
    transparent: bool | Undefined = undefined
    opacity: Annotated[NumberType | Undefined,
                       typemetas.CommonObject(default=1.0)] = undefined
    variant: Literal["default", "aabb"] | Undefined = undefined
    aabbSizes: tuple[NumberType, NumberType, NumberType] | np.ndarray | Undefined = undefined

class Line(Object3dWithEventBase[LineProps]):

    def __init__(
        self, points: np.ndarray | list[tuple[NumberType, NumberType, NumberType]]
    ) -> None:
        super().__init__(UIType.ThreeLine, LineProps)
        if isinstance(points, np.ndarray):
            nelem = points.shape[1]
            assert points.ndim == 2 and (nelem == 3 or nelem == 2) and points.dtype == np.float32, "must be [N, 3]/[N, 2] array"
            self.props.points = points
        else:
            self.props.points = points

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["points"] = self.props.points
        return res

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

@dataclasses.dataclass(config=dataclasses.PyDanticConfigForAnyObject)
class LineShapeProps(Object3dBaseProps):
    pathOps: list[tuple[int, list[float | bool]]] = dataclasses.field(
        default_factory=list)
    color: Annotated[str | Undefined, typemetas.ColorRGB()] = undefined
    dashed: bool | Undefined = undefined
    dashSize: NumberType | Undefined = undefined
    gapSize: NumberType | Undefined = undefined
    lineWidth: NumberType | Undefined = undefined
    transparent: bool | Undefined = undefined
    opacity: Annotated[NumberType | Undefined,
                       typemetas.CommonObject(default=1.0)] = undefined
    divisions: NumberType | Undefined = undefined

class LineShape(Object3dWithEventBase[LineShapeProps]):

    def __init__(self, shape: Shape) -> None:
        super().__init__(UIType.ThreeLineShape, LineShapeProps)
        self.props.pathOps = shape.ops

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

@dataclasses.dataclass
class ContactShadowsProps(Object3dBaseProps):
    opacity: Annotated[NumberType | Undefined,
                       typemetas.CommonObject(default=1.0)] = undefined
    width: NumberType | Undefined = undefined
    height: NumberType | Undefined = undefined
    blur: NumberType | Undefined = undefined
    near: NumberType | Undefined = undefined
    far: NumberType | Undefined = undefined
    smooth: bool | Undefined = undefined
    resolution: NumberType | Undefined = undefined
    frames: int | Undefined = undefined
    scale: NumberType | tuple[NumberType, NumberType] | Undefined = undefined
    color: Annotated[int | str | Undefined,
                     typemetas.ColorRGB()] = undefined
    depthWrite: bool | Undefined = undefined


class ContactShadows(ThreeComponentBase[ContactShadowsProps]):

    def __init__(self) -> None:
        super().__init__(UIType.ThreeContactShadows, ContactShadowsProps)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class GizmoHelperShadowsProps(ThreeBasicProps):
    alignment: Literal["top-left", "top-right", "bottom-right", "bottom-left", "bottom-center", "center-right", "center-left", "center-center", "top-center"] | Undefined = undefined
    margin: tuple[NumberType, NumberType] | Undefined = undefined
    renderPriority: int | Undefined = undefined
    autoClear: bool | Undefined = undefined
    axisColors: tuple[str, str, str] | Undefined = undefined
    axisScale: tuple[NumberType, NumberType, NumberType] | Undefined = undefined
    labels: tuple[str, str, str] | Undefined = undefined
    axisHeadScale: NumberType | Undefined = undefined
    labelColor: Annotated[str | Undefined,
                          typemetas.ColorRGB()] = undefined
    hideNegativeAxes: bool | Undefined = undefined
    hideAxisHeads: bool | Undefined = undefined
    disabled: bool | Undefined = undefined
    font: str | Undefined = undefined


class GizmoHelper(ThreeComponentBase[GizmoHelperShadowsProps]):

    def __init__(self) -> None:
        super().__init__(UIType.ThreeGizmoHelper, GizmoHelperShadowsProps)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)


@dataclasses.dataclass
class SelectionContextProps(ContainerBaseProps):
    multiple: bool | Undefined = undefined
    box: bool | Undefined = undefined
    border: str | Undefined = undefined
    backgroundColor: str | Undefined = undefined
    useOutline: bool | Undefined = undefined


class SelectionContext(ThreeContainerBase[SelectionContextProps,
                                          ThreeComponentType]):

    def __init__(
            self,
            children: ThreeLayoutType | None = None,
            callback: Callable[[Any], _CORO_NONE] | None = None) -> None:
        if children is None:
            children = {}
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}

        super().__init__(UIType.ThreeSelectionContext,
                         SelectionContextProps, {**children},
                         allowed_events=[FrontendEventType.Change.value])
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
        await handle_standard_event(self,
                                    ev,
                                    sync_state_after_change=False,
                                    change_status=False,
                                    is_sync=is_sync)

@dataclasses.dataclass
class OutlinesProps(ThreeBasicProps):
    color: Annotated[str | Undefined, typemetas.ColorRGB()] = undefined
    opacity: Undefined | NumberType = undefined
    transparent: Undefined | bool = undefined
    thickness: Undefined | NumberType = undefined
    angle: Undefined | NumberType = undefined


class Outlines(ThreeComponentBase[OutlinesProps]):

    def __init__(self) -> None:
        super().__init__(UIType.ThreeOutlines, OutlinesProps)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

@dataclasses.dataclass
class BvhProps(ContainerBaseProps):
    splitStrategy: Literal["CENTER", "AVERAGE", "SAH"] | Undefined = undefined
    verbose: bool | Undefined = undefined
    setBoundingBox: bool | Undefined = undefined
    maxDepth: int | Undefined = undefined
    maxLeafTris: int | Undefined = undefined
    indirect: bool | Undefined = undefined


class Bvh(ThreeContainerBase[BvhProps, ThreeComponentType]):
    def __init__(
            self,
            children: ThreeLayoutType | None = None) -> None:
        if children is None:
            children = {}
        if isinstance(children, Sequence):
            children = {str(i): v for i, v in enumerate(children)}

        super().__init__(UIType.ThreeBVH,
                         BvhProps, {**children},
                         allowed_events=[])

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

