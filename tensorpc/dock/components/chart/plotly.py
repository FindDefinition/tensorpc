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

import asyncio
import base64
import enum
from tensorpc.core import core_io
import tensorpc.core.dataclass_dispatch as dataclasses
from typing import (TYPE_CHECKING, Any, Callable, Coroutine, Dict, Iterable,
                    List, Optional, Tuple, Type, TypeVar, Union)

from tensorpc.core.asynctools import cancel_task
from tensorpc.dock.core.appcore import Event
from tensorpc.dock.core.common import (handle_standard_event)
from typing_extensions import Literal, TypeAlias

from ...core.component import (AppEvent, AppEventType, BasicProps, Component,
                    ContainerBase, FrontendEventType, NumberType, T_child,
                    TaskLoopEvent, UIEvent, UIRunStatus, UIType, Undefined,
                    undefined, as_dict_no_undefined)
from ..mui import IFrame, MUIComponentBase, ValueType


@dataclasses.dataclass
class Font:
    size: Undefined | NumberType = undefined
    family: Undefined | str = undefined
    color: Undefined | str = undefined


@dataclasses.dataclass
class Marker:
    color: Undefined | str | list[str] = undefined
    size: Undefined | NumberType | list[NumberType] = undefined
    opacity: Undefined | NumberType | list[NumberType] = undefined


@dataclasses.dataclass
class Line:
    color: Undefined | str = undefined
    width: Undefined | NumberType = undefined
    shape: Undefined | Literal["linear", "spline", "vhv", "hvh", "vh", "hv"] = undefined
    dash: Undefined | Literal["solid", "dashdot", "dot"] = undefined


@dataclasses.dataclass
class Trace:
    x: Undefined | list[NumberType | str] = undefined
    y: Undefined | list[NumberType | str] = undefined
    z: Undefined | list[NumberType | str] = undefined
    type: Undefined | Literal["scatter", "scattergl", "bar", "image"] = undefined
    mode: Undefined | Literal["markers", "lines", "lines+markers"] = undefined
    visible: Undefined | bool = undefined
    name: Undefined | str = undefined
    line: Undefined | Line = undefined
    marker: Undefined | Marker = undefined
    values: Undefined | list[NumberType | str] = undefined
    labels: Undefined | list[NumberType | str] = undefined
    width: Undefined | NumberType | list[NumberType] = undefined
    text: Undefined | str | list[str] = undefined


@dataclasses.dataclass
class Margin:
    l: Undefined | NumberType = undefined
    r: Undefined | NumberType = undefined
    t: Undefined | NumberType = undefined
    b: Undefined | NumberType = undefined
    pad: Undefined | NumberType = undefined
    autoexpand: Undefined | bool = undefined


@dataclasses.dataclass
class Annotation:
    xref: Undefined | Literal["paper", "container"] = undefined
    yref: Undefined | Literal["paper", "container"] = undefined
    x: Undefined | NumberType = undefined
    y: Undefined | NumberType = undefined
    xanchor: Undefined | Literal["left", "auto", "right", "center"] = undefined
    yanchor: Undefined | Literal["top", "auto", "middle", "bottom"] = undefined
    text: Undefined | str = undefined
    font: Undefined | Font = undefined
    showarrow: Undefined | bool = undefined


@dataclasses.dataclass
class Axis:
    title: Undefined | str = undefined
    showgrid: Undefined | bool = undefined
    zeroline: Undefined | bool = undefined
    showline: Undefined | bool = undefined
    range: Undefined | tuple[NumberType, NumberType] = undefined
    autorange: Undefined | bool = undefined
    showticklabels: Undefined | bool = undefined
    linecolor: Undefined | str = undefined
    linewidth: Undefined | NumberType = undefined
    autotick: Undefined | bool = undefined
    ticks: Undefined | Literal["outside"] = undefined
    tickcolor: Undefined | str = undefined
    tickwidth: Undefined | NumberType = undefined
    ticklen: Undefined | NumberType = undefined
    tickfont: Undefined | Font = undefined
    automargin: Undefined | bool = undefined
    domain: Undefined | list[NumberType] = undefined


@dataclasses.dataclass
class LegendTitle:
    text: Undefined | str = undefined
    font: Undefined | Font = undefined
    side: Undefined | Literal["top", "left", "top left"] = undefined


@dataclasses.dataclass
class Legend:
    borderwidth: Undefined | NumberType = undefined
    groupclick: Undefined | Literal["toggleitem", "togglegroup"] = undefined
    grouptitlefont: Undefined | Font = undefined
    itemclick: Undefined | Literal["toggle", "toggleothers", False] = undefined
    itemdoubleclick: Undefined | Literal["toggle", "toggleothers", False] = undefined
    itemsizing: Undefined | Literal["trace", "constant"] = undefined
    itemwidth: Undefined | NumberType = undefined
    orientation: Undefined | Literal["v", "h"] = undefined
    title: Undefined | LegendTitle = undefined
    tracegroupgap: Undefined | NumberType = undefined
    traceorder: Undefined | Literal["grouped", "normal", "reversed", "reversed+grouped"] = undefined
    uirevision: Undefined | NumberType | str = undefined
    uid: Undefined | str = undefined
    valign: Undefined | Literal["top", "middle", "bottom"] = undefined
    x: Undefined | NumberType = undefined
    xanchor: Undefined | Literal["auto", "left", "center", "right"] = undefined
    y: Undefined | NumberType = undefined
    yanchor: Undefined | Literal["auto", "top", "middle", "bottom"] = undefined


@dataclasses.dataclass
class Layout:
    title: Undefined | str = undefined
    width: Undefined | NumberType = undefined
    height: Undefined | NumberType = undefined
    showlegend: Undefined | bool = undefined
    autosize: Undefined | bool = undefined
    margin: Undefined | Margin = undefined
    annotations: Undefined | list[Annotation] = undefined
    font: Undefined | Font = undefined
    hovermode: Undefined | Literal["x", "y", "closest", "x unified", "y unified", False] = undefined
    clickmode: Undefined | Literal["event", "select", "event+select", "none", False] = undefined
    dragmode: Undefined | Literal["zoom", "pan", "select", "lasso", "drawclosedpath", "drawopenpath", "drawline", "drawrect", "drawcircle", "orbit", "turntable", False] = undefined
    legend: Undefined | Legend = undefined
    xaxis: Undefined | Axis = undefined
    yaxis: Undefined | Axis = undefined
    xaxis2: Undefined | Axis = undefined
    yaxis2: Undefined | Axis = undefined
    xaxis3: Undefined | Axis = undefined
    yaxis3: Undefined | Axis = undefined
    xaxis4: Undefined | Axis = undefined
    yaxis4: Undefined | Axis = undefined
    xaxis5: Undefined | Axis = undefined
    yaxis5: Undefined | Axis = undefined
    xaxis6: Undefined | Axis = undefined
    yaxis6: Undefined | Axis = undefined
    xaxis7: Undefined | Axis = undefined
    yaxis7: Undefined | Axis = undefined
    xaxis8: Undefined | Axis = undefined
    yaxis8: Undefined | Axis = undefined
    xaxis9: Undefined | Axis = undefined
    yaxis9: Undefined | Axis = undefined


@dataclasses.dataclass
class PlotlyProps(BasicProps):
    data: list[Trace] = dataclasses.field(default_factory=list)
    layout: Layout = dataclasses.field(default_factory=Layout)


class ChartControlType(enum.IntEnum):
    ExtendData = 0
    ClearData = 1
    UpdateTrace = 2


@dataclasses.dataclass
class PlotlyTraceDataUpdate:
    traceUpdateIndex: int
    dataMaxCount: Undefined | int = undefined
    x: Undefined | list[NumberType | str] = undefined
    y: Undefined | list[NumberType | str] = undefined
    z: Undefined | list[NumberType | str] = undefined
    width: Undefined | list[NumberType] = undefined
    text: Undefined | list[str] = undefined
    markerSize: Undefined | list[NumberType] = undefined
    markerColor: Undefined | list[str] = undefined
    markerOpacity: Undefined | list[NumberType] = undefined
    values: Undefined | list[NumberType | str] = undefined
    labels: Undefined | list[NumberType | str] = undefined


class Plotly(MUIComponentBase[PlotlyProps]):
    TraceDataUpdate = PlotlyTraceDataUpdate
    """see https://plotly.com/javascript/ for documentation"""

    def __init__(self,
                 data: list[Trace] | None = None,
                 layout: Layout | None = None) -> None:
        super().__init__(UIType.Plotly,
                         PlotlyProps,
                         allowed_events=[FrontendEventType.Click])
        self.event_click = self._create_event_slot(FrontendEventType.Click)
        if data is not None:
            self.prop(data=data)
        if layout is not None:
            self.prop(layout=layout)

    async def show_raw(self, data: list[Trace], layout: Layout):
        self.props.data = data
        self.props.layout = layout
        await self.put_app_event(self.update_event(data=data, layout=layout))

    def get_sync_props(self) -> dict[str, Any]:
        res = super().get_sync_props()
        res["data"] = self.props.data
        res["layout"] = self.props.layout
        return res

    async def handle_event(self, ev: Event, is_sync: bool = False):
        return await handle_standard_event(self,
                                           ev,
                                           sync_status_first=False,
                                           sync_state_after_change=False,
                                           is_sync=is_sync,
                                           change_status=False)

    @property
    def prop(self):
        propcls = self.propcls
        return self._prop_base(propcls, self)

    @property
    def update_event(self):
        propcls = self.propcls
        return self._update_props_base(propcls)

    @staticmethod
    def layout_no_margin(margin: int = 0):
        return Layout(autosize=True,
                      margin=Margin(l=margin, r=margin, b=margin, t=margin),
                      xaxis=Axis(automargin=True),
                      yaxis=Axis(automargin=True))

    async def clear_data(self, clear_trace_idxes: list[int] = []):
        ev = self.create_comp_event({
            "type": ChartControlType.ClearData.value,
            "deleteTraceIndexes": clear_trace_idxes,
        })
        data = self.props.data
        for idx in clear_trace_idxes:
            if idx >= len(data) or idx < 0:
                continue
            trace = data[idx]
            if not isinstance(trace.x, Undefined):
                trace.x.clear()
            if not isinstance(trace.y, Undefined):
                trace.y.clear()
            if not isinstance(trace.z, Undefined):
                trace.z.clear()
            if not isinstance(trace.text, Undefined) and isinstance(
                    trace.text, list):
                trace.text.clear()
            if not isinstance(trace.width, Undefined) and isinstance(
                    trace.width, list):
                trace.width.clear()
            if not isinstance(trace.marker, Undefined) and isinstance(
                    trace.marker, Marker):
                if isinstance(trace.marker.size, list):
                    trace.marker.size.clear()
            if not isinstance(trace.marker, Undefined) and isinstance(
                    trace.marker, Marker):
                if isinstance(trace.marker.color, list):
                    trace.marker.color.clear()
            if not isinstance(trace.marker, Undefined) and isinstance(
                    trace.marker, Marker):
                if isinstance(trace.marker.opacity, list):
                    trace.marker.opacity.clear()
            if not isinstance(trace.values, Undefined):
                trace.values.clear()
            if not isinstance(trace.labels, Undefined):
                trace.labels.clear()

        await self.send_and_wait(ev)

    async def extend_data(self, updates: list[PlotlyTraceDataUpdate]):
        ev = self.create_comp_event({
            "type": ChartControlType.ExtendData.value,
            "updates": updates,
        })
        data = self.props.data
        for update in updates:
            if update.traceUpdateIndex >= len(
                    data) or update.traceUpdateIndex < 0:
                continue
            trace = data[update.traceUpdateIndex]
            if not isinstance(update.x, Undefined) and not isinstance(
                    trace.x, Undefined):
                trace.x.extend(update.x)
            if not isinstance(update.y, Undefined) and not isinstance(
                    trace.y, Undefined):
                trace.y.extend(update.y)
            if not isinstance(update.z, Undefined) and not isinstance(
                    trace.z, Undefined):
                trace.z.extend(update.z)
            if not isinstance(update.text, Undefined) and not isinstance(
                    trace.text, Undefined) and isinstance(trace.text, list):
                trace.text.extend(update.text)
            if not isinstance(update.width, Undefined) and not isinstance(
                    trace.width, Undefined) and isinstance(trace.width, list):
                trace.width.extend(update.width)
            if not isinstance(update.markerSize, Undefined) and not isinstance(
                    trace.marker, Undefined) and isinstance(
                        trace.marker, Marker):
                if isinstance(trace.marker.size, list):
                    trace.marker.size.extend(update.markerSize)
            if not isinstance(update.markerColor,
                              Undefined) and not isinstance(
                                  trace.marker, Undefined) and isinstance(
                                      trace.marker, Marker):
                if isinstance(trace.marker.color, list):
                    trace.marker.color.extend(update.markerColor)
            if not isinstance(update.markerOpacity,
                              Undefined) and not isinstance(
                                  trace.marker, Undefined) and isinstance(
                                      trace.marker, Marker):
                if isinstance(trace.marker.opacity, list):
                    trace.marker.opacity.extend(update.markerOpacity)
            if not isinstance(update.values, Undefined) and not isinstance(
                    trace.values, Undefined):
                trace.values.extend(update.values)
            if not isinstance(update.labels, Undefined) and not isinstance(
                    trace.labels, Undefined):
                trace.labels.extend(update.labels)
        await self.send_and_wait(ev)

