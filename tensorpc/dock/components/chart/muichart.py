import asyncio
import base64
from collections.abc import Sequence
import enum
from tensorpc.core import core_io
import tensorpc.core.dataclass_dispatch as dataclasses
from typing import (TYPE_CHECKING, Any, Callable, Coroutine, Dict, Iterable,
                    List, Optional, Tuple, Type, TypeVar, Union)

from tensorpc.core.asynctools import cancel_task
from tensorpc.dock.core.appcore import Event
from tensorpc.dock.core.common import (handle_standard_event)
from typing_extensions import Literal, TypeAlias

from tensorpc.dock.core.component import (AppEvent, AppEventType, BasicProps, Component,
                    ContainerBase, FrontendEventType, NumberType, T_child,
                    TaskLoopEvent, UIEvent, UIRunStatus, UIType, Undefined,
                    undefined, as_dict_no_undefined)
from tensorpc.dock.components.mui import IFrame, MUIComponentBase, ValueType

@dataclasses.dataclass
class ScatterValueType:
    x: NumberType
    y: NumberType
    z: Any | Undefined = undefined
    id: str | NumberType | Undefined = undefined

@dataclasses.dataclass
class ScatterDatasetKeyType:
    x: str
    y: str
    z: str | Undefined = undefined
    id: str | Undefined = undefined

@dataclasses.dataclass
class CommonSeriesType:
    id: str | NumberType | Undefined = undefined
    color: str | Undefined = undefined
    labelMarkType: Literal["circle", "square", "square"] | Undefined = undefined
    xAxisId: str | Undefined = undefined
    yAxisId: str | Undefined = undefined
    stack: str | Undefined = undefined
    stackOffset: Literal["none", "expand", "diverging", "silhouette", "wiggle"] | Undefined = undefined
    stackOrder: Literal["reverse", "none", "appearance", "ascending", "descending", "insideOut"] | Undefined = undefined

@dataclasses.dataclass
class BarSeries(CommonSeriesType):
    data: Sequence[NumberType | None] | Undefined = undefined
    dataKey: str | Undefined = undefined
    label: str | Undefined = undefined
    layout: Literal["horizontal", "vertical"] | Undefined = undefined
    stackOffset: Literal["none", "expand", "diverging", "silhouette", "wiggle"] | Undefined = undefined
    minBarSize: NumberType | Undefined = undefined

@dataclasses.dataclass
class LineSeries(CommonSeriesType):
    data: Sequence[NumberType | None] | Undefined = undefined
    dataKey: str | Undefined = undefined
    label: str | Undefined = undefined
    curve: Literal["linear", "step", "catmullRom", "monotoneX", "monotoneY", "natural", "stepBefore", "stepAfter", "bumpY", "bumpX"] | Undefined = undefined
    strictStepCurve: bool | Undefined = undefined
    showMark: bool | Undefined = undefined
    shape: Literal['circle', 'cross', 'diamond', 'square', 'star', 'triangle', 'wye'] | Undefined = undefined
    disableHighlight: bool | Undefined = undefined
    connectNulls: bool | Undefined = undefined
    stackOffset: Literal["none", "expand", "diverging", "silhouette", "wiggle"] | Undefined = undefined
    baseline: NumberType | Literal["min", "max"] | Undefined = undefined

@dataclasses.dataclass
class ScatterSeriesPreview:
    markerSize: NumberType | Undefined = undefined


@dataclasses.dataclass
class ScatterSeries(CommonSeriesType):
    data: Sequence[ScatterValueType] | Undefined = undefined
    markerSize: NumberType | Undefined = undefined
    datasetKeys: ScatterDatasetKeyType | Undefined = undefined
    label: str | Undefined = undefined
    disableHover: bool | Undefined = undefined
    zAxisId: str | Undefined = undefined
    preview: ScatterSeriesPreview | Undefined = undefined

@dataclasses.dataclass
class ChartsAxisHighlightProps:
    x: Literal['none', 'line', 'band'] | Undefined = undefined
    y: Literal['none', 'line', 'band'] | Undefined = undefined

@dataclasses.dataclass
class ChartsGridProps:
    vertical: bool | Undefined = undefined
    horizontal: bool | Undefined = undefined

@dataclasses.dataclass
class AxisItemIdentifier:
    axisId: str | NumberType
    dataIndex: NumberType

@dataclasses.dataclass
class HighlightItemData:
    seriesId: str | NumberType
    dataIndex: NumberType

@dataclasses.dataclass
class ChartMargin:
    left: NumberType
    right: NumberType
    top: NumberType
    bottom: NumberType

@dataclasses.dataclass
class CommonAxisConfig:
    id: str | NumberType | Undefined = undefined
    min: NumberType | Undefined = undefined
    max: NumberType | Undefined = undefined
    data: Sequence[Any] | Undefined = undefined
    dataKey: str | Undefined = undefined
    hideTooltip: bool | Undefined = undefined
    reverse: bool | Undefined = undefined
    domainLimit: Literal['nice', 'strict'] | Undefined = undefined
    ignoreTooltip: bool | Undefined = undefined

@dataclasses.dataclass
class ChartsAxisProps:
    tickMaxStep: NumberType | Undefined = undefined
    tickMinStep: NumberType | Undefined = undefined
    tickNumber: NumberType | Undefined = undefined
    tickPlacement: Literal['start', 'end', 'middle', 'extremities'] | Undefined = undefined
    tickLabelPlacement: Literal['middle', 'tick'] | Undefined = undefined
    axisId: str | NumberType | Undefined = undefined
    disableLine: bool | Undefined = undefined
    disableTicks: bool | Undefined = undefined
    # tickLabelStyle: Union[Dict[str, Any], Undefined] = undefined
    # labelStyle: Union[Dict[str, Any], Undefined] = undefined
    # tickLabelInterval: Union[Literal['auto'], Callable[[Any, NumberType], bool], Undefined] = undefined
    label: str | Undefined = undefined
    tickSize: NumberType | Undefined = undefined
    scaleType: Literal['time', 'utc', 'linear', 'sqrt', 'pow', 'log', 'symlog', 'point', 'band'] | Undefined = undefined

    position: Literal['top', 'bottom', 'left', 'right', 'none'] | Undefined = undefined
    # only available when type is band (bar chart)
    categoryGapRatio: NumberType | Undefined = undefined
    barGapRatio: NumberType | Undefined = undefined

@dataclasses.dataclass
class XAxis(CommonAxisConfig, ChartsAxisProps):
    tickLabelMinGap: NumberType | Undefined = undefined

@dataclasses.dataclass
class YAxis(CommonAxisConfig, ChartsAxisProps):
    pass

@dataclasses.dataclass
class ZAxis:
    id: str | Undefined = undefined
    data: Sequence[Any] | Undefined = undefined
    dataKey: str | Undefined = undefined
    min: NumberType | Undefined = undefined
    max: NumberType | Undefined = undefined


@dataclasses.dataclass
class BarChartProps(BasicProps):
    series: Sequence[BarSeries] = dataclasses.field(default_factory=list)
    dataset: Sequence[Any] | Undefined = undefined
    axisHighlight: ChartsAxisHighlightProps | Undefined = undefined
    borderRadius: NumberType | Undefined = undefined
    disableAxisListener: bool | Undefined = undefined
    grid: ChartsGridProps | Undefined = undefined
    width: NumberType | Undefined = undefined
    height: NumberType | Undefined = undefined
    margin: ChartMargin | Undefined = undefined
    hideLegend: bool | Undefined = undefined
    highlightedAxis: Sequence[AxisItemIdentifier] | Undefined = undefined
    highlightedItem: HighlightItemData | Undefined = undefined
    layout: Literal['horizontal', 'vertical'] | Undefined = undefined
    showToolbar: bool | Undefined = undefined
    skipAnimation: bool | Undefined = undefined
    xAxis: Sequence[XAxis] | Undefined = undefined
    yAxis: Sequence[YAxis] | Undefined = undefined

@dataclasses.dataclass
class LineChartProps(BasicProps):
    series: Sequence[LineSeries] = dataclasses.field(default_factory=list)
    dataset: Sequence[Any] | Undefined = undefined
    axisHighlight: ChartsAxisHighlightProps | Undefined = undefined
    disableAxisListener: bool | Undefined = undefined
    grid: ChartsGridProps | Undefined = undefined
    width: NumberType | Undefined = undefined
    height: NumberType | Undefined = undefined
    margin: ChartMargin | Undefined = undefined
    hideLegend: bool | Undefined = undefined
    highlightedAxis: Sequence[AxisItemIdentifier] | Undefined = undefined
    highlightedItem: HighlightItemData | Undefined = undefined
    showToolbar: bool | Undefined = undefined
    skipAnimation: bool | Undefined = undefined
    xAxis: Sequence[XAxis] | Undefined = undefined
    yAxis: Sequence[YAxis] | Undefined = undefined
    lineWidth: NumberType | Undefined = undefined

@dataclasses.dataclass
class ScatterChartProps(BasicProps):
    series: Sequence[ScatterSeries] = dataclasses.field(default_factory=list)
    dataset: Sequence[Any] | Undefined = undefined
    axisHighlight: ChartsAxisHighlightProps | Undefined = undefined
    disableAxisListener: bool | Undefined = undefined
    grid: ChartsGridProps | Undefined = undefined
    width: NumberType | Undefined = undefined
    height: NumberType | Undefined = undefined
    margin: ChartMargin | Undefined = undefined
    hideLegend: bool | Undefined = undefined
    highlightedAxis: Sequence[AxisItemIdentifier] | Undefined = undefined
    highlightedItem: HighlightItemData | Undefined = undefined
    showToolbar: bool | Undefined = undefined
    skipAnimation: bool | Undefined = undefined
    xAxis: Sequence[XAxis] | Undefined = undefined
    yAxis: Sequence[YAxis] | Undefined = undefined
    zAxis: Sequence[ZAxis] | Undefined = undefined

@dataclasses.dataclass
class SparkLineClipAreaOffset:
    top: NumberType | Undefined = undefined
    bottom: NumberType | Undefined = undefined
    left: NumberType | Undefined = undefined
    right: NumberType | Undefined = undefined

@dataclasses.dataclass
class SparkLineChartProps(BasicProps):
    data: Sequence[NumberType] = dataclasses.field(default_factory=list)
    dataset: Sequence[Any] | Undefined = undefined
    axisHighlight: ChartsAxisHighlightProps | Undefined = undefined
    disableAxisListener: bool | Undefined = undefined
    grid: ChartsGridProps | Undefined = undefined
    width: NumberType | Undefined = undefined
    height: NumberType | Undefined = undefined
    margin: ChartMargin | Undefined = undefined
    highlightedAxis: Sequence[AxisItemIdentifier] | Undefined = undefined
    highlightedItem: HighlightItemData | Undefined = undefined
    skipAnimation: bool | Undefined = undefined
    xAxis: Sequence[XAxis] | Undefined = undefined
    yAxis: Sequence[YAxis] | Undefined = undefined
    clipAreaOffset: SparkLineClipAreaOffset | Undefined = undefined
    disableClipping: bool | Undefined = undefined
    disableVoronoi: bool | Undefined = undefined
    plotType: Literal["line", "bar"] | Undefined = undefined
    showHighlight: bool | Undefined = undefined
    showTooltip: bool | Undefined = undefined
    voronoiMaxRadius: NumberType | Undefined = undefined
    # only available when plotType is line
    curve: Literal["linear", "step", "catmullRom", "monotoneX", "monotoneY", "natural", "stepBefore", "stepAfter", "bumpY", "bumpX"] | Undefined = undefined
    baseline: NumberType | Literal["min", "max"] | Undefined = undefined
    area: bool | Undefined = undefined
    lineWidth: NumberType | Undefined = undefined

@dataclasses.dataclass
class BarItemIdentifier:
    type: str
    seriesId: str | NumberType
    dataIndex: NumberType


@dataclasses.dataclass
class LineItemIdentifier:
    type: str
    seriesId: str | NumberType
    dataIndex: NumberType | Undefined = undefined

@dataclasses.dataclass
class ChartsAxisData:
    dataIndex: NumberType
    axisValue: NumberType | str
    seriesValues: dict[str, NumberType | None]

@dataclasses.dataclass
class ScatterItemIdentifier:
    type: str
    seriesId: str | NumberType
    dataIndex: NumberType

class BarChart(MUIComponentBase[BarChartProps]):
    def __init__(self) -> None:
        super().__init__(UIType.MUIBarChart,
                         BarChartProps,
                         allowed_events=[
                            FrontendEventType.ChartItemClick,
                            FrontendEventType.ChartAxisClick,
                        ])
        self.event_item_click = self._create_event_slot(FrontendEventType.ChartItemClick,
            converter=lambda x: BarItemIdentifier(**x))
        self.event_axis_click = self._create_event_slot(FrontendEventType.ChartAxisClick,
            converter=lambda x: ChartsAxisData(**x) if x is not None else None)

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

class LineChart(MUIComponentBase[LineChartProps]):
    def __init__(self) -> None:
        super().__init__(UIType.MUILineChart,
                         LineChartProps,
                         allowed_events=[
                            FrontendEventType.ChartLineClick,
                            FrontendEventType.ChartAreaClick,
                            FrontendEventType.ChartAxisClick,
                            FrontendEventType.ChartMarkClick,
                        ])
        self.event_line_click = self._create_event_slot(FrontendEventType.ChartLineClick,
            converter=lambda x: LineItemIdentifier(**x))
        self.event_area_click = self._create_event_slot(FrontendEventType.ChartAreaClick,
            converter=lambda x: LineItemIdentifier(**x))
        self.event_axis_click = self._create_event_slot(FrontendEventType.ChartAxisClick,
            converter=lambda x: ChartsAxisData(**x) if x is not None else None)
        self.event_mark_click = self._create_event_slot(FrontendEventType.ChartMarkClick,
            converter=lambda x: LineItemIdentifier(**x))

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

class ScatterChart(MUIComponentBase[ScatterChartProps]):
    def __init__(self) -> None:
        super().__init__(UIType.MUIScatterChart,
                         ScatterChartProps,
                         allowed_events=[
                            FrontendEventType.ChartItemClick,
                            FrontendEventType.ChartAxisClick
                        ])
        self.event_item_click = self._create_event_slot(FrontendEventType.ChartItemClick,
            converter=lambda x: ScatterItemIdentifier(**x))
        self.event_axis_click = self._create_event_slot(FrontendEventType.ChartAxisClick,
            converter=lambda x: ChartsAxisData(**x) if x is not None else None)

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

class SparkLineChart(MUIComponentBase[SparkLineChartProps]):
    def __init__(self) -> None:
        super().__init__(UIType.MUISparkLineChart,
                         SparkLineChartProps,
                         allowed_events=[
                            FrontendEventType.ChartItemClick,
                            FrontendEventType.ChartAxisClick
                        ])
        self.event_item_click = self._create_event_slot(FrontendEventType.ChartItemClick,
            converter=lambda x: ScatterItemIdentifier(**x))
        self.event_axis_click = self._create_event_slot(FrontendEventType.ChartAxisClick,
            converter=lambda x: ChartsAxisData(**x) if x is not None else None)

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


def _main():
    BarChartProps(
        series=[
            BarSeries(data=[4, 3, 5]),
            BarSeries(data=[1, 6, 3]),
            BarSeries(data=[2, 5, 6]),
        ],
        xAxis=[XAxis(data=["A", "B", "C"])],
    )

if __name__ == "__main__":
    _main()