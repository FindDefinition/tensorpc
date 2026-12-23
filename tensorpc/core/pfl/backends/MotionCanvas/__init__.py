"""PFL stdlib for Canvas Commons / Motion Canvas scenes (JS backend).

Python writes ``mc.Rect({...})``; JS codegen emits ``new MotionCanvas.Rect({...})``.
The JS ``MotionCanvas`` namespace is ``@canvas-commons/2d`` plus core helpers
(``all``, ``waitFor``, ``createRef``, ``createSignal``).
"""
from typing import Any, Generator, overload

import dataclasses

from ...pfl_reg import register_pfl_std

Thread = Generator[Any, None, None]


@register_pfl_std(mapped_name="MotionCanvas.Signal", backend="js",
                  disable_dcls_ctor=True)
@dataclasses.dataclass
class Signal:
    @overload
    def __call__(self) -> Any: ...

    @overload
    def __call__(self, value: Any) -> None: ...

    @overload
    def __call__(self, value: Any, duration: float) -> Thread: ...

    def __call__(self, value: Any = None,
                 duration: float | None = None) -> Any:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    def save(self) -> None:
        raise NotImplementedError

    def isInitial(self) -> bool:
        raise NotImplementedError

    def getInitial(self) -> Any:
        raise NotImplementedError

    def raw(self) -> Any:
        raise NotImplementedError


@register_pfl_std(mapped_name="MotionCanvas.Node", backend="js",
                  disable_dcls_ctor=True)
@dataclasses.dataclass
class Node:
    def fill(self, value: str, duration: float | None = None) -> Thread:
        raise NotImplementedError

    def stroke(self, value: str, duration: float | None = None) -> Thread:
        raise NotImplementedError

    def lineWidth(self, value: float, duration: float | None = None) -> Thread:
        raise NotImplementedError

    def x(self, value: float, duration: float | None = None) -> Thread:
        raise NotImplementedError

    def y(self, value: float, duration: float | None = None) -> Thread:
        raise NotImplementedError

    def opacity(self, value: float, duration: float | None = None) -> Thread:
        raise NotImplementedError

    def rotation(self, value: float, duration: float | None = None) -> Thread:
        raise NotImplementedError

    def add(self, nodes: Any) -> None:
        raise NotImplementedError


@register_pfl_std(mapped_name="MotionCanvas.Rect", backend="js")
@dataclasses.dataclass
class Rect(Node):
    args: Any


@register_pfl_std(mapped_name="MotionCanvas.Circle", backend="js")
@dataclasses.dataclass
class Circle(Node):
    args: Any


@register_pfl_std(mapped_name="MotionCanvas.Txt", backend="js")
@dataclasses.dataclass
class Txt(Node):
    args: Any

    def text(self, value: str, duration: float | None = None) -> Thread:
        raise NotImplementedError


@register_pfl_std(mapped_name="MotionCanvas.Layout", backend="js")
@dataclasses.dataclass
class Layout(Node):
    args: Any


@register_pfl_std(mapped_name="MotionCanvas.Camera", backend="js")
@dataclasses.dataclass
class Camera(Node):
    args: Any

    def zoom(self, value: float, duration: float | None = None) -> Thread:
        raise NotImplementedError

    def centerOn(self, target: Any, duration: float) -> Thread:
        raise NotImplementedError

    def reset(self, duration: float) -> Thread:
        raise NotImplementedError


@register_pfl_std(mapped_name="MotionCanvas.View2D", backend="js",
                  disable_dcls_ctor=True)
@dataclasses.dataclass
class View2D(Node):
    def fill(self, value: str, duration: float | None = None) -> Thread:
        raise NotImplementedError

    def add(self, nodes: Any) -> None:
        raise NotImplementedError


@register_pfl_std(mapped_name="MotionCanvas.waitFor", backend="js")
def waitFor(duration: float) -> Thread:
    raise NotImplementedError

@register_pfl_std(mapped_name="MotionCanvas.all", backend="js")
def all(*threads: Thread) -> Thread:
    raise NotImplementedError

@register_pfl_std(mapped_name="MotionCanvas.createRef", backend="js")
def createRef() -> Any:
    raise NotImplementedError

@register_pfl_std(mapped_name="MotionCanvas.createSignal", backend="js")
def createSignal(initial: Any) -> Signal:
    raise NotImplementedError
