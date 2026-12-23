from tensorpc.dock import mui, three, plus, mark_create_layout, appctx

import dataclasses
from tensorpc.core.pfl.backends import MotionCanvas as mc
from tensorpc.core import pfl

from typing import Any

@dataclasses.dataclass
class AnimPos:
    px: mc.Signal

    @pfl.js.mark_js_compilable
    def x_value(self) -> Any:
        return self.px()

    @pfl.js.mark_js_compilable
    def x_text(self) -> Any:
        return "px=" + str(pfl.js.Math.round(float(self.px())))


FONT = "Inter, system-ui, sans-serif"
INK = "#18181b"
MUTED = "#52525b"

@dataclasses.dataclass
class Scene:

    @staticmethod
    @pfl.mark_pfl_compilable
    def signal_probe(view: mc.View2D) -> mc.Thread:
        anim: AnimPos = AnimPos(mc.createSignal(-320.0))
        frozen_x: Any = anim.px()

        direct: mc.Circle = mc.Circle({
            "size": 72.0,
            "fill": "#e13238",
            "x": anim.px,
            "y": -140.0,
        })
        bound: mc.Circle = mc.Circle({
            "size": 72.0,
            "fill": "#2563eb",
            "x": anim.x_value,
            "y": 0.0,
        })
        frozen: mc.Circle = mc.Circle({
            "size": 72.0,
            "fill": "#a1a1aa",
            "x": frozen_x,
            "y": 160.0,
        })
        readout: mc.Txt = mc.Txt({
            "text": anim.x_text,
            "fill": INK,
            "fontSize": 28.0,
            "fontFamily": FONT,
            "fontWeight": 700.0,
            "y": -300.0,
        })
        title: mc.Txt = mc.Txt({
            "text": "Signal probe",
            "fill": INK,
            "fontSize": 32.0,
            "fontWeight": 700.0,
            "fontFamily": FONT,
            "y": -420.0,
        })
        subtitle: mc.Txt = mc.Txt({
            "text":
            "red=direct signal   blue=bound method   gray=frozen px() snapshot",
            "fill": MUTED,
            "fontSize": 18.0,
            "fontFamily": FONT,
            "y": -372.0,
        })
        hint: mc.Txt = mc.Txt({
            "text":
            "If PFL signals are correct, red and blue travel together. Gray stays put.",
            "fill": MUTED,
            "fontSize": 16.0,
            "fontFamily": FONT,
            "y": -336.0,
        })
        label_direct: mc.Txt = mc.Txt({
            "text": "direct",
            "fill": "#e13238",
            "fontSize": 18.0,
            "fontFamily": FONT,
            "x": -520.0,
            "y": -140.0,
        })
        label_bound: mc.Txt = mc.Txt({
            "text": "bound",
            "fill": "#2563eb",
            "fontSize": 18.0,
            "fontFamily": FONT,
            "x": -520.0,
            "y": 0.0,
        })
        label_frozen: mc.Txt = mc.Txt({
            "text": "frozen",
            "fill": "#52525b",
            "fontSize": 18.0,
            "fontFamily": FONT,
            "x": -520.0,
            "y": 160.0,
        })
        view.add([
            title, subtitle, hint, readout, direct, bound, frozen, label_direct,
            label_bound, label_frozen
        ])
        yield from anim.px(320.0, 1.2)
        yield from mc.waitFor(0.2)
        yield from anim.px(-320.0, 0.8)
        yield from mc.waitFor(0.4)

class App:
    @mark_create_layout
    def my_layout(self):
        return mui.HBox([
            mui.MotionCanvasPlayer(
                Scene, Scene.signal_probe
            )
        ]).prop(flex=1)
