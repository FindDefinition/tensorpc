"""Check TensorPC's bindings against outputs captured with its original compiler."""

import json
import time
from pathlib import Path

import numpy as np
import pytest

import pflang
from pflang.pfl_reg import STD_REGISTRY
from tensorpc.core import pfl
from tensorpc.core.pfl_extensions import js, motioncanvas, numpy, perfetto, pflpath


def test_js_extension_registry():
    assert js.Math is pflang.js.Math
    assert js.mark_js_compilable is pflang.js.mark_js_compilable
    assert js.ColorUtil is perfetto.ColorUtil
    assert js.Numpy is numpy.Numpy
    assert not hasattr(pflang.js, "ColorUtil")
    assert not hasattr(pflang, "pflpath")
    assert STD_REGISTRY is pfl.pfl_reg.STD_REGISTRY
    assert pfl.core.BACKEND_CONFIG_REGISTRY is pflang.core.BACKEND_CONFIG_REGISTRY

    # The original JS namespace, grouped by constructor policy.
    nonconstructible = """
        MotionCanvas.Signal MotionCanvas.Node MotionCanvas.View2D Math TypedArray
        BinpackResult PerfUtil MathUtil PerfettoColor PerfettoColorScheme ColorUtil
        Common NdArray Numpy
    """.split()
    constructible = """
        MotionCanvas.Rect MotionCanvas.Circle MotionCanvas.Txt MotionCanvas.Layout
        MotionCanvas.Camera
    """.split()
    functions = """
        MotionCanvas.waitFor MotionCanvas.all MotionCanvas.createRef MotionCanvas.createSignal
        len print int float bool str range next getRoot getItem getAttr cformat
        getItemPath concat matchCase matchCaseVarg npToList npGetSubArray
        npSliceFirstAxis ndarrayGetItem maximum array minimum clamp printForward
        not_null join where to_string
    """.split()
    for name in nonconstructible + constructible + functions:
        entry = STD_REGISTRY[name, "js"]
        assert entry.disable_dcls_ctor == (name in nonconstructible)
        assert entry.is_func == (name in functions)
    assert STD_REGISTRY["MotionCanvas.Rect", "js"].dcls is motioncanvas.Rect
    for cls, mapped in ((numpy.Numpy, np), (numpy.NdArray, np.ndarray), (js.PerfUtil, time)):
        entry = STD_REGISTRY.get_item_by_key(cls)
        assert entry is not None and entry.mapped is mapped


def test_perfetto_color():
    assert js.ColorUtil.getPerfettoColorRGB("attention") == (180, 167, 239)
    assert js.ColorUtil.getPerfettoSliceColorRGB("attention") == (180, 167, 239)
    assert js.ColorUtil.getPerfettoColorRGB("load 42") == (115, 117, 47)
    assert js.ColorUtil.getPerfettoSliceColorRGB("load 42") == (162, 172, 72)


@pytest.mark.parametrize("expression, expected", [
    ("len(a)", 3), ("Math.max(a[0], 5)", 5), ("a[1:3]", [2, 3]),
    ("getRoot().a", [1, 2, 3]), ("npToList(b)", [4, 5]),
])
def test_path_matches_legacy(expression, expected):
    compact = json.loads(Path(__file__).with_name("legacy_paths.json").read_text())
    data = {"a": [1, 2, 3], "b": np.array([4, 5])}
    node = pflpath.compile_pflpath(expression)
    assert isinstance(node, pflang.PFLExpr)
    assert pflpath.search(node, data) == expected
    assert pflpath.compile_pflpath_to_compact_str(expression) == compact[expression]


def _color(name: str) -> str:
    return js.ColorUtil.getPerfettoColor(name).base.cssString


def test_perfetto_compiles_with_standalone_parser():
    library = pflang.parse_func_to_pfl_library(_color)
    assert "ColorUtil" in json.dumps(library.dump_to_json_dict())
