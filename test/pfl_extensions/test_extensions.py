"""Check TensorPC's optional bindings against its original PFL implementation."""

import json

import numpy as np
import pytest

import pflang
from pflang.pfl_reg import STD_REGISTRY
from tensorpc.core import pfl as legacy
from tensorpc.core.pfl_extensions import js, motioncanvas, numpy, perfetto, pflpath


def test_js_extension_registry():
    assert js.Math is pflang.js.Math
    assert js.mark_js_compilable is pflang.js.mark_js_compilable
    assert js.ColorUtil is perfetto.ColorUtil
    assert js.Numpy is numpy.Numpy
    assert not hasattr(pflang.js, "ColorUtil")
    assert not hasattr(pflang, "pflpath")
    assert STD_REGISTRY is not legacy.pfl_reg.STD_REGISTRY

    for key, original in legacy.pfl_reg.STD_REGISTRY.items():
        if original.backend == "js":
            extension = STD_REGISTRY[key]
            assert extension.mapped is original.mapped
            assert extension.disable_dcls_ctor == original.disable_dcls_ctor
            assert extension.is_func == original.is_func
    assert STD_REGISTRY.get_item_by_key(motioncanvas.Rect).mapped_name == "MotionCanvas.Rect"
    assert STD_REGISTRY.get_item_by_key(numpy.Numpy).mapped is np


def test_perfetto_color():
    for name in ("attention", "load 42"):
        assert js.ColorUtil.getPerfettoColorRGB(name) == legacy.js.ColorUtil.getPerfettoColorRGB(name)
        assert js.ColorUtil.getPerfettoSliceColorRGB(name) == legacy.js.ColorUtil.getPerfettoSliceColorRGB(name)


@pytest.mark.parametrize("expression", [
    "len(a)", "Math.max(a[0], 5)", "a[1:3]", "getRoot().a", "npToList(b)",
])
def test_path_matches_legacy(expression):
    data = {"a": [1, 2, 3], "b": np.array([4, 5])}
    node = pflpath.compile_pflpath(expression)
    assert isinstance(node, pflang.PFLExpr)
    assert pflpath.search(node, data) == legacy.pflpath.search(expression, data)
    assert pflpath.compile_pflpath_to_compact_str(expression) == legacy.compile_pflpath_to_compact_str(expression)


def _color(name: str) -> str:
    return js.ColorUtil.getPerfettoColor(name).base.cssString


def test_perfetto_compiles_with_standalone_parser():
    library = pflang.parse_func_to_pfl_library(_color)
    assert "ColorUtil" in json.dumps(library.dump_to_json_dict())
