"""Check legacy PFL imports in fresh processes, including eager registration."""

import os
import subprocess
import sys
from importlib import import_module

import pytest


@pytest.mark.parametrize("first", ["pflang", "tensorpc"])
def test_import_order(first):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, __file__, first], check=True, env=env)


def check_imports(first):
    import_module(first)
    import pflang
    from tensorpc.core import pfl
    from tensorpc.core.pfl.backends import MotionCanvas
    from tensorpc.core.pfl.backends.MotionCanvas import View2D
    from tensorpc.core.pfl_extensions import js, motioncanvas, pflpath

    for name in ("compiler", "constants", "core", "evaluator", "loggers", "parser",
                 "passes", "pfl_ast", "pfl_reg", "typedefs", "utils"):
        legacy = import_module(f"tensorpc.core.pfl.{name}")
        assert legacy is getattr(pfl, name) is import_module(f"pflang.{name}")

    assert pfl.PFLLibrary is pflang.PFLLibrary
    assert pfl.PFLExprType is pflang.PFLExprType
    assert pfl.pflpath is pflpath is import_module("tensorpc.core.pfl.pflpath")
    assert pfl.js is pfl.backends.js is js is import_module("tensorpc.core.pfl.backends.js")
    assert MotionCanvas is motioncanvas and View2D is motioncanvas.View2D
    assert pfl.backends is not pflang.backends
    assert pflang.js is pflang.backends.js and not hasattr(pflang.js, "ColorUtil")
    assert not hasattr(pflang.backends, "MotionCanvas")
    view = pflang.pfl_reg.STD_REGISTRY.get_item_by_key(View2D)
    assert view is not None and view.mapped_name == "MotionCanvas.View2D"

    config = pfl.PFLParseConfig()
    pfl.register_backend("test_import_order", config)
    assert pflang.core.BACKEND_CONFIG_REGISTRY["test_import_order"] is config


if __name__ == "__main__":
    check_imports(sys.argv[1])
