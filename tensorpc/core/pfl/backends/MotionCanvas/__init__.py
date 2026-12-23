from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorpc.core.pfl_extensions.motioncanvas import *  # noqa: F403
else:
    import sys
    from tensorpc.core.pfl_extensions import motioncanvas as _module

    sys.modules[__name__] = _module
