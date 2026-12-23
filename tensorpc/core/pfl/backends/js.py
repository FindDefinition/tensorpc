from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorpc.core.pfl_extensions.js import *  # noqa: F403
else:
    import sys
    from tensorpc.core.pfl_extensions import js as _module

    sys.modules[__name__] = _module
