from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pflang.core import *  # noqa: F403
else:
    import sys
    from pflang import core as _module

    sys.modules[__name__] = _module
