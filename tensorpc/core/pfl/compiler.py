from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pflang.compiler import *  # noqa: F403
else:
    import sys
    from pflang import compiler as _module

    sys.modules[__name__] = _module
