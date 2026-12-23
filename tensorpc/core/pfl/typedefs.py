from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pflang.typedefs import *  # noqa: F403
else:
    import sys
    from pflang import typedefs as _module

    sys.modules[__name__] = _module
