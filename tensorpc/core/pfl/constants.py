from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pflang.constants import *  # noqa: F403
else:
    import sys
    from pflang import constants as _module

    sys.modules[__name__] = _module
