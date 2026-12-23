from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pflang.loggers import *  # noqa: F403
else:
    import sys
    from pflang import loggers as _module

    sys.modules[__name__] = _module
