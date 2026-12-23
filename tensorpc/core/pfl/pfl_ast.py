from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pflang.pfl_ast import *  # noqa: F403
else:
    import sys
    from pflang import pfl_ast as _module

    sys.modules[__name__] = _module
