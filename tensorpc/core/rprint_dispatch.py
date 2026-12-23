from typing import Any, Optional, IO

try:
    import rich
    __rprint = rich.print
except ImportError:
    __rprint = print


def rprint(*objects: Any,
           sep: str = " ",
           end: str = "\n",
           file: IO[str] | None = None,
           flush: bool = False):
    return __rprint(*objects, sep=sep, end=end, file=file, flush=flush)
