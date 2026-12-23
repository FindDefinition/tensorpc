from typing import Any, Callable, ContextManager, Optional, Set, Tuple


ALL_APP_CONTEXT_GETTERS: set[tuple[Callable[[], Any | None], Callable[[Any], ContextManager]]] = set()

