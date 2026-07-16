
import dataclasses
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch

from tensorpc.core.tree_id import UniqueTreeIdForTree

@dataclasses.dataclass
class PytorchNodeMeta:
    op: str
    module_id: UniqueTreeIdForTree | None = None
    # (module_id, module_qname)
    module_stack: list[tuple[str, str]] | None = None
    module_qname: str | None = None
    output_desps: Sequence[Any] | None = None
    is_merged: bool = False
    ftree_id: str | None = None
    is_io_node: bool = False
    io_name: str | None = None
    stack_trace: str | None = None
    additional_args: dict[str, Any] | None = None
    op_sig: str | None = None

@dataclasses.dataclass
class EdgeTensorMeta:
    raw: Any  # FakeTensor or SymInt

    def get_memory_size(self) -> int:
        if isinstance(self.raw, torch.Tensor):
            return self.raw.nbytes
        return 0