"""Per-binding Algorithm state; numerical caches have operation-specific lifetimes."""

import torch
from torch import Tensor

from torchcst._builtin_callbacks import seal_functions as _seal_functions


def tensor_signature(tensor):
    if not isinstance(tensor, Tensor) or tensor.layout != torch.strided:
        return None
    if type(tensor) not in (Tensor, torch.nn.Parameter):
        if hasattr(tensor, "_local_tensor"):
            try:
                local = tensor._local_tensor
                return (
                    id(tensor),
                    type(tensor),
                    tensor.device,
                    tensor.dtype,
                    tensor.shape,
                    tensor.stride(),
                    tensor_signature(local),
                )
            except RuntimeError:
                return None
        try:
            from torch._subclasses.fake_tensor import FakeTensor

            if isinstance(tensor, FakeTensor):
                return None
        except ImportError:
            pass
    try:
        ptr = tensor.data_ptr()
    except RuntimeError:
        return None
    return (
        id(tensor),
        tensor.device,
        tensor.dtype,
        tensor.shape,
        tensor.stride(),
        ptr,
    )


class AlgorithmState:
    """Transient placement/workspace; the binding remains the state owner.

    Context/placement generations never certify decoded numerical values.
    Autograd saves belong to individual calls, not reusable workspace here.
    A non-atom operation can use this state without owning any AtomState.
    """

    def __init__(self, binding, algorithm, *, recipe, **configuration):
        self.binding = binding
        self.algorithm = algorithm
        self.recipe = recipe
        self.configuration = dict(configuration)
        self.context = None
        self.source_layout_version = None
        self.layout = None
        self.buffers = {}
        self._storage = None

    @property
    def atom_state(self):
        return getattr(self.binding, "atom_state", None)

    def _signature(self):
        owner = self.atom_state
        owned = (
            ()
            if owner is None
            else (
                id(owner),
                tensor_signature(owner.atoms.p),
                tuple(
                    (name, tensor_signature(value))
                    for name, value in sorted(owner.optimizer_state.fields.items())
                ),
            )
        )
        signature = getattr(self.binding, "state_signature", None)
        return owned, self.context, (() if signature is None else signature())

    def is_current(self):
        version = None if self.atom_state is None else self.atom_state.layout_version
        return (
            self.source_layout_version == version
            and self._storage is not None
            and self._storage == self._signature()
        )

    def mark_current(self):
        self.source_layout_version = (
            None if self.atom_state is None else self.atom_state.layout_version
        )
        self._storage = self._signature()

    def invalidate(self):
        self.source_layout_version = None
        self._storage = None
        self.layout = None
        self.buffers.clear()


# Optional prepared updates may specialize only these original definitions.

_seal_functions(globals())
