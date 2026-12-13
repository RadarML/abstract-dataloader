"""Data type system framework following the [ADL recommendations](./types.md).

!!! abstract "Programming Model"

    - Declare types as dataclasses using the provided [`dataclass`][.]
        decorator, which registers them to the global optree namespace.
    - Make each class generic over an array type bounded by
        [`ArrayLike`][.], e.g., `class Image[TArray: ArrayLike]`, so that it
        can hold `torch.Tensor`, `jax.Array` or `np.ndarray`.
"""

from dataclasses import field
from typing import (
    Any,
    Protocol,
    TypeVar,
    dataclass_transform,
    runtime_checkable,
)

from optree.dataclasses import dataclass as _optree_dataclass


@dataclass_transform(field_specifiers=(field,))
def dataclass(cls):  # noqa: D103
    """A dataclass decorator which registers into optree's global namespace."""
    return _optree_dataclass(cls, namespace='')


@runtime_checkable
class ArrayLike(Protocol):
    """Array type, e.g., `torch.Tensor | jax.Array | np.ndarray`.

    Use this type to specify arbitrary array types.
    """

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> Any: ...


TArray = TypeVar("TArray", bound=ArrayLike)
"""Type variable for [`ArrayLike`][^.] types.

Prefer declaring a type parameter directly instead (e.g.,
`class Image[TArray: ArrayLike]`); this module-level `TypeVar` is kept for
backwards compatibility.
"""
