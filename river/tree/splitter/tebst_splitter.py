from __future__ import annotations

import typing

from ..split_criterion.base import RegressionTarget
from .ebst_splitter import EBSTSplitter

if typing.TYPE_CHECKING:
    from river.base.typing import Target


class TEBSTSplitter(EBSTSplitter):
    """Truncated E-BST.

    Variation of E-BST that rounds the incoming feature values before passing them to the binary
    search tree (BST). By doing so, the attribute observer might reduce its processing time and
    memory usage since small variations in the input values will end up being mapped to the same
    BST node.

    Parameters
    ----------
    digits
        The number of decimal places used to round the input feature values.

    """

    def __init__(self, digits: int = 1) -> None:
        super().__init__()
        self.digits = digits

    def update(self, att_val: float | None, target_val: RegressionTarget, w: float) -> None:
        try:
            att_val = round(typing.cast(float, att_val), self.digits)
            if type(self) is not TEBSTSplitter or not self._update_native(att_val, target_val, w):
                super().update(att_val, target_val, w)
        except TypeError:  # feature value is None
            pass

    def cond_proba(self, att_val: float | None, target_val: Target) -> float:
        """Not implemented in regression splitters."""
        raise NotImplementedError
