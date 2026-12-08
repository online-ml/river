"""Decomposition."""

from __future__ import annotations

from .odmd import OnlineDMD, OnlineDMDwC
from .osvd import OnlineSVD

__all__ = [
    "OnlineDMD",
    "OnlineDMDwC",
    "OnlineSVD",
]
