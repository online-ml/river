"""Decomposition.

Online matrix decompositions that learn a low-dimensional representation of a
stream one observation or mini-batch at a time.

"""

from __future__ import annotations

from .opca import OnlinePCA

__all__ = ["OnlinePCA"]
