"""Split a polynomial into a dominant FP64 block and a separately evaluated residual.

The input is always a complete FP64 table. Leave the physical branch, phase
coordinate, local argument, leading terms and line-of-sight sums in FP64.
Compact panels carry their own unsigned storage type at the FFI boundary.
"""

import sys
from dataclasses import dataclass

import numpy as np

from .debye_pair import Layout


@dataclass(frozen=True)
class Panel:
    grid: Layout
    leading: int
    compact: bool

    def __post_init__(self):
        n = self.grid.degree + 1
        if self.leading not in (4, 6) or n <= self.leading or n % 2 or self.grid.tile != 1:
            raise ValueError("Require two complete even blocks with contiguous coefficients")
        if not self.grid.mixed_branch or type(self.compact) is not bool:
            raise ValueError("Use this layout only with the crossing-aware kernel")

    @property
    def pairs(self):
        """Number of aligned 16-byte words per segment."""
        tail = self.grid.degree + 1 - self.leading
        return self.leading + (tail // 2 if self.compact else tail)

    @property
    def knots(self):
        return self.grid.segments * self.pairs

    def encode(self, table):
        if (
            table.ndim != 3
            or table.shape[1:] != (self.grid.knots, 2)
            or table.dtype != np.float64
            or not np.isfinite(table).all()
        ):
            raise ValueError("Expected two real double-precision coefficients per degree")
        if not self.compact:
            return np.ascontiguousarray(table)
        if sys.byteorder != "little":
            raise ValueError("The device expects little-endian float pairs")
        x = table.reshape(len(table), self.grid.segments, self.grid.degree + 1, 2)
        words = np.empty((*x.shape[:2], self.pairs, 2), dtype=np.uint64)
        words[:, :, : self.leading] = x[:, :, : self.leading].view(np.uint64)
        # One vector carries (a_n, b_n, a_{n+1}, b_{n+1}). Keep it opaque
        # to XLA. Interpreting these bits as a floating value can alter NaNs.
        residual = np.ascontiguousarray(x[:, :, self.leading :], dtype=np.float32)
        if not np.isfinite(residual).all():
            raise ArithmeticError("Residual coefficients overflow binary32")
        end = words[:, :, self.leading :]
        end[...] = residual.view(np.uint64).reshape(end.shape)
        return words.reshape(len(table), self.knots, 2)


UNIT = Layout(1, 11, 1, True)
PANELS = {
    "blocks64": Panel(UNIT, 6, False),
    "residual6": Panel(UNIT, 6, True),
    "residual4": Panel(UNIT, 4, True),
}
