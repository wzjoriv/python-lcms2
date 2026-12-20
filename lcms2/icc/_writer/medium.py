"""
The ICC v4 perceptual reference medium used for the perceptual tables of v4 profiles.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ...colorimetry import D50

if TYPE_CHECKING:
    from ...spaces import ColorSpace

__all__ = ["PRM_BLACK", "PerceptualMedium"]

# Black of the ICC v4 perceptual reference medium; LittleCMS assumes it for v4 perceptual tables.
PRM_BLACK = np.array([0.00336, 0.0034731, 0.00287])


class PerceptualMedium:
    """`space` with XYZ black moved onto the v4 perceptual reference medium black, white kept."""

    def __init__(self, space: ColorSpace):
        self.space = space
        self.scale = 1.0 - PRM_BLACK / np.asarray(D50, dtype=np.float64)

    def __getattr__(self, name: str) -> Any:
        if "space" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.space, name)

    def to_xyz(self, device: np.ndarray) -> np.ndarray:
        return self.space.to_xyz(device) * self.scale + PRM_BLACK

    def from_xyz(self, xyz: np.ndarray) -> np.ndarray:
        return self.space.from_xyz((xyz - PRM_BLACK) / self.scale)
