"""
# Custom spaces as ICC profiles

Write a color space as two NumPy functions and turn it into an ICC profile of version 2, 4 or 5.
"""

from pathlib import Path

import numpy as np

import lcms2
from lcms2.icc import ICCSpace
from lcms2.spaces import ColorSpace

# %% [markdown]
# A color space is `to_xyz` and `from_xyz` on `(..., n_channels)` arrays, with XYZ relative to D50. This one
# is RGB with gamma 1.8 and the sRGB primaries.

# %%
M = lcms2.spaces.srgb.matrix
M_inv = np.linalg.inv(M)


class Gamma18(ColorSpace):
    n_channels = 3

    def to_xyz(self, rgb):
        return (rgb**1.8) @ M.T

    def from_xyz(self, xyz):
        return np.clip(xyz @ M_inv.T, 0, None) ** (1 / 1.8)


gamma18 = Gamma18()
rgb = np.array([[0.2, 0.5, 0.8], [0.9, 0.1, 0.3]])
print(gamma18.transform(rgb, lcms2.spaces.srgb).round(5))

# %% [markdown]
# `to_icc_profile` picks the most exact ICC form and returns the bytes, the method and the reasons. Built-in
# spaces such as `lcms2.spaces.oklab` write profiles the same way.

# %%
for version in (2, 4, 5):
    info = gamma18.to_icc_profile(version=version)
    print(version, info.method, len(info.data), "bytes")

# %% [markdown]
# `Profile(space)` builds a LittleCMS profile, ready for transforms and saving. `ICCSpace` reads a profile
# back in pure NumPy, version 5 included.

# %%
profile = lcms2.Profile(gamma18)
profile.save("gamma18.icc")
print(lcms2.convert(rgb, profile, "sRGB").round(5))
print(ICCSpace(Path("gamma18.icc").read_bytes()).transform(rgb, lcms2.spaces.srgb).round(5))
print(ICCSpace(gamma18.to_icc_profile(version=5).data).transform(rgb, lcms2.spaces.srgb).round(5))

# %% [markdown]
# Next: [4.2 Tone curves](../02_tone_curves/tone_curves.py).
