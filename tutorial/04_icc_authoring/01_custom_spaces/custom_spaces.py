"""
# Custom spaces as ICC profiles

Write a color space as two NumPy functions and turn it into an ICC profile of version 2, 4 or 5.
See the [ICC authoring guide](https://wzjoriv.github.io/python-lcms2/stable/guides/icc-authoring.html) for more.
"""

import numpy as np

import lcms2
from lcms2.icc import ICCSpace

# %% [markdown]
# A color space is `to_xyz` and `from_xyz` on `(..., n_channels)` arrays, with XYZ relative to D50. This one
# is RGB with gamma 1.8 and the sRGB primaries.

# %%
M = lcms2.spaces.srgb.matrix
M_inv = np.linalg.inv(M)


class Gamma18(lcms2.ColorSpace):
    n_channels = 3

    def to_xyz(self, rgb, /):
        return (rgb**1.8) @ M.T

    def from_xyz(self, xyz, /):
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
print(ICCSpace("gamma18.icc").transform(rgb, lcms2.spaces.srgb).round(5))
print(ICCSpace(gamma18.to_icc_profile(version=5).data).transform(rgb, lcms2.spaces.srgb).round(5))

# %% [markdown]
# `to_icc_profile` tells you how exact the profile is. A v2 or v4 profile holds exactly only per-channel
# curves and a matrix; anything else is sampled onto a lookup table, and `strict=True` raises
# `lcms2.ICCWriteError` instead. Version 5 compiles the functions into calculator elements and stays exact.


# %%
class Boosted(lcms2.ColorSpace):
    n_channels = 3

    def to_xyz(self, rgb, /):
        return 2.5 * rgb * (1 + rgb.mean(axis=-1, keepdims=True))

    def from_xyz(self, xyz, /):
        return xyz / 2.5 / (1 + xyz.mean(axis=-1, keepdims=True) / 2.5)


for version in (4, 5):
    info = Boosted().to_icc_profile(version=version)
    print(version, info.method, "exact:", info.exact)
try:
    Boosted().to_icc_profile(version=4, strict=True)
except lcms2.ICCWriteError as error:
    print("strict:", type(error).__name__)

# %% [markdown]
# Next: [4.2 Print CMYK](../02_print_cmyk/print_cmyk.py).
