"""
# Conversions

Convert single colors, CSS strings and arrays with one call to `lcms2.convert`.
"""

import numpy as np

import lcms2

# %% [markdown]
# `lcms2.convert(data, source, target)` takes profile or color space names. A list of integers is read as
# 8-bit RGB; Lab, XYZ and the analytic spaces come back as floats.

# %%
print(lcms2.convert([255, 0, 0], "sRGB", "Lab").round(2))
print(lcms2.convert([1.0, 0.0, 0.0], "sRGB", "oklab").round(4))

# %% [markdown]
# Colors can be CSS strings: `parse_color` gives floats in 0..1 and `to_hex` goes back. `parse_colors` reads
# a list into an `(n, 3)` array.

# %%
rgb = lcms2.parse_color("rebeccapurple")
print(rgb.round(3), lcms2.to_hex(rgb))
print(lcms2.convert(rgb, "sRGB", "Display P3").round(4))
print(lcms2.convert(lcms2.parse_colors(["red", "#00f", "rgb(0 128 0)"]), "sRGB", "Lab").round(1))

# %% [markdown]
# Arrays keep their shape, with channels on the last axis. The input dtype picks the pixel format: an ICC
# target keeps it, an analytic space such as `srgb-linear` returns floats, and `out_dtype` asks for another one.

# %%
img = np.random.default_rng(0).integers(0, 256, (2, 3, 3), dtype=np.uint8)
p3 = lcms2.convert(img, "sRGB", "Display P3")
print(img.dtype, "->", p3.dtype, p3.shape, p3[0, 0])
print(lcms2.convert(img, "sRGB", "Display P3", out_dtype=np.float32)[0, 0].round(4))
print(lcms2.convert(img.astype(np.uint16) * 257, "sRGB", "srgb-linear")[0, 0].round(4))

# %% [markdown]
# Names are case-insensitive. `Profile.builtins()` lists the profiles and `ColorSpace.list()` the spaces.

# %%
print(lcms2.Profile.builtins()[:6])
print(lcms2.ColorSpace.list()[:6])

# %% [markdown]
# Next: [1.2 Profiles](../02_profiles/profiles.py).
