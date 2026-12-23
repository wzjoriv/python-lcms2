"""
# Conversions

Convert single colors, CSS strings and arrays with one call to `lcms2.convert`.
See the [quickstart](https://wzjoriv.github.io/python-lcms2/stable/start/quickstart.html) for more.
"""

import numpy as np

import lcms2

# %% [markdown]
# `lcms2.convert(data, source, target)` takes profile or color space names. A list of integers is read as
# 8-bit RGB (16-bit when a value exceeds 255); Lab, XYZ and the analytic spaces (such as `oklab`, see
# [3.1 Spaces](../../03_color_science/01_spaces/spaces.py)) come back as floats.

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
# Arrays keep their shape, with channels on the last axis. The input dtype picks the pixel format: RGB and CMYK
# profile targets keep it; Lab, XYZ and analytic spaces such as `srgb-linear` return floats, and `out_dtype` asks
# for another one.

# %%
img = np.random.default_rng(0).integers(0, 256, (2, 3, 3), dtype=np.uint8)
p3 = lcms2.convert(img, "sRGB", "Display P3")
print(img.dtype, "->", p3.dtype, p3.shape, p3[0, 0])
print(lcms2.convert(img, "sRGB", "Display P3", out_dtype=np.float32)[0, 0].round(4))
print(lcms2.convert(img.astype(np.uint16) * 257, "sRGB", "srgb-linear")[0, 0].round(4))

# %% [markdown]
# Names are case-insensitive. `Profile.names()` lists the profiles and `ColorSpace.names()` the spaces.

# %%
print(lcms2.Profile.names()[:6])
print(lcms2.ColorSpace.names()[:6])

# %% [markdown]
# Next: [1.2 Profiles](../02_profiles/profiles.py).
