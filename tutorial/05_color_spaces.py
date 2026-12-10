"""
# Color spaces

Convert between OKLab, OKLCh, HSV, Display P3, Rec.2100 and more with lcms2.spaces, mixed with ICC profiles.
"""

import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import spaces

# %% [markdown]
# `lcms2.spaces` has color spaces defined as NumPy functions. `ColorSpace.list()` shows the registered
# names; `spaces.get(name)` returns one, and the ready-made instances are module attributes.

# %%
print(spaces.ColorSpace.list())
print(spaces.get("oklab"), spaces.oklab.n_channels, spaces.oklab.device_domain)

# %% [markdown]
# `space.transform(values, target)` converts, with the target a space, a name or a profile (built-in profile
# names such as `"display-p3"` win over space names, so pass the space to stay analytic). Values are shaped
# `(..., n_channels)` and in the space's own range. Hue channels (HSV, HWB, LCh, OKLCh) are in degrees, 0..360, as in CSS.

# %%
orange = np.array([1.0, 0.5, 0.0])
for name in ("hsv", "hwb", "oklab", "oklch", "display-p3", "rec2100-pq", "xyz-d65"):
    print(f"{name:11s}", spaces.srgb.transform(orange, spaces.get(name)).round(4))

# %% [markdown]
# Spaces round-trip, and every conversion goes through XYZ D50, available as `to_xyz` and `from_xyz`.

# %%
hsv = spaces.srgb.transform(orange, "hsv")
print(spaces.hsv.transform(hsv, spaces.srgb).round(6))
xyz = spaces.srgb.to_xyz(orange)
print(xyz.round(4), spaces.srgb.from_xyz(xyz).round(6))

# %% [markdown]
# Spaces and ICC profiles mix freely in `lcms2.convert` and in `ColorSpace.transform`. When a space is
# involved the conversion runs through XYZ in float64; only the profile side follows `intent`, and between
# two spaces a profile option such as `intent="perceptual"` raises `ValueError`.

# %%
print(lcms2.convert([0.7, 0.1, 0.05], "oklab", "Display P3").round(4))
print(spaces.oklch.transform([0.7, 0.15, 0.3], "Adobe RGB (1998)").round(4))
print(lcms2.convert(np.array([200, 100, 50], np.uint8), "sRGB", "oklch").round(4))

# %% [markdown]
# Space and profile link up: `space.profile` is a cached ICC profile of the space, and `profile.space`
# is a space that evaluates a profile.

# %%
print(spaces.oklab.profile)
print(lcms2.Profile("Display P3").space)

# %% [markdown]
# `RGBSpace` is the shortcut for RGB spaces: set a `matrix` (linear RGB to XYZ D50) and optional
# `decode`/`encode` curves. Subclasses register themselves under their name.


# %%
class Linear709(spaces.RGBSpace):
    matrix = spaces.srgb.matrix


print(Linear709().transform([0.5, 0.5, 0.5], spaces.srgb).round(4))
print("linear709" in spaces.ColorSpace.list(), [n for n in spaces.ColorSpace.list() if "709" in n])

# %% [markdown]
# The space you mix in changes the result. The same blue-to-yellow gradient is blended in sRGB, in linear
# light and in OKLab, then shown as sRGB. Each passes through a different middle color.

# %%
ends = np.array([[0.1, 0.2, 0.9], [0.95, 0.85, 0.1]])
t = np.linspace(0, 1, 256)[:, None]
fig, axes = plt.subplots(3, 1, figsize=(9, 3.2), constrained_layout=True)
for ax, name in zip(axes, ("srgb", "srgb-linear", "oklab"), strict=True):
    a, b = spaces.srgb.transform(ends, spaces.get(name))
    strip = spaces.get(name).transform(a + (b - a) * t, spaces.srgb)
    ax.imshow(strip.clip(0, 1)[None], aspect="auto")
    ax.set_title(f"Mixed in {name}", fontsize=9, loc="left")
    ax.axis("off")
plt.show()
