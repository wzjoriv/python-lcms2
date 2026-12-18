"""
# Profiles

Open, inspect, edit, create and save ICC profiles.

Run it with `python profiles.py`, or open `profiles.ipynb`.
"""

import os
import tempfile
from pathlib import Path

import numpy as np

import lcms2

out = Path(os.environ.get("LCMS2_EXAMPLES_OUT") or tempfile.mkdtemp())

# %% [markdown]
# `Profile(name)` opens a built-in profile. The header, tags, colorants and tone curves are properties.

# %%
srgb = lcms2.Profile("sRGB")
print(srgb)
print(srgb.color_space, srgb.pcs, srgb.device_class, srgb.version)
print(srgb.tags)
print(srgb.colorants.round(4))
print(srgb.trc["rTRC"]([0.0, 0.5, 1.0]).round(4))

# %% [markdown]
# Text fields are settable. `save` writes a file and `Profile.open` reads it back; `to_bytes` and
# `from_bytes` do the same in memory.

# %%
custom = lcms2.Profile("Display P3")
custom.description = "My display"
path = out / "my_display.icc"
custom.save(path)
print(lcms2.Profile.open(path).description, path.stat().st_size, "bytes")
print(lcms2.Profile.from_bytes(custom.to_bytes()).description)

# %% [markdown]
# Create profiles from numbers: primaries and a gamma for RGB, a white point and a gamma for gray.

# %%
wide = lcms2.Profile.rgb("D65", ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)), 2.2, description="Wide RGB")
gray = lcms2.Profile.gray("D65", 2.2)
print(wide, gray)

# %% [markdown]
# `Profile.transform` converts pixels to another profile or color space name.

# %%
rgb = np.array([[255, 128, 0], [10, 200, 30]], np.uint8)
print(wide.transform(rgb, "sRGB"))
print(srgb.transform(rgb, "Lab").round(2))
