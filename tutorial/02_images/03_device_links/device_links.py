"""
# Device links and options

Bake a transform into a device link, exchange looks as `.cube` LUTs, limit ink and adjust colors with abstract
profiles. See the [transforms guide](https://wzjoriv.github.io/python-lcms2/stable/guides/transforms.html) for more.
"""

import numpy as np

import lcms2

img = np.array([[10, 100, 200], [250, 30, 90]], np.uint8)

# %% [markdown]
# `Transform.to_device_link()` bakes a chain into one profile. Run a link as a one-element chain.

# %%
chain = lcms2.Transform(["sRGB", lcms2.Profile.abstract(saturation=20), "Display P3"], intent="relative")
link = chain.to_device_link()
link.save("vivid_p3.icc")
print(link.device_class.name)
print(lcms2.Transform([lcms2.Profile.load("vivid_p3.icc")])(img), chain(img), sep="\n")

# %% [markdown]
# Grading tools exchange looks as `.cube` 3D LUTs. `Transform.to_cube` samples an RGB to RGB transform
# into one; `Profile("look.cube")` reads a `.cube` back as an RGB device link, so applying a look is one call.

# %%
look = lcms2.Transform(["sRGB", lcms2.Profile.abstract(contrast=1.3), "sRGB"])
look.to_cube("contrast.cube", size=33, title="More contrast")
lut = lcms2.Profile("contrast.cube")
print(lut.description, lut.device_class.name)
print(lcms2.Transform(lut)(img), look(img), sep="\n")

# %% [markdown]
# `Profile.ink_limiting` caps total CMYK ink in percent. Float CMYK is 0..100 per channel.

# %%
limited = lcms2.Transform([lcms2.Profile.ink_limiting(200)])(
    np.array([[100.0, 100, 100, 100], [10, 20, 30, 0]])
)
print(limited.round(1), limited.sum(axis=-1).round(1))

# %% [markdown]
# Next: [3.1 Spaces](../../03_color_science/01_spaces/spaces.py).
