"""
# Profiles

Open, inspect, edit, create and save ICC profiles.
See the [profiles guide](https://wzjoriv.github.io/python-lcms2/stable/guides/profiles.html) for more.
"""

import lcms2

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
# Text fields are settable. `save` writes a file and `Profile.load` reads it back; `to_bytes` and
# `from_bytes` do the same in memory.

# %%
custom = lcms2.Profile("Display P3")
custom.description = "My display"
custom.save("my_display.icc")
print(lcms2.Profile.load("my_display.icc").description)
print(lcms2.Profile.from_bytes(custom.to_bytes()).description)

# %% [markdown]
# Create profiles from numbers: primaries and a gamma for RGB, a white point and a gamma for gray.

# %%
wide = lcms2.Profile.rgb("D65", ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)), 2.2, description="Wide RGB")
gray = lcms2.Profile.gray("D65", 2.2)
print(wide, gray)
print(wide.transform([[255, 128, 0], [10, 200, 30]], "sRGB"))

# %% [markdown]
# Profiles also report what they can do: the black point for an intent, the channel names, the most ink the
# tables of a CMYK press reach (`tac`, 318 here under its 330 limit) and whether an intent is supported.

# %%
press = lcms2.Profile("Coated CMYK")
print(press.channel_names, round(press.tac), press.black_point("relative").round(4))
print(press.is_intent_supported("perceptual"), srgb.is_matrix_shaper)

# %% [markdown]
# `metadata` is a dictionary of text pairs stored in the profile and kept by `save`. `translations` reads a text
# in every language, `set_translations` writes several, and `estimate_gamma` fits a gamma to an RGB profile.

# %%
wide.metadata["Maker"] = "Tutorial"
wide.set_translations("description", {"en-US": "Wide RGB", "fr-FR": "RVB large"})
wide.save("wide.icc")
back = lcms2.Profile.load("wide.icc")
print(dict(back.metadata), back.translations("description"))
print(round(wide.estimate_gamma(), 2), round(srgb.estimate_gamma(), 2))

# %% [markdown]
# Next: [1.3 Tone curves](../03_tone_curves/tone_curves.py).
