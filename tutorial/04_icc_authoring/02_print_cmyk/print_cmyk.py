"""
# Print CMYK

Build a CMYK press profile from an ink model: paper, total ink limit and black generation. Save it and
soft-proof colors on it. See [Printing in CMYK](https://wzjoriv.github.io/python-lcms2/stable/guides/profiles.html#printing-in-cmyk) in the
profiles guide for more.
"""

import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import spaces

# %% [markdown]
# `spaces.PrintCMYKSpace` models a press: the paper, four solid inks and their overprints, and how much each
# ink spreads (dot gain). Its defaults come from a print condition, `"Coated CMYK"` or `"Uncoated CMYK"`. Ink is
# in percent.

# %%
press = spaces.PrintCMYKSpace()
print(
    press.condition,
    "| tac",
    press.tac,
    "| gcr",
    press.gcr,
    "| black",
    press.black_start,
    "-",
    press.black_max,
)
print("dot gain at 50%:", press.tvi, "| paper XYZ", press.media_white.round(3))

# %% [markdown]
# A space converts like any other. Going from sRGB to ink picks a black (grey component replacement, `gcr`)
# and then cyan, magenta and yellow. With more `gcr`, black ink replaces the common part of the three colors.

# %%
brown = np.array([0.45, 0.25, 0.15])
for gcr in (0.0, 0.5, 1.0):
    ink = spaces.srgb.transform(brown, spaces.PrintCMYKSpace(gcr=gcr))
    print(f"gcr {gcr}:", ink.round(1), "total", ink.sum().round(1))

# %% [markdown]
# `tac` is the total ink limit: the four inks never add up to more than it. A dark, saturated color shows it.

# %%
dark = np.array([0.05, 0.05, 0.1])
for tac in (200, 330):
    ink = spaces.srgb.transform(dark, spaces.PrintCMYKSpace(tac=tac))
    print(f"tac {tac}:", ink.round(1), "total", ink.sum().round(1))

# %% [markdown]
# `Profile.cmyk` writes the same model as an ICC output profile. Besides `tac`, `gcr`, `black_start` and
# `black_max`, `primaries` overrides measured Lab values (`"paper"`, the solids `"c"`, `"m"`, `"y"`, `"k"` and
# overprints such as `"cm"`), and `tvi` sets the dot gain. This press prints on a yellowish paper.

# %%
rough = lcms2.Profile.cmyk("Uncoated CMYK", tac=240, gcr=0.8, primaries={"paper": (90, 0, 6)})
rough.description = "Rough press"
rough.save("rough_press.icc")
reloaded = lcms2.Profile.load("rough_press.icc")
print(reloaded.description, reloaded.device_class.name, reloaded.channel_names, round(reloaded.tac))
print(reloaded.media_white_point.round(3), lcms2.Profile("Uncoated CMYK").media_white_point.round(3))

# %% [markdown]
# Soft-proof a row of sRGB swatches on the built-in coated press and on this one: the colors come back as sRGB,
# as they would look in print. `proof_intent="absolute"` also simulates the paper, so white shows each paper.
# The rougher press loses saturation and prints on a yellower, darker paper.

# %%
swatches = np.array(
    [
        [230, 40, 40],
        [240, 150, 30],
        [240, 220, 40],
        [40, 170, 70],
        [40, 170, 220],
        [60, 60, 200],
        [200, 60, 170],
        [150, 100, 70],
        [128, 128, 128],
        [20, 20, 20],
        [255, 255, 255],
    ],
    np.uint8,
)[None]
coated = lcms2.Profile("Coated CMYK")
rows = {"sRGB": swatches}
for name, profile in (("Coated CMYK", coated), ("Rough press", reloaded)):
    rows[name] = lcms2.Transform("sRGB", "sRGB", proof=profile, proof_intent="absolute")(swatches)
fig, axes = plt.subplots(3, 1, figsize=(8, 2.4), constrained_layout=True)
for ax, (name, row) in zip(axes, rows.items(), strict=True):
    ax.imshow(row, aspect="auto")
    ax.set_title(name, fontsize=9, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
plt.show()

# %% [markdown]
# How far each press is from the screen, as CIEDE2000 on the swatches:

# %%
screen = lcms2.convert(swatches, "sRGB", "Lab")
for name in ("Coated CMYK", "Rough press"):
    print(name.ljust(12), lcms2.delta_e(screen, lcms2.convert(rows[name], "sRGB", "Lab")).round(1)[0])

# %% [markdown]
# Next: [5.1 Colormaps](../../05_colormaps/01_colormaps/colormaps.py).
