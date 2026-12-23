"""
# Soft proofing and gamut checks

Preview colors as a printer would show them with `proof=`, and mark what it cannot show with `gamut_check`.
See the [transforms guide](https://wzjoriv.github.io/python-lcms2/stable/guides/transforms.html) for more.
The photo is by Josue N Rivera, CC BY 4.0; see `assets/CREDITS.md`.
"""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import lcms2

# %% [markdown]
# Soft proofing sends sRGB colors through a CMYK profile and back, so the result is sRGB that looks like print.

# %%
press = lcms2.Profile("Coated CMYK")
colors = np.array([[0, 255, 0], [255, 0, 0], [128, 128, 128]], np.uint8)
print(lcms2.Transform("sRGB", "sRGB", proof=press, proof_intent="relative")(colors))
print(lcms2.Transform("sRGB", press, intent="relative", bpc=True)(colors))

# %% [markdown]
# `Profile.cmyk` builds a press with your own total ink limit (`tac`) and black generation (`gcr`).
# `preserve_black=True` prints RGB black as pure K (see
# [4.2 Print CMYK](../../04_icc_authoring/02_print_cmyk/print_cmyk.py)).

# %%
own = lcms2.Profile.cmyk(tac=280, gcr=1.0, black_start=0)
ink = lcms2.Transform("sRGB", own)(np.array([[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]]))
print(ink.round(1), ink.sum(axis=-1).round(1))
print(lcms2.Transform("sRGB", press, preserve_black=True)(np.array([[0, 0, 0]], np.uint8)))

# %% [markdown]
# `gamut_check=True` replaces out-of-gamut pixels with the alarm color (`alarm=`, magenta by default). The
# photo is sRGB; the proof shows it printed on Coated CMYK, and magenta marks what the press cannot reach.

# %%
photo = np.asarray(Image.open("assets/house.jpg"))
preview = lcms2.Transform("sRGB", "sRGB", proof=press)(photo)
checked = lcms2.Transform("sRGB", "sRGB", proof=press, gamut_check=True)(photo)
print(photo.shape, "out of gamut:", (checked != preview).any(axis=-1).mean().round(3))
fig, axes = plt.subplots(1, 3, figsize=(10, 2.5), constrained_layout=True)
for ax, image, title in zip(
    axes, (photo, preview, checked), ("Photo", "Soft proof", "Out of gamut"), strict=True
):
    ax.imshow(image)
    ax.set_title(title)
    ax.set_axis_off()
plt.show()

# %% [markdown]
# `Profile.gamut()` returns a fast, approximate boundary of what a profile can reproduce. `contains` tests Lab
# colors in bulk, here the photo's. `gamut_check` above is the exact test; use this one to screen many colors.

# %%
boundary = press.gamut()
photo_lab = lcms2.Profile("sRGB").transform(photo, "Lab")
print(boundary.contains(photo_lab[:1, :1]), "inside:", boundary.contains(photo_lab).mean().round(3))

# %% [markdown]
# Next: [2.3 Device links and options](../03_device_links/device_links.py).
