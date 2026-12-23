"""
# Colormaps

Build perceptually uniform colormaps, look values up, check them, preview color blindness and save them.
See the [colormaps guide](https://wzjoriv.github.io/python-lcms2/stable/guides/colormaps.html) for more.
"""

import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import Colormap

# %% [markdown]
# `Colormap.from_colors` interpolates in OKLab, so equal steps in data look like equal steps in color.

# %%
cmap = Colormap.from_colors(["#0b1a3a", "#f08a24", "#fff6d5"], name="dusk")
print(cmap, cmap.hex()[:3])

# %% [markdown]
# Built-ins come from `Colormap.get`, and `sequential`, `diverging`, `cyclic` and `qualitative` generate new
# ones. Each checks its own lightness and step uniformity; `cyclic` keeps lightness constant, so it counts as
# monotonic.

# %%
names = lcms2.Colormap.names()
for m in (Colormap.get("glacier"), Colormap.diverging("#2b5fb4", "#b4352b"), Colormap.cyclic()):
    print(f"{m.name:15s} monotonic L: {m.is_lightness_monotonic()!s:5s} spread: {m.uniformity():.3f}")
fig, axes = plt.subplots(len(names), 1, figsize=(6, 0.35 * len(names)), constrained_layout=True)
for ax, name in zip(axes, names, strict=True):
    ax.imshow(Colormap.get(name)(np.linspace(0, 1, 256))[None], aspect="auto")
    ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
plt.show()

# %% [markdown]
# Calling a map looks values up in an array of any shape, scaled by `vmin` and `vmax`. `bytes=True` gives
# uint8 and `nan_color` replaces NaN.

# %%
values = np.array([0.0, 0.5, 1.0, np.nan])
print(cmap(values, nan_color="#ff00ff").round(3))
print(cmap(np.array([[0, 5], [10, 20]]), vmin=0, vmax=10, bytes=True).shape)

# %% [markdown]
# `simulate` previews the map with a color vision deficiency.

# %%
print(cmap.simulate("deuteranopia")(0.5).round(3))

y, x = np.mgrid[-3:3:200j, -3:3:200j]
field = np.sin(x) * np.cos(y) + 0.5 * np.exp(-(x**2 + y**2))
fig, axes = plt.subplots(1, 3, figsize=(8, 2.8), constrained_layout=True)
for ax, kind in zip(axes, [None, "deuteranopia", "protanopia"], strict=True):
    ax.imshow(field, cmap=(cmap.simulate(kind) if kind else cmap).to_matplotlib())
    ax.set_title(kind or "dusk")
    ax.set_axis_off()
plt.show()

# %% [markdown]
# Save to PNG, CSV or JSON, load it back, or hand it to matplotlib with `to_matplotlib`.

# %%
cmap.save("dusk.json")
print(Colormap.load("dusk.json"), type(cmap.to_matplotlib()).__name__)

# %% [markdown]
# `reversed` and `resampled` return new maps, `perceptual_deltas` gives the OKLab step between neighbouring
# entries, `to_image` renders a strip, and `Colormap.qualitative(k)` makes `k` distinct colors for categories.

# %%
print(cmap.reversed().name, cmap.resampled(8).hex()[:2], cmap.perceptual_deltas().std().round(4))
print(cmap.to_image(width=64, height=8).shape, Colormap.qualitative(4).hex())

# %% [markdown]
# That's the tutorial. The [guides in the docs](https://wzjoriv.github.io/python-lcms2/stable/index.html) go deeper on each topic.
