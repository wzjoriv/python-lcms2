# Colormaps

Build perceptually uniform colormaps, look values up, check them, preview color blindness and save them.
See the [colormaps guide](https://wzjoriv.github.io/python-lcms2/stable/guides/colormaps.html) for more.

```python
import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import Colormap
```

`Colormap.from_colors` interpolates in OKLab, so equal steps in data look like equal steps in color.

```python
cmap = Colormap.from_colors(["#0b1a3a", "#f08a24", "#fff6d5"], name="dusk")
print(cmap, cmap.hex()[:3])
```

```text
Colormap('dusk', n=256, space='oklab', #0b1a3a -> #fff6d5) ['#0b1a3a', '#0d1b3a', '#0e1c3b']
```

Built-ins come from `Colormap.get`, and `sequential`, `diverging`, `cyclic` and `qualitative` generate new
ones. Each checks its own lightness and step uniformity; `cyclic` keeps lightness constant, so it counts as
monotonic.

```python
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
```

```text
glacier         monotonic L: True  spread: 0.034
diverging       monotonic L: False spread: 0.045
cyclic          monotonic L: True  spread: 0.000
```

<p align="center"><img src="outputs/05-1.png" alt="Figure 1 of Colormaps" width="480"></p>

Calling a map looks values up in an array of any shape, scaled by `vmin` and `vmax`. `bytes=True` gives
uint8 and `nan_color` replaces NaN.

```python
values = np.array([0.0, 0.5, 1.0, np.nan])
print(cmap(values, nan_color="#ff00ff").round(3))
print(cmap(np.array([[0, 5], [10, 20]]), vmin=0, vmax=10, bytes=True).shape)
```

```text
[[0.043 0.102 0.227]
 [0.939 0.541 0.145]
 [1.    0.965 0.835]
 [1.    0.    1.   ]]
(2, 2, 3)
```

`simulate` previews the map with a color vision deficiency.

```python
print(cmap.simulate("deuteranopia")(0.5).round(3))

y, x = np.mgrid[-3:3:200j, -3:3:200j]
field = np.sin(x) * np.cos(y) + 0.5 * np.exp(-(x**2 + y**2))
fig, axes = plt.subplots(1, 3, figsize=(8, 2.8), constrained_layout=True)
for ax, kind in zip(axes, [None, "deuteranopia", "protanopia"], strict=True):
    ax.imshow(field, cmap=(cmap.simulate(kind) if kind else cmap).to_matplotlib())
    ax.set_title(kind or "dusk")
    ax.set_axis_off()
plt.show()
```

```text
[0.757 0.676 0.146]
```

<p align="center"><img src="outputs/09-1.png" alt="Figure 2 of Colormaps" width="480"></p>

Save to PNG, CSV or JSON, load it back, or hand it to matplotlib with `to_matplotlib`.

```python
cmap.save("dusk.json")
print(Colormap.load("dusk.json"), type(cmap.to_matplotlib()).__name__)
```

```text
Colormap('dusk', n=256, space='oklab', #0b1a3a -> #fff6d5) ListedColormap
```

`reversed` and `resampled` return new maps, `perceptual_deltas` gives the OKLab step between neighbouring
entries, `to_image` renders a strip, and `Colormap.qualitative(k)` makes `k` distinct colors for categories.

```python
print(cmap.reversed().name, cmap.resampled(8).hex()[:2], cmap.perceptual_deltas().std().round(4))
print(cmap.to_image(width=64, height=8).shape, Colormap.qualitative(4).hex())
```

```text
dusk_r ['#0b1a3a', '#473c43'] 0.0011
(8, 64, 3) ['#df7f78', '#9ca748', '#00b3c2', '#a48fe1']
```

That's the tutorial. The [guides in the docs](https://wzjoriv.github.io/python-lcms2/stable/index.html) go deeper on each topic.
