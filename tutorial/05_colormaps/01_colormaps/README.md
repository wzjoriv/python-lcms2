# Colormaps

Build perceptually uniform colormaps, look values up, check them, preview color blindness and save them.

Run it with `python colormaps.py`, or open `colormaps.ipynb`.

```python
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import Colormap

out = Path(os.environ.get("LCMS2_EXAMPLES_OUT") or tempfile.mkdtemp())
```

`Colormap.from_colors` interpolates in OKLab, so equal steps in data look like equal steps in color.
`positions` spaces the colors unevenly.

```python
cmap = Colormap.from_colors(["#0b1a3a", "#f08a24", "#fff6d5"], name="dusk")
print(cmap, cmap.hex()[:3])
print(Colormap.from_colors(["#0b1a3a", "#f08a24", "#fff6d5"], positions=[0, 0.25, 1], n=5).hex())
```

```text
Colormap('dusk', n=256, space='oklab', #0b1a3a -> #fff6d5) ['#0b1a3a', '#0d1b3a', '#0e1c3b']
['#0b1a3a', '#f08a24', '#f8af6b', '#fdd3a1', '#fff6d5']
```

Built-ins come from `Colormap.get`, and `sequential`, `diverging`, `cyclic` and `qualitative` generate new
ones. Each can check its own lightness and step uniformity.

```python
names = lcms2.colormap.list()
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

<p align="center"><img src="outputs/05-1.png" alt="Output of cell 5" width="480"></p>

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
views = {"normal": cmap} | {
    kind: cmap.simulate(kind) for kind in ("deuteranopia", "protanopia", "tritanopia")
}
fig, axes = plt.subplots(len(views), 1, figsize=(6, 2), constrained_layout=True)
for ax, (label, view) in zip(axes, views.items(), strict=True):
    ax.imshow(view(np.linspace(0, 1, 256))[None], aspect="auto")
    ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
plt.show()
```

<p align="center"><img src="outputs/09-1.png" alt="Output of cell 9" width="480"></p>

Save to PNG, CSV or JSON, load it back, or hand it to matplotlib.

```python
cmap.save(out / "dusk.json")
print(Colormap.load(out / "dusk.json"))
yy, xx = np.mgrid[-2:2:200j, -2:2:200j]
fig, ax = plt.subplots(figsize=(4, 3.4))
fig.colorbar(ax.imshow(np.exp(-(xx**2 + yy**2)) * np.cos(3 * xx), cmap=cmap.to_matplotlib()))
plt.show()
```

```text
Colormap('dusk', n=256, space='oklab', #0b1a3a -> #fff6d5)
```

<p align="center"><img src="outputs/11-1.png" alt="Output of cell 11" width="377"></p>
