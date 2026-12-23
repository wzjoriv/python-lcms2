# Spaces

Convert between OKLab, OKLCh, HSV, Display P3, Rec.2100 and more with `lcms2.spaces`, mixed with ICC profiles.
See the [color spaces guide](https://wzjoriv.github.io/python-lcms2/stable/guides/spaces.html) for more.

```python
import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import spaces
```

`lcms2.spaces` holds color spaces written as NumPy functions. `spaces.get(name)` returns one and
`space.transform(values, target)` converts. Hue channels are in degrees, as in CSS.

```python
print(lcms2.ColorSpace.names())
orange = np.array([1.0, 0.5, 0.0])
for name in ("hsv", "oklab", "oklch", "display-p3", "rec2100-pq"):
    print(f"{name:11s}", spaces.srgb.transform(orange, spaces.get(name)).round(4))
```

```text
['a98-rgb', 'cmyk', 'display-p3', 'display-p3-linear', 'gray', 'hsv', 'hwb', 'lch', 'loggray', 'oklab', 'oklch', 'print-cmyk', 'prophoto-rgb', 'rec2020', 'rec2100-hlg', 'rec2100-linear', 'rec2100-pq', 'srgb', 'srgb-linear', 'xyz-d50', 'xyz-d65']
hsv         [30.  1.  1.]
oklab       [0.7311 0.1126 0.1482]
oklch       [ 0.7311  0.1861 52.7757]
display-p3  [0.936  0.5273 0.1983]
rec2100-pq  [0.9621 0.8584 0.639 ]
```

Spaces and ICC profiles mix freely. `space.profile` is an ICC profile of a space and `profile.space` a
space that evaluates a profile.

```python
print(lcms2.convert([0.7, 0.1, 0.05], "oklab", "Display P3").round(4))
print(spaces.oklch.transform([0.7, 0.15, 0.3], "Adobe RGB (1998)").round(4))
print(spaces.oklab.profile, lcms2.Profile("Display P3").space)
```

```text
[0.8119 0.5268 0.4868]
[0.8059 0.4463 0.593 ]
<Profile 'OKLabSpace (python-lcms2)' 3CLR colorspace v4.4> <ICCSpace name='Display P3' n_channels=3>
```

`RGBSpace` is the shortcut for RGB spaces: set a `matrix` and optional `decode`/`encode` curves.
Subclasses register under their name.

```python
class Linear709(spaces.RGBSpace):
    matrix = spaces.srgb.matrix


print(Linear709().transform([0.5, 0.5, 0.5], spaces.srgb).round(4), "linear709" in lcms2.ColorSpace.names())
```

```text
[0.7354 0.7354 0.7354] True
```

The space you mix in changes the result: one blue-to-yellow blend in sRGB, linear light and OKLab.

```python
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
```

<p align="center"><img src="outputs/09-1.png" alt="Figure 1 of Spaces" width="480"></p>

Next: [3.2 Colorimetry](../02_colorimetry/).
