# Transforms

Reuse a `Transform` on images of any dtype, carry alpha, pick intents and chain profiles.

Run it with `python transforms.py`, or open `transforms.ipynb`.

```python
import matplotlib.pyplot as plt
import numpy as np

import lcms2
```

A seeded gradient stands in for a photo: an (H, W, 3) uint8 sRGB array.

```python
ramp = np.linspace(0, 255, 64)
img = np.stack(np.broadcast_arrays(ramp[None, :], ramp[:, None], 128.0), axis=-1).astype(np.uint8)
print(img.shape, img.dtype)
```

```text
(64, 64, 3) uint8
```

A `Transform` is built once and called many times. It takes uint8, uint16 and float arrays alike.

```python
to_p3 = lcms2.Transform("sRGB", "Display P3")
print(to_p3(img)[0, -1], to_p3(img.astype(np.uint16) * 257)[0, -1])
print(to_p3(img.astype(np.float32) / 255)[0, -1].round(4))
```

```text
[234  51 127] [60127 13126 32739]
[0.9175 0.2003 0.4996]
```

An extra last channel is alpha and is copied through. `out=` writes into an array you own.

```python
rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 200, np.uint8)], axis=-1)
print(to_p3(rgba)[0, 0])
buffer = np.empty_like(img)
to_p3(img, out=buffer)
print(np.array_equal(buffer, to_p3(img)))
```

```text
[  0   0 123 200]
True
```

`intent` takes a name or an `lcms2.Intent`, and `bpc=True` maps the source black point to the target's.
Here a profile with black lifted to 5% shows the difference.

```python
lifted = lcms2.Profile.rgb("D50", gamma=lcms2.ToneCurve.tabulated(np.linspace(0.05, 0.9, 32)))
black = np.array([0, 0, 0], np.uint8)
for bpc in (False, True):
    print("bpc", bpc, lcms2.convert(black, lifted, "sRGB", intent="relative", bpc=bpc))
```

```text
bpc False [63 63 63]
bpc True [0 0 0]
```

A list of profiles is one transform, here through an abstract profile that adds contrast.

```python
chain = lcms2.Transform(["sRGB", lcms2.Profile.abstract(contrast=1.3), "Display P3"])
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, image, title in zip(
    axes, (img, to_p3(img), chain(img)), ("sRGB", "Display P3", "With contrast"), strict=True
):
    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")
plt.show()
```

<p align="center"><img src="outputs/11-1.png" alt="Output of cell 11" width="480"></p>

Large inputs are split over a thread pool; `set_threads(1)` turns it off and the result is the same.

```python
big = np.tile(img, (64, 64, 1))
default = lcms2.get_threads()
many = to_p3(big)
lcms2.set_threads(1)
print(np.array_equal(many, to_p3(big)))
lcms2.set_threads(default)
```

```text
True
```
