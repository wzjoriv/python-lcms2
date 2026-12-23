# Transforms

Reuse a `Transform` on images of any dtype, carry alpha, pick intents and chain profiles.
See the [transforms guide](https://wzjoriv.github.io/python-lcms2/stable/guides/transforms.html) for more.

```python
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import lcms2
```

A gradient stands in for a photo: an (H, W, 3) uint8 sRGB array.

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
Here a profile with black lifted to 5% shows the difference; its curve is a table, as in
[tone curves](../../01_basics/03_tone_curves/).

```python
lifted = lcms2.Profile.rgb("D50", gamma=lcms2.ToneCurve.tabulated(np.linspace(0.05, 1.0, 32)))
black = np.array([0, 0, 0], np.uint8)
for bpc in (False, True):
    print("bpc", bpc, lcms2.convert(black, lifted, "sRGB", intent="relative", bpc=bpc))
```

```text
bpc False [63 63 63]
bpc True [0 0 0]
```

A list of profiles is one transform. `Profile.abstract` makes a profile that only adjusts colors
(`brightness`, `contrast`, `hue`, `saturation`); here it adds contrast between sRGB and Display P3.
[Device links](../03_device_links/) bake such a chain into one profile.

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

<p align="center"><img src="outputs/11-1.png" alt="Figure 1 of Transforms" width="480"></p>

Real images carry their profile. Pillow keeps it in `info["icc_profile"]`, and `Profile.from_bytes` reads it.

```python
Image.fromarray(img).save("photo.png", icc_profile=lcms2.Profile("Display P3").to_bytes())
with Image.open("photo.png") as photo:
    embedded = lcms2.Profile.from_bytes(photo.info["icc_profile"])
    print(embedded.description, lcms2.convert(np.asarray(photo), embedded, "sRGB")[0, -1])
```

```text
Display P3 [255   0 128]
```

Large arrays are split across threads. `set_threads(1)` keeps the work on the calling thread and
`set_threads(None)` restores the default.

```python
lcms2.set_threads(1)
print(lcms2.get_threads())
lcms2.set_threads(None)
```

```text
1
```

Next: [2.2 Soft proofing and gamut checks](../02_proofing/).
