# Soft proofing and gamut checks

Preview colors as a printer would show them with `proof=`, and mark what it cannot show with `gamut_check`.
See the [transforms guide](https://wzjoriv.github.io/python-lcms2/stable/guides/transforms.html) for more.
The photo is by Josue N Rivera, CC BY 4.0; see `assets/CREDITS.md`.

```python
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import lcms2
```

Soft proofing sends sRGB colors through a CMYK profile and back, so the result is sRGB that looks like print.

```python
press = lcms2.Profile("Coated CMYK")
colors = np.array([[0, 255, 0], [255, 0, 0], [128, 128, 128]], np.uint8)
print(lcms2.Transform("sRGB", "sRGB", proof=press, proof_intent="relative")(colors))
print(lcms2.Transform("sRGB", press, intent="relative", bpc=True)(colors))
```

```text
[[112 181  57]
 [230  48  37]
 [128 128 128]]
[[167   0 255   0]
 [  0 248 254   0]
 [103  72  74  81]]
```

`Profile.cmyk` builds a press with your own total ink limit (`tac`) and black generation (`gcr`).
`preserve_black=True` prints RGB black as pure K (see
[4.2 Print CMYK](../../04_icc_authoring/02_print_cmyk/)).

```python
own = lcms2.Profile.cmyk(tac=280, gcr=1.0, black_start=0)
ink = lcms2.Transform("sRGB", own)(np.array([[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]]))
print(ink.round(1), ink.sum(axis=-1).round(1))
print(lcms2.Transform("sRGB", press, preserve_black=True)(np.array([[0, 0, 0]], np.uint8)))
```

```text
[[ 0.   0.   0.  65.3]
 [69.4 70.7 44.9 95. ]] [ 65.3 280. ]
[[  0   0   0 255]]
```

`gamut_check=True` replaces out-of-gamut pixels with the alarm color (`alarm=`, magenta by default). The
photo is sRGB; the proof shows it printed on Coated CMYK, and magenta marks what the press cannot reach.

```python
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
```

```text
(533, 800, 3) out of gamut: 0.207
```

<p align="center"><img src="outputs/07-1.png" alt="Figure 1 of Soft proofing and gamut checks" width="480"></p>

`Profile.gamut()` returns a fast, approximate boundary of what a profile can reproduce. `contains` tests Lab
colors in bulk, here the photo's. `gamut_check` above is the exact test; use this one to screen many colors.

```python
boundary = press.gamut()
photo_lab = lcms2.Profile("sRGB").transform(photo, "Lab")
print(boundary.contains(photo_lab[:1, :1]), "inside:", boundary.contains(photo_lab).mean().round(3))
```

```text
[[ True]] inside: 0.721
```

Next: [2.3 Device links and options](../03_device_links/).
