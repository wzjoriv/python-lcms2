# Soft proofing and gamut checks

Preview colors as a printer would show them with `proof=`, and mark what it cannot show with `gamut_check`.

```python
import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import spaces
```

Soft proofing sends sRGB colors through a CMYK profile and back, so the result is sRGB that looks like print.

```python
press = lcms2.Profile("Coated CMYK")
colors = np.array([[0, 255, 0], [255, 0, 0], [128, 128, 128]], np.uint8)
print(lcms2.Transform("sRGB", "sRGB", proof=press, proof_intent="relative")(colors))
print(lcms2.Transform("sRGB", press, intent="relative", bpc=True)(colors))
```

```text
[[106 174  60]
 [228  41  37]
 [128 128 128]]
[[176   0 255   0]
 [  0 252 255   0]
 [ 99  65  69  81]]
```

`Profile.cmyk` builds a press with your own total ink limit (`tac`) and black generation (`gcr`).
`preserve_black=True` prints RGB black as pure K.

```python
own = lcms2.Profile.cmyk(tac=280, gcr=1.0, black_start=0)
ink = lcms2.Transform("sRGB", own)(np.array([[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]]))
print(ink.round(1), ink.sum(axis=-1).round(1))
print(lcms2.Transform("sRGB", press, preserve_black=True)(np.array([[0, 0, 0]], np.uint8)))
```

```text
[[ 0.   0.   0.  65.1]
 [68.6 68.7 47.7 95. ]] [ 65.1 280. ]
[[  0   0   0 255]]
```

`gamut_check=True` replaces out-of-gamut pixels with the alarm color (`alarm=`, magenta by default). Read as
Display P3, a saturated hue sweep leaves the sRGB gamut; the proof clips it and red marks the pixels outside.

```python
hue, sat = np.meshgrid(np.linspace(0, 360, 96), np.linspace(0, 1, 48))
rgb = spaces.hsv.transform(np.stack([hue, sat, np.ones_like(hue)], axis=-1), spaces.srgb)
photo = (rgb * 255).round().astype(np.uint8)
preview = lcms2.Transform("Display P3", "Display P3", proof="sRGB")(photo)
checked = lcms2.Transform("Display P3", "Display P3", proof="sRGB", gamut_check=True, alarm=(1, 0, 0))(photo)
print("out of gamut:", (checked == (255, 0, 0)).all(axis=-1).mean().round(3))
fig, axes = plt.subplots(1, 3, figsize=(9, 2.2))
for ax, image, title in zip(
    axes, (photo, preview, checked), ("Original", "Soft proof", "Out of gamut"), strict=True
):
    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")
plt.show()
```

```text
out of gamut: 0.738
```

<p align="center"><img src="outputs/07-1.png" alt="Figure 1 of Soft proofing and gamut checks" width="480"></p>

Next: [3.1 Spaces](../../03_color_spaces/01_spaces/).
