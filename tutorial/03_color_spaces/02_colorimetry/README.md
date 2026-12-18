# Colorimetry

Color differences, Lab and LCh, white points, chromatic adaptation, and CIECAM02. Measurement files are covered in the
[CGATS guide](https://wzjoriv.github.io/python-lcms2/stable/guides/cgats.html).

```python
import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import colorimetry as cm
```

`delta_e` measures color differences on `(..., 3)` Lab arrays. The default is CIEDE2000; `76`, `94`,
`cmc` and `bfd` are also there.

```python
pair = ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485])
for method in ("2000", "76", "94", "bfd"):
    print(method.ljust(4), lcms2.delta_e(*pair, method=method).round(4))
```

```text
2000 2.0425
76   4.0011
94   1.4083
bfd  1.2195
```

XYZ, xyY, Lab and LCh convert both ways. White points come by name or from a color temperature, and
`adapt` moves XYZ between them.

```python
xyz = np.array([0.2, 0.3, 0.4])
lab = cm.xyz_to_lab(xyz)
print(lab.round(3), cm.lab_to_lch(lab).round(3), cm.xyz_to_xyy(xyz).round(4))
print(lcms2.WHITE_POINTS[2]["D65"], cm.white_point_from_temperature(5000).round(4))
print(cm.adapt(np.array([0.4, 0.3, 0.2]), cm.D65, cm.D50).round(4))
```

```text
[ 61.654 -38.74  -23.24 ] [ 61.654  45.176 210.96 ] [0.2222 0.3333 0.3   ]
{'xyY': (0.31272, 0.32903, 1.0), 'CCT': 6504.0, 'description': 'noon daylight: television, sRGB color space'} [0.3457 0.3587 1.    ]
[0.416  0.3056 0.1512]
```

CIECAM02 maps XYZ (white Y = 1) to lightness J, chroma C and hue h for a viewing condition, and back.

```python
model = lcms2.CIECAM02(cm.D65, adapting_luminance=64, background=20)
jch = model.forward(np.array([0.1901, 0.2, 0.2178]))
print(jch.round(3), model.reverse(jch).round(3))
```

```text
[ 41.527   1.139 211.367] [0.19  0.2   0.218]
```

The same pixel values read as sRGB and as Display P3 are different colors; the map shows how far apart.

```python
ramp = np.linspace(0, 255, 64)
image = np.stack(np.broadcast_arrays(ramp[None, :], ramp[:, None], 128.0), axis=-1).astype(np.uint8)
diff = lcms2.delta_e(lcms2.convert(image, "sRGB", "Lab"), lcms2.convert(image, "Display P3", "Lab"))
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), constrained_layout=True)
axes[0].imshow(image)
axes[0].axis("off")
heat = axes[1].imshow(diff, cmap="magma")
axes[1].axis("off")
fig.colorbar(heat, ax=axes[1], label="CIEDE2000")
plt.show()
```

<p align="center"><img src="outputs/09-1.png" alt="Figure 1 of Colorimetry" width="480"></p>

Next: [4.1 Custom spaces as ICC profiles](../../04_icc_authoring/01_custom_spaces/).
