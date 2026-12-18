# Colorimetry

Color differences, Lab and LCh, white points, chromatic adaptation, CIECAM02 and CGATS measurement files.

Run it with `python colorimetry.py`, or open `colorimetry.ipynb`.

```python
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import colorimetry as cm

out = Path(os.environ.get("LCMS2_EXAMPLES_OUT") or tempfile.mkdtemp())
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

CIECAM02 maps XYZ to lightness, chroma and hue for a viewing condition, and back.

```python
model = lcms2.CIECAM02(white_point=[95.047, 100.0, 108.883], adapting_luminance=64, background=20)
jch = model.forward(np.array([19.01, 20.0, 21.78]))
print(jch.round(3), model.reverse(jch).round(3))
```

```text
[482.996   3.629 211.358] [19.01 20.   21.78]
```

Measurements travel as CGATS / IT8 text files. `CGATS.from_columns` builds one, `save` and `CGATS.load`
round-trip it and `column` reads a column as an array.

```python
rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
lab = lcms2.convert(rgb, "sRGB", "Lab")
measured = lab + np.random.default_rng(0).normal(0, 0.5, lab.shape)
columns = {"SAMPLE_ID": ["A1", "A2", "A3"]} | {
    f"LAB_{c}": measured[:, i].round(2) for i, c in enumerate("LAB")
}
lcms2.CGATS.from_columns(columns).save(out / "measurements.txt")
loaded = lcms2.CGATS.load(out / "measurements.txt")
print(loaded.patches, loaded.column("LAB_L"))
print(lcms2.delta_e(np.stack([loaded.column(f"LAB_{c}") for c in "LAB"], axis=-1), lab).round(2))
```

```text
['A1', 'A2', 'A3'] [54.35 87.87 30.22]
[0.15 0.06 0.52]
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

<p align="center"><img src="outputs/11-1.png" alt="Output of cell 11" width="480"></p>
