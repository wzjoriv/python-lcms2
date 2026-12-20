# Print CMYK

Build a CMYK press profile from an ink model: paper, total ink limit and black generation. Save it and
soft-proof colors on it. The [ICC authoring guide](https://wzjoriv.github.io/python-lcms2/stable/guides/icc-authoring.html)
covers how profiles are written.

```python
import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import spaces
```

`spaces.PrintCMYKSpace` models a press: the paper, four solid inks and their overprints, and how much each
ink spreads (dot gain). Its defaults come from a print condition, `"Coated CMYK"` or `"Uncoated CMYK"`. Ink is
in percent.

```python
press = spaces.PrintCMYKSpace()
print(
    press.condition,
    "| tac",
    press.tac,
    "| gcr",
    press.gcr,
    "| black",
    press.black_start,
    "-",
    press.black_max,
)
print("dot gain at 50%:", press.tvi, "| paper XYZ", press.media_white.round(3))
```

```text
Coated CMYK | tac 330.0 | gcr 0.5 | black 10.0 - 95.0
dot gain at 50%: (14.0, 14.0, 14.0, 17.0) | paper XYZ [0.845 0.876 0.746]
```

A space converts like any other. Going from sRGB to ink picks a black (grey component replacement, `gcr`)
and then cyan, magenta and yellow. With more `gcr`, black ink replaces the common part of the three colors.

```python
brown = np.array([0.45, 0.25, 0.15])
for gcr in (0.0, 0.5, 1.0):
    ink = spaces.srgb.transform(brown, spaces.PrintCMYKSpace(gcr=gcr))
    print(f"gcr {gcr}:", ink.round(1), "total", ink.sum().round(1))
```

```text
gcr 0.0: [ 48.6  78.3 100.   31.7] total 258.5
gcr 0.5: [ 44.9  77.  100.   37.1] total 259.1
gcr 1.0: [ 0.  62.9 90.5 74.2] total 227.6
```

`tac` is the total ink limit: the four inks never add up to more than it. A dark, saturated color shows it.

```python
dark = np.array([0.05, 0.05, 0.1])
for tac in (200, 330):
    ink = spaces.srgb.transform(dark, spaces.PrintCMYKSpace(tac=tac))
    print(f"tac {tac}:", ink.round(1), "total", ink.sum().round(1))
```

```text
tac 200: [57.2 47.8  0.  95. ] total 200.0
tac 330: [100. 100.   0.  95.] total 295.0
```

`Profile.cmyk` writes the same model as an ICC output profile. Besides `tac`, `gcr`, `black_start` and
`black_max`, `primaries` overrides measured Lab values (`"paper"`, the solids `"c"`, `"m"`, `"y"`, `"k"` and
overprints such as `"cm"`), and `tvi` sets the dot gain. This press prints on a yellowish paper.

```python
rough = lcms2.Profile.cmyk("Uncoated CMYK", tac=240, gcr=0.8, primaries={"paper": (90, 0, 6)})
rough.description = "Rough press"
rough.save("rough_press.icc")
reloaded = lcms2.Profile.load("rough_press.icc")
print(reloaded.description, reloaded.device_class.name, reloaded.channel_names, round(reloaded.tac))
print(reloaded.media_white_point.round(3), lcms2.Profile("Uncoated CMYK").media_white_point.round(3))
```

```text
Rough press OUTPUT ('c', 'm', 'y', 'k') 240
```

```text
[0.736 0.763 0.569] [0.8   0.83  0.718]
```

Soft-proof a row of sRGB swatches on the built-in coated press and on this one: the colors come back as sRGB,
as they would look in print. `proof_intent="absolute"` also simulates the paper, so white shows each paper.
The rougher press loses saturation and prints on a yellower, darker paper.

```python
swatches = np.array(
    [
        [230, 40, 40],
        [240, 150, 30],
        [240, 220, 40],
        [40, 170, 70],
        [40, 170, 220],
        [60, 60, 200],
        [200, 60, 170],
        [150, 100, 70],
        [128, 128, 128],
        [20, 20, 20],
        [255, 255, 255],
    ],
    np.uint8,
)[None]
coated = lcms2.Profile("Coated CMYK")
rows = {"sRGB": swatches}
for name, profile in (("Coated CMYK", coated), ("Rough press", reloaded)):
    rows[name] = lcms2.Transform("sRGB", "sRGB", proof=profile, proof_intent="absolute")(swatches)
fig, axes = plt.subplots(3, 1, figsize=(8, 2.4), constrained_layout=True)
for ax, (name, row) in zip(axes, rows.items(), strict=True):
    ax.imshow(row, aspect="auto")
    ax.set_title(name, fontsize=9, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
plt.show()
```

<p align="center"><img src="outputs/11-1.png" alt="Figure 1 of Print CMYK" width="480"></p>

How far each press is from the screen, as CIEDE2000 on the swatches:

```python
screen = lcms2.convert(swatches, "sRGB", "Lab")
for name in ("Coated CMYK", "Rough press"):
    print(name.ljust(12), lcms2.delta_e(screen, lcms2.convert(rows[name], "sRGB", "Lab")).round(1)[0])
```

```text
Coated CMYK  [ 3.6  3.5  3.2  5.4  3.4 10.8 10.9  2.8  3.3  2.2  3.3]
Rough press  [ 7.4  4.7  2.9  8.4  6.8 13.8  7.9  5.1  6.5  7.5  7.9]
```

Next: [5.1 Colormaps](../../05_colormaps/01_colormaps/).
