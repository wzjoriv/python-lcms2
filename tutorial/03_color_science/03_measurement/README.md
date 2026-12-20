# Measurement files

Read a CGATS / IT8 file, inspect its columns and rows, compare the measurements with computed colors and write
a file back. See the [CGATS guide](https://wzjoriv.github.io/python-lcms2/stable/guides/cgats.html) for more.

```python
import numpy as np

import lcms2
```

CGATS is the text format of spectrophotometers and profiling tools. Here four sRGB patches come with their
measured Lab values, as a string; `CGATS.load(path)` reads a file the same way.

```python
text = """CGATS.17
ORIGINATOR "python-lcms2 tutorial"
DESCRIPTOR "Four patches"
NUMBER_OF_FIELDS 7
BEGIN_DATA_FORMAT
SAMPLE_ID RGB_R RGB_G RGB_B LAB_L LAB_A LAB_B
END_DATA_FORMAT
NUMBER_OF_SETS 4
BEGIN_DATA
A1 255 0 0 54.3 80.8 69.9
A2 0 255 0 87.7 -86.2 83.2
A3 0 0 255 29.6 68.3 -112.0
A4 128 128 128 53.6 0.0 0.0
END_DATA
"""
it8 = lcms2.CGATS.from_bytes(text.encode())
print(it8.columns)
print(it8.patches, it8.n_rows, dict(it8.properties))
```

```text
['SAMPLE_ID', 'RGB_R', 'RGB_G', 'RGB_B', 'LAB_L', 'LAB_A', 'LAB_B']
['A1', 'A2', 'A3', 'A4'] 4 {'ORIGINATOR': 'python-lcms2 tutorial', 'DESCRIPTOR': 'Four patches', 'NUMBER_OF_FIELDS': '7', 'NUMBER_OF_SETS': '4'}
```

`column` returns a numeric column as an array, `it8["A3", "LAB_L"]` one cell, and `data` every column.

```python
print(it8.column("LAB_L"), it8["A3", "LAB_L"])
rgb = np.column_stack([it8.column(name) for name in ("RGB_R", "RGB_G", "RGB_B")])
measured = np.column_stack([it8.column(name) for name in ("LAB_L", "LAB_A", "LAB_B")])
print(rgb.astype(int).tolist())
```

```text
[54.3 87.7 29.6 53.6] 29.6
[[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]
```

The measured Lab can be compared with the Lab that sRGB predicts for the same RGB values.

```python
expected = lcms2.convert(rgb.astype(np.uint8), "sRGB", "Lab")
for patch, de in zip(it8.patches, lcms2.delta_e(measured, expected), strict=True):
    print(patch, round(float(de), 2))
```

```text
A1 0.01
A2 1.44
A3 0.03
A4 0.01
```

Cells and header keywords are settable. `to_bytes` gives the text and `save` writes it, and `from_columns`
builds a new file from columns, for example the computed Lab.

```python
it8["A4", "LAB_L"] = 50.0
it8.properties["DESCRIPTOR"] = "Four patches, A4 edited"
print(it8.to_bytes().decode().splitlines()[2], it8["A4", "LAB_L"])
predicted = lcms2.CGATS.from_columns(
    {
        "SAMPLE_ID": it8.patches,
        "LAB_L": expected[:, 0].round(2),
        "LAB_A": expected[:, 1].round(2),
        "LAB_B": expected[:, 2].round(2),
    }
)
predicted.save("predicted.txt")
print(lcms2.CGATS.load("predicted.txt").data["LAB_A"])
```

```text
DESCRIPTOR	"Four patches, A4 edited" 50.0
[ 80.81 -79.27  68.29   0.  ]
```

Next: [4.1 Custom spaces as ICC profiles](../../04_icc_authoring/01_custom_spaces/).
