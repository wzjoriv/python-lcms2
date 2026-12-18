# Profiles

Open, inspect, edit, create and save ICC profiles.

Run it with `python profiles.py`, or open `profiles.ipynb`.

```python
import os
import tempfile
from pathlib import Path

import numpy as np

import lcms2

out = Path(os.environ.get("LCMS2_EXAMPLES_OUT") or tempfile.mkdtemp())
```

`Profile(name)` opens a built-in profile. The header, tags, colorants and tone curves are properties.

```python
srgb = lcms2.Profile("sRGB")
print(srgb)
print(srgb.color_space, srgb.pcs, srgb.device_class, srgb.version)
print(srgb.tags)
print(srgb.colorants.round(4))
print(srgb.trc["rTRC"]([0.0, 0.5, 1.0]).round(4))
```

```text
<Profile 'sRGB built-in' RGB display v4.4>
RGB XYZ display 4.4
['desc', 'cprt', 'wtpt', 'chad', 'rXYZ', 'bXYZ', 'gXYZ', 'rTRC', 'gTRC', 'bTRC', 'chrm']
[[0.436  0.2225 0.0139]
 [0.3851 0.7169 0.0971]
 [0.143  0.0606 0.7139]]
[0.    0.214 1.   ]
```

Text fields are settable. `save` writes a file and `Profile.open` reads it back; `to_bytes` and
`from_bytes` do the same in memory.

```python
custom = lcms2.Profile("Display P3")
custom.description = "My display"
path = out / "my_display.icc"
custom.save(path)
print(lcms2.Profile.open(path).description, path.stat().st_size, "bytes")
print(lcms2.Profile.from_bytes(custom.to_bytes()).description)
```

```text
My display 580 bytes
My display
```

Create profiles from numbers: primaries and a gamma for RGB, a white point and a gamma for gray.

```python
wide = lcms2.Profile.rgb("D65", ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)), 2.2, description="Wide RGB")
gray = lcms2.Profile.gray("D65", 2.2)
print(wide, gray)
```

```text
<Profile 'Wide RGB' RGB display v4.4> <Profile 'gray built-in' GRAY display v4.4>
```

`Profile.transform` converts pixels to another profile or color space name.

```python
rgb = np.array([[255, 128, 0], [10, 200, 30]], np.uint8)
print(wide.transform(rgb, "sRGB"))
print(srgb.transform(rgb, "Lab").round(2))
```

```text
[[255  99   0]
 [  0 213   0]]
[[ 67.82  45.49  74.84]
 [ 70.56 -65.    63.34]]
```
