# Device links and options

Bake a transform into a device link, limit ink, adjust colors with abstract profiles and tune transforms.

Run it with `python device_links.py`, or open `device_links.ipynb`.

```python
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np

import lcms2

out = Path(os.environ.get("LCMS2_EXAMPLES_OUT") or tempfile.mkdtemp())
img = np.array([[10, 100, 200], [250, 30, 90]], np.uint8)
```

`Transform.to_device_link()` bakes a chain into one profile. Run a link as a one-element chain.

```python
chain = lcms2.Transform(["sRGB", lcms2.Profile.abstract(saturation=20), "Display P3"], intent="relative")
link = chain.to_device_link()
link.save(out / "vivid_p3.icc")
print(link.device_class.name)
print(lcms2.Transform([lcms2.Profile.open(out / "vivid_p3.icc")])(img), chain(img), sep="\n")
```

```text
LINK
[[  0  98 226]
 [250   0  86]]
[[  0  98 226]
 [250   0  86]]
```

`Profile.ink_limiting` caps total CMYK ink in percent. Float CMYK is 0..100 per channel.

```python
limited = lcms2.Transform([lcms2.Profile.ink_limiting(200)])(
    np.array([[100.0, 100, 100, 100], [10, 20, 30, 0]])
)
print(limited.round(1), limited.sum(axis=-1).round(1))
```

```text
[[ 33.3  33.3  33.3 100. ]
 [ 10.   20.   30.    0. ]] [200.  60.]
```

`optimize`, `precision` and `flags` tune how LittleCMS builds a transform; results agree to a digit or two.

```python
fast = lcms2.convert(img, "sRGB", "Display P3")
exact = lcms2.Transform("sRGB", "Display P3", flags=lcms2.Flag.NOOPTIMIZE | lcms2.Flag.HIGHRESPRECALC)(img)
print(np.abs(fast.astype(int) - exact).max())
```

```text
0
```

Header fields and raw tags are editable, and profiles pickle, so they cross process boundaries.

```python
profile = lcms2.Profile("sRGB")
profile.set_header(rendering_intent=1)
copy = pickle.loads(pickle.dumps(profile))
print(copy.rendering_intent, len(copy.read_tag_raw("wtpt")), "bytes")
```

```text
1 20 bytes
```
