# Device links and options

Bake a transform into a device link, limit ink and adjust colors with abstract profiles.

```python
import numpy as np

import lcms2

img = np.array([[10, 100, 200], [250, 30, 90]], np.uint8)
```

`Transform.to_device_link()` bakes a chain into one profile. Run a link as a one-element chain.

```python
chain = lcms2.Transform(["sRGB", lcms2.Profile.abstract(saturation=20), "Display P3"], intent="relative")
link = chain.to_device_link()
link.save("vivid_p3.icc")
print(link.device_class.name)
print(lcms2.Transform([lcms2.Profile.open("vivid_p3.icc")])(img), chain(img), sep="\n")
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

Next: [5.1 Colormaps](../../05_colormaps/01_colormaps/).
