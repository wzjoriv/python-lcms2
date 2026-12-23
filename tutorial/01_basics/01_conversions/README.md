# Conversions

Convert single colors, CSS strings and arrays with one call to `lcms2.convert`.
See the [quickstart](https://wzjoriv.github.io/python-lcms2/stable/start/quickstart.html) for more.

```python
import numpy as np

import lcms2
```

`lcms2.convert(data, source, target)` takes profile or color space names. A list of integers is read as
8-bit RGB (16-bit when a value exceeds 255); Lab, XYZ and the analytic spaces (such as `oklab`, see
[3.1 Spaces](../../03_color_science/01_spaces/)) come back as floats.

```python
print(lcms2.convert([255, 0, 0], "sRGB", "Lab").round(2))
print(lcms2.convert([1.0, 0.0, 0.0], "sRGB", "oklab").round(4))
```

```text
[54.29 80.81 69.89]
[0.6279 0.2249 0.1258]
```

Colors can be CSS strings: `parse_color` gives floats in 0..1 and `to_hex` goes back. `parse_colors` reads
a list into an `(n, 3)` array.

```python
rgb = lcms2.parse_color("rebeccapurple")
print(rgb.round(3), lcms2.to_hex(rgb))
print(lcms2.convert(rgb, "sRGB", "Display P3").round(4))
print(lcms2.convert(lcms2.parse_colors(["red", "#00f", "rgb(0 128 0)"]), "sRGB", "Lab").round(1))
```

```text
[0.4 0.2 0.6] #663399
[0.3737 0.2103 0.5791]
[[  54.3   80.8   69.9]
 [  29.6   68.3 -112. ]
 [  46.3  -47.6   48.6]]
```

Arrays keep their shape, with channels on the last axis. The input dtype picks the pixel format: RGB and CMYK
profile targets keep it; Lab, XYZ and analytic spaces such as `srgb-linear` return floats, and `out_dtype` asks
for another one.

```python
img = np.random.default_rng(0).integers(0, 256, (2, 3, 3), dtype=np.uint8)
p3 = lcms2.convert(img, "sRGB", "Display P3")
print(img.dtype, "->", p3.dtype, p3.shape, p3[0, 0])
print(lcms2.convert(img, "sRGB", "Display P3", out_dtype=np.float32)[0, 0].round(4))
print(lcms2.convert(img.astype(np.uint16) * 257, "sRGB", "srgb-linear")[0, 0].round(4))
```

```text
uint8 -> uint8 (2, 3, 3) [102 129 189]
[0.4013 0.506  0.7415]
[0.1145 0.2232 0.5395]
```

Names are case-insensitive. `Profile.names()` lists the profiles and `ColorSpace.names()` the spaces.

```python
print(lcms2.Profile.names()[:6])
print(lcms2.ColorSpace.names()[:6])
```

```text
['sRGB', 'Lab', 'Lab v2', 'XYZ', 'NULL', 'Adobe RGB (1998)']
['a98-rgb', 'cmyk', 'display-p3', 'display-p3-linear', 'gray', 'hsv']
```

Next: [1.2 Profiles](../02_profiles/).
