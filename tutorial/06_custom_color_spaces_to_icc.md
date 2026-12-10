# Custom color spaces as ICC profiles

Write a color space as two NumPy functions, turn it into an ICC profile of version 2, 4 or 5, and read it back.

```python
import os
import tempfile
from pathlib import Path

import numpy as np

import lcms2
from lcms2.icc import ICCSpace
from lcms2.spaces import ColorSpace

out = Path(os.environ.get("LCMS2_EXAMPLES_OUT") or tempfile.mkdtemp())
```

A color space is `to_xyz` and `from_xyz` on arrays shaped `(..., n_channels)`, with XYZ relative to D50.
This one is an RGB space with gamma 1.8 and the sRGB primaries.

```python
M = np.array(
    [[0.4360747, 0.3850649, 0.1430804], [0.2225045, 0.7168786, 0.0606169], [0.0139322, 0.0971045, 0.7141733]]
)
M_inv = np.linalg.inv(M)


class Gamma18(ColorSpace):
    n_channels = 3

    def to_xyz(self, rgb):
        return (np.asarray(rgb) ** 1.8) @ M.T

    def from_xyz(self, xyz):
        return np.clip(np.asarray(xyz) @ M_inv.T, 0, None) ** (1 / 1.8)


gamma18 = Gamma18()
rgb = np.array([[0.2, 0.5, 0.8], [0.9, 0.1, 0.3]])
print(gamma18.transform(rgb, lcms2.spaces.srgb).round(5))
```

```text
[[0.26046 0.5723  0.83757]
 [0.91983 0.13261 0.37274]]
```

`to_icc_profile` traces the functions and picks the most exact ICC representation. It returns the file
bytes, the method chosen and the reasons. `version` is 2, 4 (default) or 5.

```python
for version in (2, 4, 5):
    info = gamma18.to_icc_profile(version=version)
    print(version, info["method"], len(info["bytes"]), "bytes")
print(info["notes"])
```

```text
2 exact_matrix_trc 8688 bytes
4 exact_matrix_trc 516 bytes
5 exact_mpet 1080 bytes
['2-stage matrix/curve chain (curveset -> matrix) as mpet elements']
```

`Profile(space)` (or `Profile.from_space`) builds a LittleCMS profile directly, ready for transforms and
for saving. It matches the space to within the precision of a 16-bit ICC curve.

```python
profile = lcms2.Profile(gamma18)
print(profile, profile.tags)
path = out / "gamma18.icc"
profile.save(path)
print(path.name)
print(lcms2.convert(rgb, profile, "sRGB").round(5))
```

```text
<Profile 'Gamma18 (python-lcms2)' RGB display v4.4> ['desc', 'cprt', 'wtpt', 'rXYZ', 'rTRC', 'gXYZ', 'gTRC', 'bXYZ', 'bTRC']
gamma18.icc
[[0.2604  0.5723  0.83757]
 [0.91988 0.1326  0.37274]]
```

Reading the file back gives the same colors. `ICCSpace` evaluates an ICC profile in pure NumPy, so it
also reads version 5 profiles, which LittleCMS does not.

```python
space = ICCSpace(path.read_bytes())
print(space)
print(space.transform(rgb, lcms2.spaces.srgb).round(5))
v5 = ICCSpace(gamma18.to_icc_profile(version=5)["bytes"])
print(v5.transform(rgb, lcms2.spaces.srgb).round(5))
```

```text
<ICCSpace name='Gamma18 (python-lcms2)' n_channels=3>
[[0.26047 0.5723  0.83757]
 [0.91984 0.13258 0.37274]]
[[0.26046 0.5723  0.83757]
 [0.91983 0.13261 0.37274]]
```

A space that is not RGB: one channel holding log luminance. `device_domain` is the range of real device
values; the profile stores it in a `crsD` tag and real values round-trip through it. Through LittleCMS
use `intent="relative"` for exact XYZ: the default perceptual intent of v4 profiles shifts the black point.

```python
class LogLuminance(ColorSpace):
    n_channels = 1
    device_domain = (np.log(1e-10), 0.0)

    def to_xyz(self, value):
        y = np.exp(value[..., 0])
        zero = np.zeros_like(y)
        return np.stack([zero, y, zero], axis=-1)

    def from_xyz(self, xyz):
        return np.log(np.maximum(xyz[..., 1:2], 1e-10))


log_lum = LogLuminance()
info = log_lum.to_icc_profile(version=5)
print(info["method"])
print(info["notes"][1])
values = np.array([[-8.0], [-2.0], [-0.5]])
print(log_lum.transform(values, "xyz-d50").round(5))
print(ICCSpace(info["bytes"]).transform(values, "xyz-d50").round(5))
print(lcms2.convert(values, lcms2.Profile(log_lum), "xyz-d50", intent="relative").round(5))
```

```text
exact_mpet
device_domain [(-23.025850929940457, 0.0)] mapped onto [0, 1] and stored in a 'crsD' tag
[[0.0000e+00 3.4000e-04 0.0000e+00]
 [0.0000e+00 1.3534e-01 0.0000e+00]
 [0.0000e+00 6.0653e-01 0.0000e+00]]
[[0.0000e+00 3.4000e-04 0.0000e+00]
 [0.0000e+00 1.3534e-01 0.0000e+00]
 [0.0000e+00 6.0653e-01 0.0000e+00]]
[[0.0000e+00 3.4000e-04 0.0000e+00]
 [0.0000e+00 1.3535e-01 0.0000e+00]
 [0.0000e+00 6.0654e-01 0.0000e+00]]
```

Built-in spaces write profiles too. OKLab cannot be a v2 or v4 matrix profile, so v4 gets a lookup table
and v5 an exact calculator-style element. Passing `strict=True` raises `ICCWriteError` instead of falling
back to a sampled table when nothing exact fits.

```python
oklab = lcms2.spaces.oklab
for version in (4, 5):
    info = oklab.to_icc_profile(version=version)
    print(version, info["method"], len(info["bytes"]))
color = [0.7, 0.1, 0.05]
print(oklab.transform(color, lcms2.spaces.srgb).round(6))
print(ICCSpace(info["bytes"]).transform(color, lcms2.spaces.srgb).round(6))
```

```text
4 exact_lut 296400
5 exact_mpet 1288
[0.86001  0.510068 0.473994]
[0.86001  0.510068 0.473994]
```
