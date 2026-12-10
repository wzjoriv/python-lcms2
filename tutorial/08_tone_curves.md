# Tone curves

Build, evaluate, invert and compose ToneCurve objects, and use them to make RGB and gray profiles.

```python
import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import ToneCurve

x = np.linspace(0, 1, 5)
```

Curves come from a gamma, a parametric formula, a table of values or a standard (`srgb`, `rec709`). A
curve is called on floats in 0..1 (or on uint16 data).

```python
gamma = ToneCurve.gamma(2.2)
srgb = ToneCurve.srgb()
print(gamma)
print(gamma(x).round(4))
print(srgb(x).round(4))
```

```text
ToneCurve(parametric type 1, 4096 entries, gamma~2.2)
[0.     0.0474 0.2176 0.531  1.    ]
[0.     0.0509 0.214  0.5225 1.    ]
```

`parametric(type, params)` takes the ICC types; type 4 with these five numbers is the sRGB curve.
`tabulated` interpolates between the samples you give.

```python
formula = ToneCurve.parametric(4, [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045])
print(np.abs(formula(x) - srgb(x)).max().round(6))
table = ToneCurve.tabulated([0, 0.1, 0.5, 1])
print(table, table(x).round(4))
```

```text
0.0
ToneCurve(tabulated, 4096 entries, gamma~1.71) [0.    0.075 0.3   0.625 1.   ]
```

Inspect a curve: gamma estimate, shape flags and the sampled table (uint16). `estimate_gamma` raises when
the curve is not close enough to a power law for `precision` (default 0.01), so loosen it for sRGB.

```python
print(round(gamma.estimate_gamma(), 3), round(srgb.estimate_gamma(precision=0.5), 3))
print(gamma.is_monotonic, gamma.is_descending, gamma.is_linear, ToneCurve.linear().is_linear)
print(len(gamma.table), gamma.table[[0, 2048, 4095]])
```

```text
2.2 2.202
True False False True
4096 [    0 14271 65535]
```

`inverse()` undoes a curve. `a.then(b)` computes `b(a(x))` and `a.join(b)` computes `b.inverse()(a(x))`;
both are sampled at 4096 points, so results carry a small sampling error.

```python
print(gamma.inverse()(gamma(x)).round(4))
print(ToneCurve.gamma(2).then(ToneCurve.gamma(1.5))(x).round(4))
print(gamma.join(gamma)(x).round(3))
```

```text
[0.   0.25 0.5  0.75 1.  ]
[0.     0.0156 0.125  0.4219 1.    ]
[0.   0.25 0.5  0.75 1.  ]
```

Curves build profiles: `gamma=` on `Profile.rgb` and `Profile.gray` takes a number, a `ToneCurve`, a
`(type, params)` tuple, or one of these per channel.

```python
rgb = lcms2.Profile.rgb("D65", gamma=srgb, description="Curve RGB")
gray = lcms2.Profile.gray("D50", gamma=gamma)
print(rgb.trc["gTRC"], gray)
print(lcms2.convert([0.5, 0.5, 0.5], rgb, "srgb-linear").round(4))
```

```text
ToneCurve(parametric type 4, 4096 entries, gamma~2.2) <Profile 'gray built-in' GRAY display v4.4>
[0.214 0.214 0.214]
```

A linearization profile applies per-channel curves as a device link. A device link is used as a
one-element chain: `Transform([link])`.

```python
link = lcms2.Profile.linearization([gamma] * 3, color_space="RGB")
print(link, link.device_class)
print(lcms2.Transform([link])(np.array([[0.0, 0.5, 1.0]])).round(4))
```

```text
<Profile 'Linearization built-in' RGB link v4.4> link
[[0.     0.2176 1.    ]]
```

The curves side by side on a fine grid. The sRGB curve stays close to gamma 2.2, the inverse of
gamma 2.2 bends the other way, and the dashed diagonal is the identity.

```python
fine = np.linspace(0, 1, 256)
curves = {
    "gamma 2.2": gamma,
    "sRGB": srgb,
    "parametric": ToneCurve.parametric(1, [1.8]),
    "gamma 2.2 inverse": gamma.inverse(),
}
fig, ax = plt.subplots(figsize=(4.5, 4.5))
ax.plot(fine, fine, color="lightgray", linestyle="--")
for label, curve in curves.items():
    ax.plot(fine, curve(fine), label=label)
ax.set_xlabel("input")
ax.set_ylabel("output")
ax.set_aspect("equal")
ax.legend()
plt.show()
```

<p align="center"><img src="08_tone_curves-outputs/15-1.png" alt="Output of cell 15" width="417"></p>
