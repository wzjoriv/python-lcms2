"""
# Tone curves

Build, evaluate, invert and compose `ToneCurve` objects, and make profiles from them.
See [tone curves in the colorimetry guide](https://wzjoriv.github.io/python-lcms2/stable/guides/colorimetry.html#tone-curves) for more.
"""

import math

import matplotlib.pyplot as plt
import numpy as np

import lcms2
from lcms2 import CurveSegment, ToneCurve

x = np.linspace(0, 1, 5)

# %% [markdown]
# Curves come from a gamma, an ICC parametric formula, a table or a standard, and are called on 0..1 floats.

# %%
gamma = ToneCurve.gamma(2.2)
srgb = ToneCurve.srgb()
formula = ToneCurve.parametric(4, [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045])
table = ToneCurve.tabulated([0, 0.1, 0.5, 1])
print(gamma(x).round(4), srgb(x).round(4))
print(np.abs(formula(x) - srgb(x)).max().round(6), table(x).round(4))

# %% [markdown]
# `inverse()` undoes a curve and `a.then(b)` computes `b(a(x))`, sampled at 4096 points.

# %%
print(gamma.inverse()(gamma(x)).round(4))
print(ToneCurve.gamma(2).then(ToneCurve.gamma(1.5))(x).round(4))
print(round(srgb.estimate_gamma(precision=0.5), 3))

# %% [markdown]
# `gamma=` on `Profile.rgb` and `Profile.gray` takes a number, a curve or one per channel.
# `Profile.linearization` makes a device link of per-channel curves; a `Transform` applies it. Transforms come
# back in [2.1 Transforms](../../02_images/01_transforms/) and device links in
# [2.3 Device links](../../02_images/03_device_links/).

# %%
rgb = lcms2.Profile.rgb("D65", gamma=srgb, description="Curve RGB")
print(lcms2.convert([0.5, 0.5, 0.5], rgb, "srgb-linear").round(4))
link = lcms2.Profile.linearization([gamma] * 3, color_space="RGB")
print(lcms2.Transform([link])(np.array([[0.0, 0.5, 1.0]])).round(4))

# %%
fine = np.linspace(0, 1, 256)
fig, ax = plt.subplots(figsize=(4.5, 4.5))
ax.plot(fine, fine, color="lightgray", linestyle="--")
curves = {
    "gamma 2.2": gamma,
    "sRGB": srgb,
    "parametric (sRGB formula)": formula,
    "table": table,
    "gamma 2.2 inverse": gamma.inverse(),
}
for (label, curve), style in zip(curves.items(), ["-", "-", ":", "-", "-"], strict=True):
    ax.plot(fine, curve(fine), style, label=label, linewidth=2.5 if style == ":" else 1.5)
ax.set_aspect("equal")
ax.legend()
plt.show()

# %% [markdown]
# `ToneCurve.segmented` joins pieces, each a `CurveSegment` with its own domain and formula. The sRGB curve is a
# linear toe and a power law; `curve.segments` lists the pieces back.

# %%
toe = CurveSegment(-math.inf, 0.04045, 6, (1, 1 / 12.92, 0, 0))
power = CurveSegment(0.04045, math.inf, 6, (2.4, 1 / 1.055, 0.055 / 1.055, 0))
pieces = ToneCurve.segmented([toe, power])
fine = np.linspace(0, 1, 256)
print(np.abs(pieces(fine) - srgb(fine)).max().round(6))
print([(round(s.start, 4), round(s.end, 4), s.type) for s in pieces.segments])

# %% [markdown]
# Next: [2.1 Transforms](../../02_images/01_transforms/transforms.py).
