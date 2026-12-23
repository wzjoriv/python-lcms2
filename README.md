# python-lcms2

Color management for NumPy. Convert images between ICC profiles and color spaces in one call, measure color
differences, build exact ICC profiles from your own NumPy color math, and make perceptually uniform colormaps,
all backed by [LittleCMS 2](https://github.com/mm2/Little-CMS).

[![Tests](https://github.com/wzjoriv/python-lcms2/actions/workflows/ci.yml/badge.svg)](https://github.com/wzjoriv/python-lcms2/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/python-lcms2)](https://pypi.org/project/python-lcms2/)
[![Python](https://img.shields.io/pypi/pyversions/python-lcms2)](https://pypi.org/project/python-lcms2/)
[![Free-threaded](https://img.shields.io/badge/free--threaded-3.14t%20%7C%203.15t-blue)](https://pypi.org/project/python-lcms2/#files)
[![PyPy](https://img.shields.io/badge/PyPy-3.11-blue)](https://pypi.org/project/python-lcms2/#files)
[![Pyodide](https://img.shields.io/badge/Pyodide-314%2B%20(Python%203.14)-blue)](https://pypi.org/project/python-lcms2/#files)
[![LittleCMS 2.20](https://img.shields.io/badge/LittleCMS-2.20-blue)](https://github.com/mm2/Little-CMS)
[![Linux · Windows · macOS](https://img.shields.io/badge/OS-Linux%20%C2%B7%20Windows%20%C2%B7%20macOS-blue)](https://pypi.org/project/python-lcms2/#files)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/wzjoriv/python-lcms2/blob/main/LICENSE)
[![Documentation](https://img.shields.io/badge/docs-wzjoriv.github.io%2Fpython--lcms2-blue)](https://wzjoriv.github.io/python-lcms2)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

## Features

| Feature | What you get |
|---|---|
| One-call conversion | `lcms2.convert(img, "sRGB", "Display P3")`: pixel formats come from the array's dtype and shape. |
| Profiles | 26 built-ins (sRGB, Display P3, Adobe RGB, ProPhoto, Rec.2020, Lab, XYZ, …), ICC files, bytes; read and edit header, text (several languages), tags and a metadata dictionary; fast gamut boundary tests. |
| Transforms | Rendering intents, black-point compensation, soft proofing with gamut check, multi-profile chains, device links, `.cube` 3D LUTs (load and write). |
| Fast and safe | The GIL is released during transforms; any contiguity or stride; alpha channels carried through. |
| Color spaces | OKLab, OKLCh, CIE LCh, HSV, HWB, Display P3, Rec.2100 PQ/HLG, … as NumPy functions, mixed freely with ICC profiles. |
| ICC authoring | `lcms2.Profile(my_space)` traces your NumPy `to_xyz`/`from_xyz` into an ICC v4 profile, exact where ICC can express the space; `to_icc_profile(version=5)` for the rest. |
| Colorimetry | ΔE 76/94/2000/CMC/BFD, CIECAM02, white point ⇄ color temperature, chromatic adaptation. |
| Tone curves | Gamma, parametric and tabulated curves; segmented curves; evaluate, invert, join; estimate the gamma of RGB profiles. |
| Colormaps | Perceptually uniform colormaps in OKLab, gamut-mapped, color-vision-deficiency simulation, matplotlib export. |
| Measurement data | Read and write CGATS / IT8 files. |

Wheels on PyPI for Windows (x86-64, 32-bit, and ARM64 from Python 3.11), Linux (glibc and musl, x86-64 and ARM64) and
macOS (Intel and Apple silicon): CPython 3.10 and later, including free-threaded 3.14t and 3.15t, PyPy 3.11, and
Pyodide 314+ in the browser. NumPy 2.0+ is the only dependency; LittleCMS is compiled in.

## Install

```bash
pip install python-lcms2
pip install "python-lcms2[plot]"      # + matplotlib for colormap export
```

## Use

```python
import numpy as np
import lcms2

img = np.asarray(...)                                  # (H, W, 3) uint8, e.g. from Pillow or OpenCV

p3  = lcms2.convert(img, "sRGB", "Display P3")         # uint8 in, uint8 out
lab = lcms2.Profile("sRGB").transform(img, "Lab")      # float64 L*a*b*

lcms2.convert([255, 0, 0], "sRGB", "Lab", intent="relative")
# array([54.29, 80.81, 69.89])
lcms2.convert([255, 0, 0], "sRGB", "oklab")
# array([0.6279, 0.2249, 0.1258])
```

Reuse a `Transform` when converting many images; formats are resolved per input and cached. `press.icc` stands
for your printer's profile (or one from [ECI](https://www.eci.org/en/downloads)); the built-in `"Coated CMYK"` works
without a file:

```python
to_cmyk = lcms2.Transform("sRGB", lcms2.Profile("press.icc"), intent="perceptual", bpc=True)
cmyk = to_cmyk(img)                                    # (H, W, 4) uint8
```

### Profiles

```python
srgb = lcms2.Profile("sRGB")                  # built-in (case-insensitive: "display p3", "adobe rgb", …)
cmyk = lcms2.Profile("press.icc")             # a file
web  = lcms2.Profile.from_bytes(icc_bytes)    # bytes, e.g. embedded in an image

cmyk                                          # <Profile 'Fogra27L CMYK Coated Press' CMYK output v2.2>
cmyk.color_space, cmyk.device_class, cmyk.tags
cmyk.description = "Press proof"
cmyk.save("press-v2.icc")
```

### Soft proofing

```python
proof = lcms2.Transform(srgb, srgb, proof=cmyk, gamut_check=True)
proof(img)                                    # how img prints; out-of-gamut pixels marked magenta
```

### Your own color space, as an ICC profile

```python
M = lcms2.spaces.srgb.matrix                  # linear sRGB to XYZ (D50)
M_inv = np.linalg.inv(M)

class Gamma18(lcms2.ColorSpace):
    n_channels = 3
    def to_xyz(self, rgb, /):
        return rgb ** 1.8 @ M.T
    def from_xyz(self, xyz, /):
        return np.clip(xyz @ M_inv.T, 0, None) ** (1 / 1.8)

profile = lcms2.Profile(Gamma18())            # exact matrix/TRC profile, usable in any CMS
profile.save("gamma18.icc")
lcms2.convert(img, profile, "sRGB")
```

Built-in analytic spaces (`lcms2.spaces.oklab`, `oklch`, `hsv`, `display_p3`, `rec2100_pq`, …) work the same
way. Some have exact profiles as they are (`lcms2.spaces.display_p3.profile`); spaces such as OKLab are written exactly
with `lcms2.spaces.oklab.to_icc_profile("oklab.icc", version=5)`.

### Color differences

```python
lcms2.delta_e(lab1, lab2)                     # CIEDE2000, vectorized over (..., 3)
lcms2.delta_e(lab1, lab2, method="cmc", l=2, c=1)
```

### Colormaps

```python
import matplotlib.pyplot as plt

cm = lcms2.Colormap.from_colors(["#0b1a3a", "#f08a24", "#fff6d5"])   # interpolated in OKLab
cm = lcms2.Colormap.get("sunrise")            # Colormap.names() lists the built-ins

rgb = cm(np.linspace(0, 1, 256))              # (256, 3) floats; bytes=True for uint8
cm.is_lightness_monotonic(), cm.uniformity()

y, x = np.mgrid[-3:3:300j, -3:3:300j]
field = np.sin(x) * np.cos(y) + 0.5 * np.exp(-(x**2 + y**2))
plt.imshow(field, cmap=cm.to_matplotlib())
plt.imshow(field, cmap=cm.simulate("deuteranopia").to_matplotlib())   # color-vision-deficiency preview
```

<p align="center">
  <img src="https://raw.githubusercontent.com/wzjoriv/python-lcms2/main/docs/_static/examples/readme_colormap.png" alt="A heatmap in sunrise and its deuteranopia preview" width="560">
</p>

## Tutorial

[`tutorial/`](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial) is a short course in five chapters: basics, images, color science, ICC authoring and colormaps. Each lesson folder holds a runnable script, a notebook and a README that shows every step with its output. Figures from the tutorial:

| | | |
|:---:|:---:|:---:|
| [![Soft proof and out-of-gamut pixels](https://raw.githubusercontent.com/wzjoriv/python-lcms2/main/tutorial/02_images/02_proofing/outputs/07-1.png)](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/02_images/02_proofing)<br>[Soft proof and out-of-gamut pixels](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/02_images/02_proofing) | [![Gradients mixed in sRGB vs OKLab](https://raw.githubusercontent.com/wzjoriv/python-lcms2/main/tutorial/03_color_science/01_spaces/outputs/09-1.png)](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/03_color_science/01_spaces)<br>[Gradients mixed in sRGB vs OKLab](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/03_color_science/01_spaces) | [![CIEDE2000 heatmap](https://raw.githubusercontent.com/wzjoriv/python-lcms2/main/tutorial/03_color_science/02_colorimetry/outputs/09-1.png)](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/03_color_science/02_colorimetry)<br>[CIEDE2000 heatmap](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/03_color_science/02_colorimetry) |
| [![Tone curves](https://raw.githubusercontent.com/wzjoriv/python-lcms2/main/tutorial/01_basics/03_tone_curves/outputs/08-1.png)](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/01_basics/03_tone_curves)<br>[Tone curves](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/01_basics/03_tone_curves) | [![Built-in perceptual colormaps](https://raw.githubusercontent.com/wzjoriv/python-lcms2/main/tutorial/05_colormaps/01_colormaps/outputs/05-1.png)](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/05_colormaps/01_colormaps)<br>[Built-in perceptual colormaps](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/05_colormaps/01_colormaps) | [![Color-vision-deficiency preview](https://raw.githubusercontent.com/wzjoriv/python-lcms2/main/tutorial/05_colormaps/01_colormaps/outputs/09-1.png)](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/05_colormaps/01_colormaps)<br>[Color-vision-deficiency preview](https://github.com/wzjoriv/python-lcms2/tree/main/tutorial/05_colormaps/01_colormaps) |

## Documentation

- [Installation](https://wzjoriv.github.io/python-lcms2/stable/start/installation.html) and [quickstart](https://wzjoriv.github.io/python-lcms2/stable/start/quickstart.html)
- Guides: [profiles](https://wzjoriv.github.io/python-lcms2/stable/guides/profiles.html), [transforms and proofing](https://wzjoriv.github.io/python-lcms2/stable/guides/transforms.html), [color spaces](https://wzjoriv.github.io/python-lcms2/stable/guides/spaces.html), [ICC authoring](https://wzjoriv.github.io/python-lcms2/stable/guides/icc-authoring.html), [colorimetry](https://wzjoriv.github.io/python-lcms2/stable/guides/colorimetry.html), [colormaps](https://wzjoriv.github.io/python-lcms2/stable/guides/colormaps.html), [CGATS files](https://wzjoriv.github.io/python-lcms2/stable/guides/cgats.html)
- [Value ranges and pixel formats](https://wzjoriv.github.io/python-lcms2/stable/explanation/formats.html)
- [API reference](https://wzjoriv.github.io/python-lcms2/stable/reference/api.html)
- [Migrating to 0.9](https://wzjoriv.github.io/python-lcms2/stable/reference/migrating-0.9.html) and [coming from LittleCMS](https://wzjoriv.github.io/python-lcms2/stable/reference/coming-from-littlecms.html)

## Contributing

Building from source and the developer commands are in the [contributing guide](https://wzjoriv.github.io/python-lcms2/stable/contributing.html).

## License

MIT. LittleCMS is © Marti Maria Saguer, MIT license (`vendor/Little-CMS/LICENSE`).
