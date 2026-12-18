# python-lcms2 tutorial

Color management with NumPy, one short lesson at a time.

```
pip install "python-lcms2[plot]"
```

Each lesson folder holds a script, a notebook of the same name and a README that shows every step with its
output. Run a script from its folder, for example `cd tutorial/01_basics/01_conversions && python conversions.py`.
Set `LCMS2_EXAMPLES_OUT` to choose where lessons write their files.

Start with [1.1 Conversions](01_basics/01_conversions/).

## Chapters

1. [Basics](01_basics/): conversions and ICC profiles
2. [Images](02_images/): transforms, soft proofing and gamut checks
3. [Color spaces](03_color_spaces/): analytic spaces and colorimetry
4. [ICC authoring](04_icc_authoring/): your own spaces, tone curves and device links
5. [Colormaps](05_colormaps/): perceptual colormaps
