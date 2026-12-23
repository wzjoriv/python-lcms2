# python-lcms2 tutorial

Color management with NumPy, one short lesson at a time.

```
pip install "python-lcms2[plot]" pillow
```

Each lesson folder holds a script, a notebook of the same name and a README that shows every step with its
output. Run a script from its folder, for example `cd tutorial/01_basics/01_conversions && python conversions.py`. Lessons write their files to the current folder.

Start with [1.1 Conversions](01_basics/01_conversions/).

## Chapters

1. [Basics](01_basics/): conversions, ICC profiles and tone curves
2. [Images](02_images/): transforms, soft proofing, gamut checks, device links and `.cube` LUTs
3. [Color science](03_color_science/): analytic spaces, colorimetry and measurement files
4. [ICC authoring](04_icc_authoring/): your own spaces and print CMYK as ICC profiles
5. [Colormaps](05_colormaps/): perceptual colormaps
