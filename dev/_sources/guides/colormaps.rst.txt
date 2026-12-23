Colormaps
=========

:class:`lcms2.Colormap` builds colormaps by interpolating in a perceptual space (OKLab by default), so equal
steps in data look like equal steps in color. Tutorial lesson: :doc:`../tutorial/05_colormaps/01_colormaps/index`.

.. code-block:: python

   cm = lcms2.Colormap.from_colors(["#0b1a3a", "#f08a24", "#fff6d5"])
   cm = lcms2.Colormap.sequential(250)                       # one hue, lightness ramp
   cm = lcms2.Colormap.diverging("#2b5fb4", "#b4352b")
   cm = lcms2.Colormap.cyclic()                              # constant lightness, hue rotation
   cm = lcms2.Colormap.qualitative(8)                        # distinct categories
   cm = lcms2.Colormap.get("glacier")                        # Colormap.names() lists the built-ins

The built-ins are sequential (``ember``, ``glacier``, ``graphite`` (neutral gray), ``lagoon``, ``meadow``, ``orchid``,
``sunrise``), diverging (``polar``, ``verdant``), cyclic (``halo``) and qualitative (``parade`` with 8 colors and
``mosaic`` with 12). ``mosaic`` is chosen so every pair of its colors stays at least 11 ΔE2000 apart for normal vision
and under deuteranopia, protanopia and tritanopia; take its first colors when you need fewer categories. Add ``_r``
to a name for the reversed map.

``from_colors`` takes ``space=`` (the space to interpolate in, ``"oklab"`` by default; cylindrical spaces such as
``"oklch"`` take the shorter hue arc), ``n=`` (samples, 256 by default) and ``positions=`` (where each color sits
on 0..1; ``"uniform"`` spaces them by perceived distance so each step looks the same size):

.. code-block:: python

   cm = lcms2.Colormap.from_colors(["#0b1a3a", "#f08a24", "#fff6d5"], n=64, positions=[0, 0.3, 1])
   cm = lcms2.Colormap.from_colors(["red", "yellow", "blue"], space="oklch", positions="uniform")

Colors may be hex strings, CSS names, ``rgb(...)`` strings, 0-1 floats or 0-255 integers
(:func:`lcms2.parse_colors`).

Colors that interpolate outside sRGB are brought back by reducing chroma at constant lightness and hue
(``gamut="chroma"``, default); ``gamut="clip"`` clips each channel and ``gamut="none"`` leaves them alone.

Using one
---------

.. code-block:: python

   rgb  = cm(values, vmin=0, vmax=10)           # (..., 3) floats
   rgba = cm(values, alpha=0.8, bytes=True)     # (..., 4) uint8
   cm.reversed(), cm.resampled(16), cm[64:192]
   plt.imshow(data, cmap=cm.to_matplotlib())    # or cm.register() then cmap="name"
   cm(values, nan_color="#888888")              # color for NaN values
   cm.hex()                                     # ['#0b1a3a', ...]
   cm.lightness()                               # OKLab L of each entry
   cm.to_image(256, 32)                         # (32, 256, 3) uint8 swatch
   cm.save("map.json")                          # .png, .csv, .json, .txt
   cm = lcms2.Colormap.load("map.json")         # read one back

In Jupyter a colormap displays as a swatch.

Checking one
------------

.. code-block:: python

   cm.is_lightness_monotonic()                  # sequential maps should be
   cm.uniformity()                              # spread of perceptual step sizes; lower is better
   cm.simulate("deuteranopia")                  # also protanopia, tritanopia; severity=0..1
