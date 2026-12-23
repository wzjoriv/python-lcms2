Color spaces
============

:mod:`lcms2.spaces` defines color spaces as NumPy functions to and from CIE XYZ (D50). They need no ICC profile and
mix freely with profiles. To write one as an ICC profile see :doc:`icc-authoring`; tutorial lesson:
:doc:`../tutorial/03_color_science/01_spaces/index`.

.. code-block:: python

   >>> from lcms2.spaces import srgb, oklab, oklch
   >>> srgb.transform([1.0, 0.0, 0.0], oklch).round(4)  # spaces, names or profiles
   array([ 0.628 ,  0.2577, 29.2339])
   >>> oklab.transform([0.7, 0.1, 0.05], "Display P3").round(4)   # profile names work too
   array([0.8119, 0.5268, 0.4868])

Available: ``srgb``, ``srgb_linear``, ``display_p3``, ``display_p3_linear``, ``a98_rgb``, ``prophoto_rgb``, ``rec2020``,
``rec2100_linear``, ``rec2100_pq``, ``rec2100_hlg``, ``xyz_d50``, ``xyz_d65``, ``oklab``, ``oklch``, ``lch``, ``hsv``, ``hwb``,
``cmyk`` (a formula, not an ink model), ``print_cmyk`` (an ink model of a press, see :doc:`profiles`), ``gray``,
``loggray``. :meth:`lcms2.ColorSpace.names` lists the registered names (lower-case, hyphenated: ``"display-p3"``);
``ColorSpace.get(name)`` (or ``lcms2.spaces.get(name)``) returns one; case, spaces, ``-`` and ``_`` are ignored.

Spaces and profiles
-------------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - From
     - To
     - Call
   * - space
     - profile
     - ``lcms2.Profile(space)`` or ``space.profile`` (cached)
   * - profile
     - space
     - ``profile.space``
   * - anything
     - anything
     - ``lcms2.convert(x, a, b)`` / ``space.transform(x, b)``

When either side of a conversion is a color space, the conversion goes through XYZ D50 in ``float64``;
only the profile side follows ``intent``, ``bpc``, ``proof`` and ``gamut_check``. Between two color spaces
the conversion is analytic NumPy (parallel for large arrays) and those options raise ``ValueError``.
Profile-to-profile conversions stay in LittleCMS. String targets resolve built-in profile names first
(``"display-p3"`` is the Display P3 profile), then registered space names; pass a space object to stay
analytic.

Your own space
--------------

Subclass :class:`~lcms2.ColorSpace` and implement ``to_xyz`` / ``from_xyz`` on ``(..., n_channels)``
arrays. ``to_xyz`` and ``from_xyz`` take their argument positionally only, so mark overrides with ``/``.
Subclasses register themselves by ``name`` (default: derived from the class name, so ``Gamma18`` is ``"gamma18"``).

.. code-block:: python

   import numpy as np
   import lcms2

   M = lcms2.spaces.srgb.matrix          # linear sRGB to XYZ D50
   M_inv = np.linalg.inv(M)

   class Gamma18(lcms2.ColorSpace):
       n_channels = 3
       def to_xyz(self, rgb, /):
           return rgb ** 1.8 @ M.T
       def from_xyz(self, xyz, /):
           return np.clip(xyz @ M_inv.T, 0, None) ** (1 / 1.8)

.. code-block:: python

   >>> lcms2.spaces.get("gamma18").transform([1.0, 0.5, 0.0], "sRGB").round(3)
   array([1.   , 0.572, 0.   ])

The constructor also builds one from functions, ``ColorSpace(n_channels, to_xyz, from_xyz, name=,
device_domain=, channel_names=)``; such a space is not registered by name.

:class:`~lcms2.spaces.RGBSpace` is a shortcut for RGB spaces: give it a ``matrix`` and per-channel
``decode``/``encode``. ``device_domain`` declares the valid range per channel and ``circular_device_channels`` marks
hue channels.

``channel_names`` names the channels (``("h", "s", "v")`` for ``hsv``). Subclasses set it as a class attribute, or pass
``channel_names=`` to the constructor; names must be unique ignoring case and match ``n_channels``. Without it they
follow the ICC data color space (``r, g, b``; ``gray``; ``c, m, y, k``; ``ch1`` to ``chN``). An ``nCLR`` space
with custom names is saved with a ``clrt`` colorant table, and :attr:`lcms2.Profile.channel_names` reads it back.

Hue is in degrees (0 to 360) in ``hsv``, ``hwb``, ``lch`` and ``oklch``, not a 0 to 1 fraction or a number of turns:

.. code-block:: python

   >>> lcms2.spaces.hsv.transform([120.0, 1.0, 1.0], lcms2.spaces.srgb).round(3)    # pure green
   array([0., 1., 0.])

A profile made from a color space takes the same real device values: ``lcms2.Profile(hsv).transform(...)``
expects hue in degrees. The space's ``device_domain`` is stored in the profile (a ``crsD`` tag) and
:meth:`lcms2.Profile.transform` and :class:`lcms2.Transform` apply it, so you never rescale to 0..1 yourself.
