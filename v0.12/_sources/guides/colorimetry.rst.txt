Colorimetry
===========

All functions are vectorized over ``(..., 3)`` arrays and broadcast between operands.
Tutorial lesson: :doc:`../tutorial/03_color_science/02_colorimetry/index`.

Color differences
-----------------

.. code-block:: python

   >>> round(float(lcms2.delta_e([50, 2.6772, -79.7751], [50, 0, -82.7485])), 4)    # CIEDE2000
   2.0425
   >>> import numpy as np
   >>> lab1 = np.array([[50, 2.6772, -79.7751], [60, 10, 10]])
   >>> lab2 = np.array([[50, 0, -82.7485], [61, 11, 9]])
   >>> lcms2.delta_e(lab1, lab2).round(4)                                 # method="2000" by default
   array([2.0425, 1.637 ])
   >>> lcms2.delta_e(lab1, lab2, method="76").round(4)                    # Euclidean
   array([4.0011, 1.7321])
   >>> lcms2.delta_e(lab1, lab2, method="94").round(4)
   array([1.4083, 1.5462])
   >>> lcms2.delta_e(lab1, lab2, method="cmc", l=2, c=1).round(4)
   array([1.7387, 2.3197])
   >>> lcms2.delta_e(lab1, lab2, method="bfd").round(4)
   array([1.2195, 2.4407])
   >>> lcms2.delta_e(lab1, lab2, Kl=2).round(4)                           # CIEDE2000 weights
   array([2.0425, 1.4518])

CIECAM02
--------

.. code-block:: python

   cam = lcms2.CIECAM02(white_point="D65", adapting_luminance=64, background=20, surround="average")
   jch = cam.forward(xyz)       # lightness J, chroma C, hue h
   xyz = cam.reverse(jch)

``white_point`` is an illuminant name or the XYZ of the white with ``Y = 1``. ``degree`` is the degree of adaptation in 0..1; the default
``"auto"`` computes it from the adapting luminance and the surround.

Conversions and white points
----------------------------

:mod:`lcms2.colorimetry` has ``xyz_to_lab``, ``lab_to_xyz``, ``lab_to_lch``, ``lch_to_lab``, ``xyz_to_xyy``,
``xyy_to_xyz``, ``adapt(xyz, src_white_point, dst_white_point, method="bradford")``, the ``D50``/``D65``
constants, and ``white_point_from_temperature`` / ``temperature_from_white_point``.

Every argument that takes one white point is called ``white_point``; a pair is ``src_white_point`` and
``dst_white_point``. Each accepts an illuminant name from ``lcms2.WHITE_POINTS[2]`` (or ``[10]``;
:data:`~lcms2.WHITE_POINTS` is keyed by observer), such as ``"D65"`` or ``"A"`` (case-insensitive), or numbers, and
the numbers keep their meaning per function:

.. list-table::
   :header-rows: 1

   * - Function
     - Numeric form
   * - ``xyz_to_lab``, ``lab_to_xyz``, ``adapt``, ``adaptation_matrix``, ``CIECAM02``,
       ``GraySpace``, ``LogGraySpace``
     - XYZ with ``Y = 1``
   * - ``Profile("Lab", white_point=...)``, ``Profile.rgb``, ``Profile.gray``
     - xyY or ``(x, y)``; a single number is a daylight temperature in kelvin

For the XYZ functions ``"D50"`` and ``"D65"`` give the ``D50``/``D65`` constants (the ICC and sRGB values);
other names give the 2° CIE chromaticity with ``Y = 1``.

.. code-block:: python

   >>> from lcms2.colorimetry import adapt, xyz_to_lab, D65
   >>> adapt(D65, "D65", "D50").round(4)
   array([0.9642, 1.    , 0.8249])
   >>> xyz_to_lab(D65, white_point="D65").round(6) + 0.0
   array([100.,   0.,   0.])

.. code-block:: python

   >>> from lcms2.colorimetry import temperature_from_white_point, D65_xyY
   >>> round(float(temperature_from_white_point(D65_xyY)))
   6504
   >>> from lcms2.colorimetry import D65
   >>> round(float(temperature_from_white_point(D65, space="XYZ")))   # an XYZ white
   6502

.. _tone-curves:

Tone curves
-----------

Tutorial lesson: :doc:`../tutorial/01_basics/03_tone_curves/index`.

:class:`lcms2.ToneCurve` wraps LittleCMS curves: ``ToneCurve.gamma(2.2)``, ``ToneCurve.parametric(type, params)`` (the number of parameters depends on the type; ``ToneCurve.parametric(1, [2.2])`` is a pure gamma),
``ToneCurve.tabulated(values)``, ``ToneCurve.srgb()``. Call a curve on an array to evaluate it; ``inverse()``,
``estimate_gamma()``, ``is_monotonic``, ``table``.

``ToneCurve.segmented(segments)`` joins pieces, each a :class:`lcms2.CurveSegment` covering ``start < x <= end``:
parametric (``type``, ``params``) or sampled (``samples`` evenly spaced over the piece). ``curve.segments``
reads them back, and a gamma or parametric curve is one open segment.

.. code-block:: python

   >>> import math
   >>> from lcms2 import CurveSegment, ToneCurve
   >>> toe_and_power = ToneCurve.segmented([
   ...     CurveSegment(-math.inf, 0.04045, type=6, params=[1.0, 1 / 12.92, 0.0, 0.0]),
   ...     CurveSegment(0.04045, math.inf, type=6, params=[2.4, 1 / 1.055, 0.055 / 1.055, 0.0]),
   ... ])                                                # the sRGB curve, piece by piece
   >>> [s.type for s in toe_and_power.segments]
   [6, 6]
