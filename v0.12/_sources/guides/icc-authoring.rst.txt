ICC authoring
=============

``lcms2.Profile(space)`` turns any :class:`~lcms2.ColorSpace` into an ICC profile that other color
management systems (Photoshop, browsers, OS color pipelines) can use.
The spaces themselves are covered in :doc:`spaces`; tutorial lessons:
:doc:`../tutorial/04_icc_authoring/01_custom_spaces/index` and :doc:`../tutorial/04_icc_authoring/02_print_cmyk/index`.

How it works
------------

The space's ``to_xyz`` / ``from_xyz`` are run once on a tracing array that records every NumPy operation. The
recorded graph is then matched against ICC building blocks, in order of exactness:

1. **matrix/TRC**: a 3x3 matrix with per-channel curves (classic RGB display profiles);
2. **gray TRC**: one curve;
3. **LUT** (``mAB``/``mBA``): curves, matrix and CLUT stages in exact composition;
4. **v5 multiProcessElement / calculator** (``version=5``): exact formulas for spaces like OKLab that no v2/v4 element can express;
5. **CLUT fallback**: a sampled grid, used when nothing exact fits.

The result is verified by evaluating the written profile against your functions.

.. code-block:: python

   result = lcms2.spaces.oklab.to_icc_profile(version=5)
   result.method, result.exact          # ('exact_mpet', True)
   result.notes                         # how the profile was built, and why
   result.data                          # the profile bytes (also bytes(result))
   result.sampled_error                 # measured error of sampled tables, None when exact

``to_icc_profile`` returns an :class:`~lcms2.icc.ICCWriteResult`. ``result.exact`` is True for the ``exact_*``
methods.

With the default ``version=4``, OKLab's XYZ goes beyond the 0 to 1.99997 range that v2 and v4 can store, so the
writer emits ``clipped_lut`` tables and issues an :class:`lcms2.ICCWriteWarning` (``strict=True`` raises
instead). ``version=5`` keeps the full range.

Writing traceable functions
---------------------------

Tracing never patches NumPy: the tracing array records the NumPy functions, ufuncs and operators applied
to it, so other threads are unaffected. ``ColorSpace`` already passes ``float64`` arrays to ``to_xyz`` and
``from_xyz``, so they need no conversion of their own. Anything that turns the input into a plain array
stops the trace: ``np.asarray(x)``, ``np.array(x)``, ``np.vectorize``, ``float(x)``, Python ``if`` on
array values, iteration, or calls into other libraries. Helpers that must accept lists as well can use
:func:`lcms2.colorimetry.as_float_array`, which passes the tracing array through.

When a function cannot be traced, the writer still finds per-channel curves and matrices by probing the
function numerically (those profiles stay exact); anything else becomes denser sampled tables. Sampled
tables written because of a tracing failure issue an :class:`lcms2.ICCWriteWarning` naming the operation,
and ``result.sampled_error`` and ``notes`` give their measured XYZ error. Pass ``strict=True`` to get an
``ICCWriteError`` instead whenever no exact representation is found.

.. note::

   Spaces with a circular hue channel (HSV, HWB, LCh, OKLCh) are sampled into a CLUT in v2 and v4
   (``version=5`` writes them exactly as calculator elements). ICC interpolation is linear and does not
   wrap hue, so colors whose hue lies between the last grid point and 360° are interpolated through the
   whole hue range. For LCh-like spaces (LCh, OKLCh) the PCS-to-device table is sampled on a CIELab grid
   that puts the hue seam between grid nodes and crowds nodes near the neutral axis, which keeps that
   error small; v2 profiles of these spaces use a Lab PCS for this. HSV-like spaces still show it near
   hue 0/360. Converting with the
   space itself (``lcms2.convert(x, "sRGB", "oklch")``) is exact, and so is a transform into
   ``space.profile``, which finishes with the space's own math.

Sampled grids are accurate to about 1 to 2 dE2000 for HSV and HWB, and under 1.5 for LCh and OKLCh, at the default 33
points per axis (measured on sRGB colors). ``to_icc_profile(grid_size=65)`` roughly halves that, at about 7 MB per
profile (about 3.3 MB with ``version=2``). Profiles that only convert one way (no ``from_xyz``) are written as input
profiles with an A2B0 table only.

Device values
-------------

The profile is written for the space's own ranges: ``device_domain`` (for example 0 to 360 for a hue channel)
is mapped onto the 0 to 1 range ICC stores and recorded in a ``crsD`` tag, with hue channels flagged in a ``crsC``
tag. ``Profile.transform`` and ``Transform`` read ``crsD`` and scale for you, so a profile generated from a
space takes and returns real device values.

The tables cover exactly ``device_domain`` and clamp values outside it. A space whose device values can be
negative or above 1 (an extended-range RGB, say) must declare a wider range, for example
``device_domain = (-0.5, 1.5)``, or those values are clipped in the profile.

Versions
--------

``version=4`` (default) writes v4.4; ``version=2`` writes v2.4 for older software. ``version=5`` allows exact
multiProcessElement and calculator elements (``exact_mpet``, ``exact_calc``) and any XYZ range. LittleCMS reads v2
and v4; v5 profiles are read by :class:`lcms2.icc.ICCSpace`.

``ICCWriteResult.method`` is one of ``exact_matrix_trc``, ``exact_gray_trc``, ``exact_lut``, ``exact_mpet``,
``exact_calc``, ``clipped_lut``, ``clut_fallback``, ``output_clut`` or ``verbatim_tags``.

Reading back without LittleCMS
------------------------------

:class:`lcms2.icc.ICCSpace` evaluates ICC profiles (v2, v4, v5) in pure NumPy, which is useful for checking a
profile or for v5 elements LittleCMS does not implement.
