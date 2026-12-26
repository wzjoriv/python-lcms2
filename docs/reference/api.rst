API reference
=============

.. currentmodule:: lcms2

Core
----

.. autosummary::
   :toctree: generated
   :nosignatures:

   Profile
   Transform
   convert
   Intent
   Flag
   CMSError
   UnknownNameError
   ToneCurve
   CurveSegment
   Gamut
   CGATS
   parse_color
   parse_colors
   to_hex
   get_version
   supported_intents
   set_adaptation_state
   set_threads
   get_threads
   clear_cache
   DeviceClass
   ColorSpaceSignature

The color space base class and the colormap class are also importable from the top level:
:class:`lcms2.ColorSpace` is :class:`lcms2.spaces.ColorSpace` and :class:`lcms2.Colormap` is
:class:`lcms2.colormap.Colormap`.

Constants
---------

.. py:data:: FORMATS
   :type: dict

   LittleCMS pixel format names (``"RGB_8"``, ...) and their format words.

.. py:data:: WHITE_POINTS
   :type: dict

   Standard illuminants keyed by observer (2 or 10 degrees), then by name (``"D65"``): ``xyY``, ``CCT`` and
   ``description``.

.. py:data:: RGB_SPACES
   :type: dict

   RGB working spaces by name: ``white_point``, ``primaries`` and ``curve``.

Modules
-------

.. autosummary::
   :toctree: generated
   :recursive:

   colorimetry
   spaces
   icc
   colormap
