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

The colour space base class and the colormap class are also importable from the top level:
:class:`lcms2.ColorSpace` is :class:`lcms2.spaces.ColorSpace` and :class:`lcms2.Colormap` is
:class:`lcms2.colormap.Colormap`.

Modules
-------

.. autosummary::
   :toctree: generated
   :recursive:

   colorimetry
   spaces
   icc
   colormap
