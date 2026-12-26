Profiles
========

A :class:`lcms2.Profile` wraps one ICC profile.
Tutorial lesson: :doc:`../tutorial/01_basics/02_profiles/index`.

Getting one
-----------

.. code-block:: python

   import lcms2

   lcms2.Profile("sRGB")                     # built-in; also "Display P3", "Adobe RGB (1998)", "Coated CMYK", "Lab", ...
   lcms2.Profile("display p3")               # names ignore case, spaces, "-" and "_", with common aliases
   lcms2.Profile.get("Display P3")           # a built-in only; Profile.names() lists them
   lcms2.Profile("press.icc")                # a file path, or Profile.load("press.icc")
   lcms2.Profile("look.cube")                # a .cube 3D LUT as an RGB device link, see Transforms
   lcms2.Profile.from_bytes(data)            # e.g. an ICC profile embedded in a PNG/JPEG/TIFF
   lcms2.spaces.oklab.profile                # an analytic color space as a profile (cached), see the ICC authoring guide

``lcms2.Profile(space)`` (or ``Profile.from_space(space, strict=False)``) builds a fresh one. For a space that
cannot be written exactly at the default ICC version (OKLab, for one) it issues an ``ICCWriteWarning``;
``space.to_icc_profile(version=5)`` writes it exactly, see :doc:`icc-authoring`.

A name that is neither a built-in profile nor a file raises :class:`~lcms2.UnknownNameError` (also a
``FileNotFoundError``) suggesting close built-in names. ``lcms2.convert(x, "nope", "sRGB")`` also accepts
registered color space names, and raises :class:`~lcms2.UnknownNameError` (a ``KeyError``) listing profiles
and spaces.

Creating profiles
~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Constructor
     - Builds
   * - ``Profile.srgb()``, ``Profile.lab(white_point="D50", version=4)``, ``Profile.xyz()``
     - The LittleCMS virtual profiles.
   * - ``Profile.rgb(white_point, primaries, gamma)``
     - A matrix/TRC RGB profile; ``primaries`` is ``((xr, yr), (xg, yg), (xb, yb))`` (default Rec.709); ``gamma`` is a number, a :class:`~lcms2.ToneCurve`, a ``(type, params)`` parametric tuple, or three of those.
   * - ``Profile.gray(white_point, gamma)``
     - A gray profile.
   * - ``Profile.abstract(brightness, contrast, hue, saturation)``
     - A Lab abstract profile (photographic adjustments).
   * - ``Profile.cmyk(condition, tac=, gcr=, black_start=, black_max=, version=4, **model)``
     - A CMYK output profile of a press model, see `Printing in CMYK`_.
   * - ``Profile.ink_limiting(limit, color_space)``
     - A CMYK ink-limiting device link.
   * - ``Profile.linearization(curves, color_space)``
     - A per-channel curve device link.

White points accept an illuminant name (``"D65"``, ``"A"``, ``"F2"``, ...) or ``(x, y)`` / ``xyY``; for ``Profile.rgb``,
``Profile.gray`` and ``Profile.lab`` a bare number is a daylight temperature in kelvin (see :doc:`colorimetry`). Only
``Profile.lab`` also takes ``temperature=``.

Inspecting
----------

.. code-block:: python

   >>> p = lcms2.Profile("FOGRA39L_coated.icc")
   >>> p
   <Profile 'FOGRA39L Coated' CMYK output v2.2>
   >>> p.color_space, p.pcs, p.device_class, p.channels
   (<ColorSpaceSignature.CMYK: 'CMYK'>, <ColorSpaceSignature.LAB: 'Lab'>, <DeviceClass.OUTPUT: 'output'>, 4)

Header: ``version``, ``device_class``, ``color_space``, ``pcs``, ``rendering_intent``, ``creation_date``, ``profile_id``,
``header`` (everything at once; ``set_header(**fields)`` to change several).
Text: ``description``, ``manufacturer``, ``model``, ``copyright`` (all settable; see `Text in several
languages`_ and `Metadata`_ below).
Tags: ``tags``, ``has_tag(sig)``, ``read_tag_raw(sig)``, ``write_tag_raw(sig, data)``, plus decoded readers
``media_white_point``, ``chromatic_adaptation``, ``colorants``, ``luminance``, ``trc`` (as :class:`~lcms2.ToneCurve`).
Capabilities: ``is_matrix_shaper``, ``is_clut(intent, direction)``, ``is_intent_supported(intent)``,
``supported_intents``, ``black_point(intent)``, ``tac`` (total area coverage), ``named_colors``,
``estimate_gamma()`` (RGB profiles: the gamma of the gray axis, whatever the tags), ``gamut()`` (see `Gamut`_).

.. code-block:: python

   >>> round(lcms2.Profile.rgb(gamma=1.8).estimate_gamma(), 2)
   1.8
   >>> round(lcms2.Profile("sRGB").estimate_gamma(), 2)    # not a pure power law; best fit
   2.2

Channels
~~~~~~~~

``channel_names`` gives one name per device channel: the names in the profile's ``clrt`` colorant table, or the
conventional ones of its color space (``r, g, b``, ``c, m, y, k``, ``l, a, b``, ``gray``, ``ch1`` to ``chN``).
``colorant_table()`` returns the ``(name, pcs)`` pairs (``output=True`` reads the ``clro`` table of a device link), and
``device_domain`` the ``(lo, hi)`` range of each channel in the float values ``transform`` takes: 0 to 1, ink (CMY,
CMYK, nCLR) 0 to 100, Lab L 0 to 100 and a, b -128 to 127, XYZ 0 to 1.99997, or the ``crsD`` ranges of a generated
profile.

.. code-block:: python

   >>> lcms2.Profile("Coated CMYK").channel_names
   ('c', 'm', 'y', 'k')
   >>> lcms2.Profile("Lab").device_domain
   [(0.0, 100.0), (-128.0, 127.0), (-128.0, 127.0)]

Text in several languages
~~~~~~~~~~~~~~~~~~~~~~~~~

The text properties read and write one English text. ``translations(field)`` returns all of them, keyed
``"ll-CC"``; ``set_translations(field, mapping)`` writes several (list the default first: readers fall back
to it). Version 2 profiles hold one text per field, so only version 4 keeps the others.

.. code-block:: python

   >>> p = lcms2.Profile("sRGB")
   >>> p.set_translations("description", {"en-US": "Studio display", "de-DE": "Studiomonitor"})
   >>> p.translations()
   {'en-US': 'Studio display', 'de-DE': 'Studiomonitor'}

Metadata
~~~~~~~~

``metadata`` is the ICC ``meta`` tag, a dictionary of strings that tools use for things like a camera model
or a look name. It behaves like a ``dict`` and every change is written to the profile, so ``save()`` keeps
it; assign a mapping to replace it all, or ``{}`` to remove the tag. Localized display names are not handled.

.. code-block:: python

   >>> p.metadata["Look"] = "warm"
   >>> p.metadata.update(Camera="X100", ISO="400")
   >>> dict(lcms2.Profile.from_bytes(p.to_bytes()).metadata)
   {'Look': 'warm', 'Camera': 'X100', 'ISO': '400'}

Gamut
~~~~~

``profile.gamut()`` samples the device's colors into a :class:`lcms2.Gamut` (a LittleCMS gamut boundary
descriptor) whose ``contains(lab)`` tests any number of Lab colors at once, without the GIL. It is fast and
approximate: Lab space is cut into 16 x 16 directions around mid gray, so colors within a few delta E of the
boundary can go either way. ``lcms2.Gamut(lab)`` builds one from any measured or computed Lab colors. For the
exact answer for a printer, proof with ``gamut_check=True`` (see :doc:`transforms` and the lesson
:doc:`../tutorial/02_images/02_proofing/index`).

.. code-block:: python

   >>> srgb = lcms2.Profile("sRGB").gamut()
   >>> srgb.contains([[60, 20, 20], [60, 0, -120]])
   array([ True, False])
   >>> [60, 20, 20] in srgb
   True

Saving
------

.. code-block:: python

   p.description = "Press proof, 2026"
   p.compute_id()                 # refresh the MD5 profile ID
   p.save("proof.icc")            # or p.to_bytes()

Profiles pickle (as their bytes), so they work with ``multiprocessing``.

Embedded profiles
-----------------

Images carry their profile as bytes. Read it from Pillow, convert, and write the new profile back:

.. code-block:: python

   from PIL import Image

   img = Image.open("photo.jpg")
   src = lcms2.Profile.from_bytes(img.info["icc_profile"])
   p3 = lcms2.Profile("Display P3")
   out = Image.fromarray(lcms2.convert(img, src, p3))
   out.save("photo-p3.jpg", icc_profile=p3.to_bytes())

Printing in CMYK
----------------

``"Coated CMYK"`` and ``"Uncoated CMYK"`` are built-in output profiles generated by python-lcms2
from published ISO 12647-2 aims (paper, solid and overprint Lab, tone value increase) with a
Neugebauer ink model. They approximate a coated (FOGRA39-like, 330 % ink limit) and an uncoated
(FOGRA29-like, 300 %) offset press; they are **not** FOGRA characterization data, so use your
printer's profile when it supplies one. Both use medium GCR.

The first use builds the profile, which takes a second or two; python-lcms2 then saves it (about
1.6 MB) in the user cache folder, so later processes open it at once. :func:`lcms2.clear_cache`
removes the saved files, and ``LCMS2_NO_CACHE=1`` turns the cache off.

:meth:`Profile.cmyk <lcms2.Profile.cmyk>` builds your own, with A2B and B2A tables for the
perceptual, relative colorimetric and saturation intents:

.. code-block:: python

   press = lcms2.Profile.cmyk(tac=300, gcr=1.0, black_start=0)    # neutrals in black ink only
   press = lcms2.Profile.cmyk("Uncoated CMYK", primaries={"paper": (92, 0, 1)})
   lcms2.spaces.PrintCMYKSpace(tac=300).to_icc_profile("press.icc")

``tac`` is the total ink limit in percent; the separation keeps ``C + M + Y + K`` under it.
``gcr`` (0..1) sets how much of the gray component black ink replaces, ``black_start`` the
level where black begins and ``black_max`` the most black used. ``primaries`` takes measured
absolute D50 Lab for ``paper``, ``c``, ``m``, ``y``, ``k`` and the overprints ``my``, ``cy``,
``cm``, ``cmy``. Print conditions are rows of ``lcms2/_data/cmyk_spaces.csv``.

Text and line art in RGB usually should print in black ink alone. LittleCMS's black-preserving
intents work only from CMYK, so a transform takes ``preserve_black``:

.. code-block:: python

   import numpy as np

   t = lcms2.Transform("sRGB", "Coated CMYK", preserve_black=True)
   t(np.array([0, 0, 0], np.uint8))           # [0, 0, 0, 255]: 0/0/0/100 instead of rich black
   lcms2.Transform("sRGB", "Coated CMYK", preserve_black="gray")   # every R = G = B in K only
