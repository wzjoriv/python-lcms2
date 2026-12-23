Transforms
==========

``lcms2.convert(data, src, dst, **options)`` is the one-call form; :class:`lcms2.Transform` is the reusable one.
Both take the same options.
Tutorial lessons: :doc:`../tutorial/02_images/01_transforms/index` and
:doc:`../tutorial/02_images/03_device_links/index`.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Option
     - Meaning
   * - ``intent``
     - ``"relative"`` (default; in-gamut colors are kept exactly), ``"perceptual"`` (compresses the gamut, for photos through printer profiles), ``"saturation"``, ``"absolute"``, the K-preserving intents (CMYK to CMYK only: ``"preserve_k_only_perceptual"``, ``"preserve_k_only_relative_colorimetric"``, ``"preserve_k_only_saturation"`` and the ``preserve_k_plane_*`` forms), or :class:`lcms2.Intent`. To keep black text in black ink from RGB, use ``preserve_black=``.
   * - ``bpc``
     - Black-point compensation.
   * - ``proof``, ``proof_intent``, ``gamut_check``
     - Soft proofing (see :doc:`../tutorial/02_images/02_proofing/index`) through a third profile: colors outside its gamut are clipped (RGB matrix profiles too), so the result previews what the proof device can show; ``gamut_check=True`` paints out-of-gamut pixels with the ``alarm`` color instead (magenta by default for RGB and CMYK output).
   * - ``normalized``
     - Float ink (CMYK, CMY, nCLR) in 0..1 instead of the ICC convention of 0..100.
   * - ``preserve_black``
     - RGB or gray to CMYK. ``True`` prints pure black (all channels 0) in black ink alone, ``0/0/0/100``, instead of rich black; ``"gray"`` does so for every neutral (R = G = B), with the K that matches its lightness.
   * - ``optimize``
     - ``False`` disables LittleCMS optimization (slower, sometimes more exact).
   * - ``precision``
     - ``"auto"``, ``"high"`` or ``"low"`` precalculation.
   * - ``flags``
     - Any :class:`lcms2.Flag` combination, e.g. ``"NOWHITEONWHITEFIXUP|GUESSDEVICECLASS"``.
   * - ``out_dtype``, ``out``
     - Output dtype, or a preallocated output array.

.. code-block:: python

   proof = lcms2.Transform(
       "sRGB", "sRGB", proof=lcms2.Profile("press.icc"), gamut_check=True, alarm=(0, 1, 0)
   )
   preview = proof(img)

Choosing an intent
------------------

Use ``"perceptual"`` for photos going to a smaller gamut, print included: the perceptual CMYK tables are
gamut-mapped per color and keep chroma. Use ``"relative"`` for proofs and logos that fit the destination gamut.
Use ``"absolute"`` to simulate paper white, and ``"saturation"`` for charts and graphics.

Chains
------

A list of profiles makes one multi-profile transform. Profiles in the middle must be abstract profiles
(``Profile.abstract``); an RGB display profile there fails with "Wrong output color space". A device link
(``Profile.linearization``, ``Profile.ink_limiting``, a ``.cube`` LUT) can start a chain, its output going
into the next profile as device values. Per-profile ``intent``, ``bpc`` and
``adaptation`` lists need one value per profile and build an extended transform.

.. code-block:: python

   t = lcms2.Transform(["sRGB", lcms2.Profile.abstract(contrast=1.2), "press.icc"])
   t = lcms2.Transform(["sRGB", lcms2.Profile.abstract(contrast=1.2), "press.icc"],
                       intent=["perceptual", "relative", "relative"], bpc=[True, False, True])

Device links
------------

.. code-block:: python

   link = t.to_device_link()        # a Profile; save and use it in any CMS
   lcms2.Transform(link)(img)       # a device link alone is a complete transform

Transforms through a device link keep its white (``NOWHITEONWHITEFIXUP`` is added), so a look that tints
white is applied as written.

3D LUTs (.cube)
~~~~~~~~~~~~~~~

Color grading "looks" from video and photo tools come as ``.cube`` files. ``Profile("look.cube")`` (or
``Profile.from_cube(path_or_bytes)``) reads one as an RGB device link, so applying it is one call, and it
can be followed by a conversion or saved as ICC:

.. code-block:: python

   graded = lcms2.Transform("look.cube")(img)                         # uint8, uint16 or float RGB
   on_p3 = lcms2.Transform(["look.cube", "sRGB", "Display P3"])(img)  # look graded in sRGB, shown on P3
   lcms2.Profile("look.cube").save("look.icc")

``LUT_3D_SIZE`` up to 65, ``LUT_1D_SIZE`` shapers, ``DOMAIN_MIN``/``DOMAIN_MAX`` and ``TITLE`` (which becomes
the description) are read; the grid is stored with 16-bit precision and outputs outside 0..1 are clipped.
The other way, ``Transform.to_cube(path, size=33)`` samples any RGB to RGB transform into a ``.cube`` file
(or returns the text without a path):

.. code-block:: python

   lcms2.Transform("Display P3", "sRGB", intent="perceptual").to_cube("p3-to-srgb.cube", size=33)

Explicit formats
----------------

When you need a specific LittleCMS pixel layout (planar, swapped bytes, premultiplied alpha, ...) pass format
names; see ``lcms2.FORMATS`` for all 178:

.. code-block:: python

   t = lcms2.Transform("sRGB", "RGB_8", "ProPhoto RGB", "RGB_16")

Threads
-------

The GIL is released while pixels are converted and transforms keep no per-call state, so one ``Transform`` can
be called from several threads at once.

Large inputs are also split for you: a transform, ``lcms2.delta_e`` or a colormap lookup over 262,144
pixels or more runs in parallel chunks on a shared pool of ``min(os.cpu_count(), 16)`` threads. The result
is identical to a single-threaded run; on a 20-core machine a 4-megapixel float64 sRGB → Display P3 conversion drops from about
730 ms to 110 ms. Use ``lcms2.set_threads(1)`` when you already parallelise at a higher level, and
``lcms2.get_threads()`` to read the setting.

Free-threaded CPython (3.14t and 3.15t) is supported and the module does not re-enable the GIL. Reading a ``Profile``
from many threads is fine; don't modify one (headers, tags) while another thread uses it.
