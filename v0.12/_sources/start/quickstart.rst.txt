Quickstart
==========

Convert an image
----------------

.. code-block:: python

   from PIL import Image
   import lcms2

   img = Image.open("photo.jpg")                      # sRGB; NumPy arrays work the same

   p3 = lcms2.convert(img, "sRGB", "Display P3")      # (H, W, 3) uint8 array
   Image.fromarray(p3).save("photo-p3.jpg")

There are no format strings: the input dtype (``uint8``, ``uint16``, ``float16``, ``float32``, ``float64``) and the
last axis (channels, plus one optional alpha channel) decide the pixel format. The output keeps the input
dtype, except that integer data converted to Lab or XYZ comes back as ``float64``. Ask for another with
``out_dtype=``. See :doc:`../explanation/formats`.

Profiles
--------

.. code-block:: python

   srgb = lcms2.Profile("sRGB")                  # built-in name, case-insensitive
   cmyk = lcms2.Profile("press.icc")             # file, or lcms2.Profile.load("press.icc")
   lcms2.Profile.names()                         # the 26 built-in names; Profile.get(name) builds one

``press.icc`` stands for your printer's profile; the built-in ``lcms2.Profile("Coated CMYK")`` works without a file.

``Profile.transform`` converts from that profile to another:

.. code-block:: python

   lab = srgb.transform(img, "Lab")              # float64 L*a*b* (D50)

Reuse a transform
-----------------

``lcms2.convert`` caches recent transforms. For explicit control, create a ``Transform`` once and call it. The
default rendering intent is relative colorimetric; pass ``intent="perceptual"`` for photos going to a printer.

.. code-block:: python

   to_print = lcms2.Transform(srgb, cmyk, intent="perceptual", bpc=True)
   ink = to_print(img)                           # (H, W, 4) uint8

Pixels, lists and single colors
-------------------------------

.. code-block:: python

   >>> lcms2.convert([255, 0, 0], "sRGB", "Lab", intent="relative").round(2)
   array([54.29, 80.81, 69.89])
   >>> lcms2.convert([1.0, 0.0, 0.0], "sRGB", "oklab").round(4)
   array([0.6279, 0.2249, 0.1258])

Python lists of integers are read as 8-bit (16-bit when a value exceeds 255); lists with floats as ``float64``.

Next
----

- :doc:`../guides/profiles`: open, inspect, edit and create profiles
- :doc:`../guides/transforms`: intents, proofing, chains
- :doc:`../guides/spaces`: OKLab, HSV, PQ and friends
- :doc:`../guides/colormaps`: colormaps
- :doc:`../guides/icc-authoring`: turn your own color math into an ICC profile
- :doc:`../guides/colorimetry`: color differences, CIECAM02, white points

For a step-by-step course, follow the :doc:`tutorial <../tutorial/index>`.
