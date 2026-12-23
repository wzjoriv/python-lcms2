python-lcms2
============

Color management for NumPy. Convert images between ICC profiles and color spaces in one call, measure color
differences, build exact ICC profiles from your own NumPy color math, and make perceptually uniform colormaps,
all backed by `LittleCMS 2 <https://github.com/mm2/Little-CMS>`_.

.. code-block:: bash

   pip install python-lcms2

Wheels for Windows, Linux (glibc and musl) and macOS on Python 3.10 and later, including free-threaded 3.14t and
3.15t, PyPy 3.11 and Pyodide 314+. NumPy 2.0+ is the only dependency.

.. code-block:: python

   import numpy as np
   import lcms2

   img = np.zeros((480, 640, 3), np.uint8)               # any (H, W, 3) uint8 image, e.g. from Pillow

   p3  = lcms2.convert(img, "sRGB", "Display P3")        # uint8 in, uint8 out
   lab = lcms2.Profile("sRGB").transform(img, "Lab")     # float64 L*a*b*

   red = lcms2.convert([255, 0, 0], "sRGB", "Lab", intent="relative")
   # array([54.29, 80.81, 69.89])
   lcms2.delta_e(red, lcms2.convert([250, 10, 5], "sRGB", "Lab", intent="relative"))
   # 0.96  (CIEDE2000, vectorized)

   lcms2.spaces.oklab.to_icc_profile("oklab.icc", version=5)   # an exact ICC profile of OKLab

.. image:: /_static/examples/readme_colormap.png
   :alt: A heatmap in a built-in colormap and its deuteranopia preview
   :width: 560px
   :align: center

What you get:

- **One-call conversion**: pixel formats come from the array's dtype and shape; alpha is carried through.
- **Profiles**: 26 built-ins (sRGB, Display P3, Adobe RGB, Rec.2020, CMYK presses, ...), ICC files and bytes; read
  and edit header, text (several languages), tags and metadata; test colors against a gamut.
- **Transforms**: rendering intents, black-point compensation, soft proofing with gamut check, chains, device links,
  ``.cube`` 3D LUTs.
- **Color spaces**: OKLab, OKLCh, HSV, Rec.2100 PQ/HLG, ... as NumPy functions, mixed freely with ICC profiles.
- **ICC authoring**: turn your own NumPy ``to_xyz``/``from_xyz`` into an ICC v4 profile, exact where ICC can express
  the space; ``to_icc_profile(version=5)`` for the rest.
- **Colorimetry**: ΔE 76/94/2000/CMC/BFD, CIECAM02, white points and color temperature.
- **Colormaps**: perceptually uniform, gamut-mapped, with color-vision-deficiency previews and matplotlib export.
- **Measurement data**: read and write CGATS / IT8 files.

New here? Start with :doc:`start/installation` and :doc:`start/quickstart`, then the :doc:`tutorial <tutorial/index>`.

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - You want to...
     - Read
   * - Install and convert a first image
     - :doc:`start/quickstart`
   * - Learn step by step in short lessons
     - :doc:`Tutorial <tutorial/index>`
   * - Open, inspect, edit and create ICC profiles
     - :doc:`guides/profiles`
   * - Control intents, proofing, chains and device links
     - :doc:`guides/transforms`
   * - Apply or export a ``.cube`` LUT
     - :doc:`guides/transforms`
   * - Test colors against a gamut, read profile metadata
     - :doc:`guides/profiles`
   * - Mix ICC profiles with OKLab, HSV, PQ...
     - :doc:`guides/spaces`
   * - Turn your own NumPy color math into an ICC profile
     - :doc:`guides/icc-authoring`
   * - Measure color differences, CIECAM02, white points
     - :doc:`guides/colorimetry`
   * - Build and edit tone curves
     - :ref:`tone-curves`
   * - Build perceptually uniform colormaps
     - :doc:`guides/colormaps`
   * - Read and write measurement (CGATS / IT8) files
     - :doc:`guides/cgats`
   * - Know how dtypes and shapes become pixel formats
     - :doc:`explanation/formats`
   * - Upgrade code from before 0.9
     - :doc:`reference/migrating-0.9`
   * - Map LittleCMS C calls to Python
     - :doc:`reference/coming-from-littlecms`

Links: `PyPI <https://pypi.org/project/python-lcms2/>`_ ·
`Source <https://github.com/wzjoriv/python-lcms2>`_ ·
`Issues <https://github.com/wzjoriv/python-lcms2/issues>`_ ·
`Releases <https://github.com/wzjoriv/python-lcms2/releases>`_

.. toctree::
   :hidden:
   :caption: Start

   start/installation
   start/quickstart
   start/tutorial

.. toctree::
   :hidden:
   :caption: Tutorial
   :maxdepth: 2
   :glob:

   tutorial/index
   tutorial/*/index

.. toctree::
   :hidden:
   :caption: Guides

   guides/profiles
   guides/transforms
   guides/spaces
   guides/icc-authoring
   guides/colorimetry
   guides/colormaps
   guides/cgats

.. toctree::
   :hidden:
   :caption: Development

   explanation/formats
   explanation/architecture
   reference/migrating-0.9
   reference/coming-from-littlecms
   reference/api

.. toctree::
   :hidden:
   :caption: Project

   contributing
