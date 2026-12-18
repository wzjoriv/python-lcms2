Tutorial
========

The :doc:`course <../tutorial/index>` teaches python-lcms2 in ten short lessons: converting colors, profiles,
images and proofing, color spaces and colorimetry, writing your own ICC profiles, and colormaps.

**Start here:** :doc:`../tutorial/01_basics/01_conversions/index`.

Every lesson is a folder in the repository's `tutorial/ <https://github.com/wzjoriv/python-lcms2/tree/main/tutorial>`_
with a script and a notebook of the same name; the pages in the Tutorial section show each step with its
output. To run one, clone the repository and run the script from its folder, for example
``cd tutorial/01_basics/01_conversions && python conversions.py``. The lessons use ``matplotlib`` and ``pillow``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Chapter
     - You will learn
   * - :doc:`../tutorial/01_basics/index`
     - one-line conversions, built-in and custom profiles
   * - :doc:`../tutorial/02_images/index`
     - transforms on images, dtypes and alpha, intents, soft proofing and gamut checks
   * - :doc:`../tutorial/03_color_spaces/index`
     - OKLab, HSV, PQ and other spaces, color differences, white points, CIECAM02
   * - :doc:`../tutorial/04_icc_authoring/index`
     - custom spaces as ICC profiles, tone curves, device links and ink limits
   * - :doc:`../tutorial/05_colormaps/index`
     - perceptually uniform colormaps and color-vision checks
