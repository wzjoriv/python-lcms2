Coming from LittleCMS
=====================

python-lcms2 bundles LittleCMS 2 and calls it for profiles, transforms and color math. The API is shaped
for NumPy rather than mirroring the C functions one to one: pixel formats come from the array's dtype and
shape, profiles and intents can be given by name, and most functions take whole arrays. This page maps the
C calls you know to their python-lcms2 equivalents.

Profiles
--------

See also: :doc:`../guides/profiles` and :doc:`../guides/icc-authoring`.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - LittleCMS
     - python-lcms2
   * - ``cmsOpenProfileFromFile``, ``cmsOpenProfileFromMem``
     - :meth:`Profile.load(path) <lcms2.Profile.load>` or ``Profile(path)``;
       :meth:`Profile.from_bytes <lcms2.Profile.from_bytes>`
   * - ``cmsCreate_sRGBProfile``, ``cmsCreateLab4Profile``, ``cmsCreateXYZProfile``
     - ``Profile("sRGB")``, :meth:`Profile.lab <lcms2.Profile.lab>`, :meth:`Profile.xyz <lcms2.Profile.xyz>`,
       or any of the built-in names in :meth:`Profile.names <lcms2.Profile.names>`
   * - ``cmsCreate_OkLabProfile``
     - ``lcms2.spaces.oklab.to_icc_profile(path, version=5)``, built from the same NumPy maths as
       ``convert(..., "oklab")``
   * - ``cmsCreateRGBProfile``, ``cmsCreateGrayProfile``
     - :meth:`Profile.rgb <lcms2.Profile.rgb>`, :meth:`Profile.gray <lcms2.Profile.gray>`
   * - ``cmsCreateLinearizationDeviceLink``
     - :meth:`Profile.linearization <lcms2.Profile.linearization>`
   * - ``cmsCreateInkLimitingDeviceLink``
     - :meth:`Profile.ink_limiting <lcms2.Profile.ink_limiting>`
   * - ``cmsCreateBCHSWabstractProfile``
     - :meth:`Profile.abstract <lcms2.Profile.abstract>`
   * - ``cmsCreateDeviceLinkFromCubeFile``
     - ``Profile("look.cube")`` or :meth:`Profile.from_cube <lcms2.Profile.from_cube>` (with the channel order
       corrected)
   * - ``cmsSaveProfileToFile``, ``cmsSaveProfileToMem``
     - :meth:`Profile.save <lcms2.Profile.save>`, :meth:`Profile.to_bytes <lcms2.Profile.to_bytes>`
   * - ``cmsGetProfileInfo``, ``cmsGetHeader*`` / ``cmsSetHeader*``
     - :attr:`~lcms2.Profile.description`, :attr:`~lcms2.Profile.copyright` and the other text properties;
       :attr:`Profile.header <lcms2.Profile.header>`, :meth:`Profile.set_header <lcms2.Profile.set_header>`
   * - ``cmsMLU*`` (multi-language text)
     - :meth:`Profile.translations <lcms2.Profile.translations>`,
       :meth:`Profile.set_translations <lcms2.Profile.set_translations>`
   * - ``cmsDict*`` (metadata tag)
     - :attr:`Profile.metadata <lcms2.Profile.metadata>`, a live dictionary view
   * - ``cmsReadTag`` / ``cmsWriteTag``, ``cmsReadRawTag`` / ``cmsWriteRawTag``, ``cmsIsTag``
     - :attr:`~lcms2.Profile.tags`, typed properties such as :attr:`~lcms2.Profile.trc` and
       :attr:`~lcms2.Profile.media_white_point`; :meth:`~lcms2.Profile.read_tag_raw`,
       :meth:`~lcms2.Profile.write_tag_raw`; :meth:`~lcms2.Profile.has_tag`
   * - ``cmsGetEncodedICCversion``, ``cmsMD5computeID``
     - :attr:`Profile.version <lcms2.Profile.version>`, :meth:`Profile.compute_id <lcms2.Profile.compute_id>`
   * - ``cmsIsMatrixShaper``, ``cmsIsCLUT``, ``cmsIsIntentSupported``
     - :meth:`~lcms2.Profile.is_matrix_shaper`, :meth:`~lcms2.Profile.is_clut`,
       :meth:`~lcms2.Profile.is_intent_supported`
   * - ``cmsDetectBlackPoint``, ``cmsDetectDestinationBlackPoint``
     - :meth:`Profile.black_point <lcms2.Profile.black_point>` (``destination=True``)
   * - ``cmsDetectTAC``
     - :attr:`Profile.tac <lcms2.Profile.tac>`
   * - ``cmsDetectRGBProfileGamma``
     - :meth:`Profile.estimate_gamma <lcms2.Profile.estimate_gamma>`
   * - ``cmsNamedColorCount``, ``cmsNamedColorInfo``
     - :attr:`Profile.named_colors <lcms2.Profile.named_colors>`
   * - ``cmsGBDAlloc``, ``cmsGDBAddPoint``, ``cmsGDBCheckPoint``
     - :meth:`Profile.gamut <lcms2.Profile.gamut>`, :class:`lcms2.Gamut`, :meth:`Gamut.contains
       <lcms2.Gamut.contains>`

Transforms
----------

See also: :doc:`../guides/transforms` and :doc:`../explanation/formats`.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - LittleCMS
     - python-lcms2
   * - ``cmsCreateTransform`` + ``cmsDoTransform``
     - :func:`lcms2.convert` for one call; :class:`lcms2.Transform` and :meth:`Transform.apply
       <lcms2.Transform.apply>` to reuse it. Formats such as ``TYPE_RGB_8`` come from the array's dtype and
       shape, and strides, alpha and ``out=`` buffers are handled
   * - ``cmsChangeBuffersFormat``
     - Not needed: one :class:`~lcms2.Transform` accepts any supported dtype and caches each format
   * - ``cmsCreateMultiprofileTransform``, ``cmsCreateExtendedTransform``
     - ``Transform(a, b, c, ...)`` with an intent and black-point compensation per step
   * - ``cmsCreateProofingTransform``, ``cmsSetAlarmCodes``
     - ``Transform(..., proof=printer, gamut_check=True, alarm=...)``
   * - ``cmsFLAGS_*``
     - :class:`lcms2.Flag` and keyword arguments such as ``bpc=``, ``optimize=`` and ``precision=``
   * - ``cmsTransform2DeviceLink``
     - :meth:`Transform.to_device_link <lcms2.Transform.to_device_link>`, or :meth:`Transform.to_cube
       <lcms2.Transform.to_cube>` for a ``.cube`` file
   * - ``cmsSetAdaptationState``
     - :func:`lcms2.set_adaptation_state`, or a per-profile ``adaptation=[...]`` list on a :class:`~lcms2.Transform`
   * - ``cmsGetEncodedCMMversion``
     - :func:`lcms2.get_version`

Curves and color math
---------------------

See also: :doc:`../guides/colorimetry`, and :doc:`../guides/cgats` for measurement files.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - LittleCMS
     - python-lcms2
   * - ``cmsBuildGamma``, ``cmsBuildParametricToneCurve``, ``cmsBuildTabulatedToneCurve*``
     - :meth:`ToneCurve.gamma <lcms2.ToneCurve.gamma>`, :meth:`ToneCurve.parametric
       <lcms2.ToneCurve.parametric>`, :meth:`ToneCurve.tabulated <lcms2.ToneCurve.tabulated>`
   * - ``cmsBuildSegmentedToneCurve``
     - :meth:`ToneCurve.segmented <lcms2.ToneCurve.segmented>` with :class:`lcms2.CurveSegment`
   * - ``cmsEvalToneCurveFloat``, ``cmsReverseToneCurve``, ``cmsJoinToneCurve``, ``cmsSmoothToneCurve``
     - Call the curve on an array; :meth:`~lcms2.ToneCurve.inverse`, :meth:`~lcms2.ToneCurve.join`,
       :meth:`~lcms2.ToneCurve.smooth`
   * - ``cmsDeltaE``, ``cmsCIE94DeltaE``, ``cmsCIE2000DeltaE``, ``cmsCMCdeltaE``, ``cmsBFDdeltaE``
     - :func:`lcms2.delta_e` with ``method="76"``, ``"94"``, ``"2000"``, ``"cmc"`` or ``"bfd"``, on whole arrays
   * - ``cmsXYZ2Lab``, ``cmsLab2XYZ``, ``cmsLab2LCh``, ``cmsXYZ2xyY`` and their inverses
     - :mod:`lcms2.colorimetry` (``xyz_to_lab``, ``lab_to_xyz``, ``lab_to_lch``, ``xyz_to_xyy``, ...)
   * - ``cmsAdaptToIlluminant``
     - :func:`lcms2.colorimetry.adapt` on arrays; :func:`~lcms2.colorimetry.adaptation_matrix` for the matrix
   * - ``cmsWhitePointFromTemp``, ``cmsTempFromWhitePoint``
     - :func:`~lcms2.colorimetry.white_point_from_temperature`,
       :func:`~lcms2.colorimetry.temperature_from_white_point`
   * - ``cmsCIECAM02Init``, ``cmsCIECAM02Forward``, ``cmsCIECAM02Reverse``
     - :class:`lcms2.CIECAM02` and its ``forward`` / ``reverse`` methods
   * - ``cmsIT8*`` (CGATS measurement files)
     - :class:`lcms2.CGATS`

Not exposed
-----------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - LittleCMS
     - Why
   * - ``cmsPlugin`` and the plugin API
     - Plugins are compiled C code; there is no Python-level equivalent to offer.
   * - ``cmsGetPostScriptCSA``, ``cmsGetPostScriptCRD``
     - PostScript color rendering is a legacy printing path.
   * - ``cmsAllocNamedColorList`` and writing named-color profiles
     - Named colors are read (:attr:`~lcms2.Profile.named_colors`) but not written.
   * - ``cmsSliceSpace16``, ``cmsPipelineEval16``, ``cmsLinkTag``, contexts
     - Low-level helpers: NumPy grids replace space slicing, pipelines run inside transforms, and the
       library uses LittleCMS's global context (a private copy only for custom alarm colors).
