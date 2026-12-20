Migrating to 0.9
================

0.9 gives the three registries, white points, rendering intents and files one spelling each. The earlier
names keep working until 1.0: they behave exactly as before and issue a :class:`DeprecationWarning` that
names the replacement. Run your tests with ``-W error::DeprecationWarning`` to find the calls to change.

Renamed
-------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Before 0.9 (deprecated)
     - 0.9
   * - ``Profile.builtins()``
     - ``Profile.names()``
   * - ``Profile.builtin(name)``
     - ``Profile.get(name)`` (``Profile(name)`` is unchanged)
   * - ``ColorSpace.list()``
     - ``ColorSpace.names()``
   * - ``lcms2.colormap.list()``
     - ``lcms2.colormap.names()`` or ``Colormap.names()``
   * - ``lcms2.colormap.get(name, cls)``
     - ``cls.get(name)``
   * - ``xyz_to_lab(xyz, white=...)``, ``lab_to_xyz(lab, white=...)``
     - ``white_point=...``
   * - ``adapt(xyz, src_white=..., dst_white=...)``, ``adaptation_matrix(src_white=..., dst_white=...)``
     - ``src_white_point=...``, ``dst_white_point=...`` (positional calls are unchanged)
   * - ``GraySpace(white=...)``, ``LogGraySpace(white=...)``
     - ``white_point=...``
   * - ``to_icc_profile(rendering_intent=...)`` on ``ColorSpace``, ``PrintCMYKSpace`` and ``ICCSpace``
     - ``to_icc_profile(intent=...)``, which also takes an :class:`~lcms2.Intent` or a name

New
---

- ``ColorSpace.get(name)`` (the same as ``lcms2.spaces.get``) and ``Colormap.names()``.
- ``Profile.load(path)``, the same file reader as ``CGATS.load`` and ``Colormap.load``. ``Profile.open``
  stays as a synonym and is not deprecated.
- ``Profile.save`` and ``CGATS.save`` return the written :class:`pathlib.Path`, as ``Colormap.save`` does.
- All three registries ignore case, spaces, ``-`` and ``_`` in names: ``"display_p3"``, ``"Display-P3"``
  and ``"display p3"`` find the same profile or space.
- White point arguments accept illuminant names (``"D65"``) everywhere; see :doc:`../guides/colorimetry`.
- Intent names accept the short aliases ``"perc"``, ``"rel"``, ``"sat"`` and ``"abs"`` besides
  ``"relative"``, ``"absolute"`` and the full names.

Errors
------

An unknown name raises :class:`lcms2.UnknownNameError`, whose message suggests close matches and points
to the ``names()`` method. It subclasses both :class:`KeyError` (raised by ``spaces.get``,
``Colormap.get`` and ``convert`` before 0.9) and :class:`ValueError` (raised by ``Profile.builtin``).
``Profile(name)`` for a string that is neither a built-in name nor a file raises a subclass that is
also a :class:`FileNotFoundError`, as before. ``lcms2.RGB_SPACES`` no longer lists the private
``"_sRGB"`` entry; ``Profile("_sRGB")`` still works.
