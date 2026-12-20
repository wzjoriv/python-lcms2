"""
`ICCSpace`: a color space read from an ICC profile.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from typing import Any

import numpy as np

from .._channels import check_channel_names, default_channel_names
from .._constants import DEFAULT_COPYRIGHT, DEFAULT_ICC_VERSION, Intent
from .._deprecation import renamed_keywords
from .._device_range import from_unit, is_ink_signature, split_domain, to_unit
from .._errors import ICCParseError
from .._types import IntentLike
from ..spaces import ColorSpace
from ._io import colorant_tags
from ._io import tagtypes as tt
from ._io.profile import ICCProfile
from ._reader import build_transform, read_circular_channels, read_device_domain
from ._versions import normalize_icc_version
from ._writer.result import ICCWriteResult

__all__ = ["ICCSpace"]


class ICCSpace(ColorSpace):
    """A color space read from an ICC profile (v2, v4 or v5).

    Parameters
    ----------
    source : str, bytes or ICCProfile
        Path to a profile, its bytes, or a parsed `ICCProfile`.

    Attributes
    ----------
    profile : ICCProfile
        The parsed profile.
    description : str or None
        The profile's description text.
    kind : str
        ``'matrix_trc'``, ``'gray_trc'`` or ``'lut'``.
    channel_names : tuple of str
        The names in the profile's ``clrt`` colorant table, or the conventional names of its data
        colour space when it has none or the table is not one unique name per channel.

    Raises
    ------
    ICCParseError
        If the profile cannot be parsed or evaluated.

    See Also
    --------
    lcms2.icc.ICCProfile : The parsed container.

    Examples
    --------
    >>> from lcms2.spaces import srgb
    >>> space = ICCSpace(srgb.to_icc_profile().data)
    >>> space.n_channels, space.kind
    (3, 'matrix_trc')
    """

    _abstract = True

    def __init__(self, source: str | bytes | ICCProfile):
        """Read a color space from a profile.

        Parameters
        ----------
        source : str, bytes or ICCProfile
            Path to a profile, its bytes, or a parsed `ICCProfile`.

        Raises
        ------
        ICCParseError
            If the profile cannot be parsed or evaluated.

        Examples
        --------
        >>> from lcms2.spaces import srgb
        >>> ICCSpace(srgb.to_icc_profile().data).n_channels
        3
        """
        self.icc = source if isinstance(source, ICCProfile) else ICCProfile.load(source)
        self.description = self._read_description()
        built = build_transform(self.icc)
        self.kind = built.kind
        to_xyz, from_xyz = built.to_xyz, built.from_xyz

        domain = read_device_domain(self.icc, built.n_channels)
        if domain is None and is_ink_signature(self.icc.header.data_colour_space):
            domain = [(0.0, 100.0)] * built.n_channels
        if domain is not None:
            lo, span = split_domain(domain)
            raw_to, raw_from = to_xyz, from_xyz

            def to_xyz(values: Any, _f: Callable = raw_to) -> np.ndarray:
                return _f(to_unit(np.asarray(values, dtype=np.float64), lo, span))

            def from_xyz(xyz: Any, _f: Callable = raw_from) -> np.ndarray:
                return from_unit(_f(xyz), lo, span)

        self.circular_device_channels = read_circular_channels(self.icc)

        header = self.icc.header
        try:
            super().__init__(
                n_channels=built.n_channels,
                to_xyz=to_xyz,
                from_xyz=from_xyz,
                name=self.description or header.data_colour_space.decode("ascii", errors="replace").strip(),
                device_domain=domain,
                channel_names=self._channel_names(built.n_channels),
            )
        except ValueError as e:
            raise ICCParseError(f"invalid device range or circular channels: {e}") from e
        self.icc_colour_space_signature = header.data_colour_space

    def _channel_names(self, n_channels: int) -> tuple[str, ...]:
        body = self.icc.get_tag(b"clrt")
        if body is not None:
            try:
                return check_channel_names(
                    [n for n, _ in colorant_tags.decode_colorant_table(body)], n_channels
                )
            except (ICCParseError, ValueError):
                pass
        return default_channel_names(self.icc.header.data_colour_space, n_channels)

    def _read_description(self) -> str | None:
        body = self.icc.get_tag(b"desc")
        if body is None:
            return None
        try:
            if body[:4] == b"mluc":
                texts = tt.decode_mluc(body)
                return next(iter(texts.values()), None)
            return tt.decode_desc_v2(body)
        except (ValueError, IndexError, struct.error):
            return None

    @renamed_keywords("ICCSpace.to_icc_profile", rendering_intent="intent")
    def to_icc_profile(
        self,
        path: str | None = None,
        *,
        version: int | tuple = DEFAULT_ICC_VERSION,
        intent: IntentLike | None = None,
        grid_size: int | None = None,
        description: str | None = None,
        copyright: str = DEFAULT_COPYRIGHT,
        force_clut: bool = False,
        strict: bool = False,
    ) -> ICCWriteResult:
        """Write this space as an ICC profile.

        At the profile's own major version (and without ``force_clut``)
        the original tags are written unchanged with ``method`` set to
        ``'verbatim_tags'``; otherwise this behaves like
        `ColorSpace.to_icc_profile`.

        Parameters
        ----------
        path : str, optional
            File to write the profile to. Defaults to None.
        version : int or tuple, optional
            ICC version, e.g. 2, 4, 5 or (4, 3). Defaults to 4.
        intent : Intent, int or str, optional
            Header rendering intent, as for :meth:`lcms2.Intent.parse`. Defaults to None, which
            keeps the profile's own (or relative colorimetric when re-authored).
        grid_size : int, optional
            CLUT grid points when re-authored. Defaults to None (automatic).
        description : str, optional
            Profile description when re-authored. Defaults to None.
        copyright : str, optional
            Copyright text when re-authored. Defaults to "No copyright, generated by python-lcms2".
        force_clut : bool, optional
            Re-author as a CLUT profile even at the original version. Defaults to False.
        strict : bool, optional
            Raise instead of falling back when the space cannot be traced exactly. Defaults to False.

        Returns
        -------
        ICCWriteResult
            The profile, how it was written and notes.

        Raises
        ------
        ICCWriteError
            If the version is invalid, or the space cannot be written.

        See Also
        --------
        lcms2.spaces.ColorSpace.to_icc_profile : The general writer.

        Examples
        --------
        >>> from lcms2.spaces import srgb
        >>> ICCSpace(srgb.to_icc_profile(version=2).data).to_icc_profile(version=2).method
        'verbatim_tags'
        """
        version = normalize_icc_version(version)
        header = self.icc.header
        if version[0] != header.version_major or force_clut:
            return super().to_icc_profile(
                path,
                version=version,
                intent=1 if intent is None else intent,
                grid_size=grid_size,
                description=description,
                copyright=copyright,
                force_clut=force_clut,
                strict=strict,
            )
        raw = ICCProfile.build_bytes(
            version=version,
            device_class=header.device_class,
            data_colour_space=header.data_colour_space,
            pcs=header.pcs,
            rendering_intent=header.rendering_intent if intent is None else int(Intent.parse(intent)),
            pcs_illuminant=header.pcs_illuminant,
            tags=dict(self.icc.tags),
        )
        if path is not None:
            with open(path, "wb") as f:
                f.write(raw)
        return ICCWriteResult(raw, "verbatim_tags", ("original tags copied",))
