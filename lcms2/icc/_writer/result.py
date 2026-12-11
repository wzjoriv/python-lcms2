"""
`ICCWriteResult`: a written profile with how it was made.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

_DICT_KEYS = {"bytes": "data", "method": "method", "notes": "notes"}


@dataclass(frozen=True)
class SampledError:
    """XYZ error of sampled lookup tables against the space's own functions.

    Attributes
    ----------
    to_xyz_p99, to_xyz_max : float
        99th percentile and maximum of ``|profile.to_xyz(d) - space.to_xyz(d)|`` over random
        device values.
    from_xyz_p99, from_xyz_max : float
        The same for the round trip ``space.to_xyz(profile.from_xyz(xyz))`` over XYZ values of
        the space's gamut that the PCS can encode; NaN for an input profile (A2B0 only).
    """

    to_xyz_p99: float
    to_xyz_max: float
    from_xyz_p99: float
    from_xyz_max: float

    def __str__(self) -> str:
        return (
            f"to_xyz {self.to_xyz_p99:.2g} (p99) / {self.to_xyz_max:.2g} (max), "
            f"from_xyz round trip {self.from_xyz_p99:.2g} / {self.from_xyz_max:.2g} in XYZ"
        )


@dataclass(frozen=True)
class ICCWriteResult:
    """A profile written from a colour space.

    Attributes
    ----------
    data : bytes
        The profile. ``bytes(result)`` gives the same.
    method : str
        The representation written: ``'exact_matrix_trc'``, ``'exact_gray_trc'``,
        ``'exact_lut'``, ``'exact_mpet'``, ``'exact_calc'``, ``'clut_fallback'``,
        ``'output_clut'`` or ``'verbatim_tags'``.
    notes : tuple of str
        How the profile was built and, for sampled tables, why.
    sampled_error : SampledError or None
        Measured error of sampled tables; None for exact representations.

    Examples
    --------
    >>> from lcms2.spaces import srgb
    >>> result = srgb.to_icc_profile()
    >>> result.method, result.exact, result.data[36:40]
    ('exact_matrix_trc', True, b'acsp')
    """

    data: bytes
    method: str
    notes: tuple[str, ...] = ()
    sampled_error: SampledError | None = None

    @property
    def exact(self) -> bool:
        """Whether the profile reproduces the space without sampling."""
        return self.method.startswith("exact") or self.method == "verbatim_tags"

    def __bytes__(self) -> bytes:
        return self.data

    def __getitem__(self, key: str) -> Any:
        if key not in _DICT_KEYS:
            raise KeyError(key)
        attr = _DICT_KEYS[key]
        warnings.warn(
            f"result[{key!r}] is deprecated and will be removed in 0.8; use result.{attr}",
            DeprecationWarning,
            stacklevel=2,
        )
        value = getattr(self, attr)
        return list(value) if key == "notes" else value
