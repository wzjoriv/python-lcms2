"""
Process-wide Little CMS settings: alarm codes, adaptation state and the available intents.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import _lcms2
from ._constants import ColorSpaceSignature, Intent

__all__ = ["get_alarm_codes", "set_adaptation_state", "set_alarm_codes", "supported_intents"]

_DEFAULT_ALARM = {
    ColorSpaceSignature.RGB: (1.0, 0.0, 1.0),
    ColorSpaceSignature.CMY: (0.0, 1.0, 0.0),
    ColorSpaceSignature.CMYK: (0.0, 1.0, 0.0, 0.0),
}
_global_alarm_set = False


def alarm_codes(alarm: Sequence[float] | None, space: Any) -> list[int] | None:
    """16-bit alarm codes for one transform; None keeps the codes from `set_alarm_codes`."""
    if alarm is None:
        if _global_alarm_set:
            return None
        alarm = _DEFAULT_ALARM.get(space)
        if alarm is None:
            return None
    values = np.asarray(alarm, dtype=np.float64).ravel()
    if not 1 <= values.size <= 16 or not np.all((values >= 0.0) & (values <= 1.0)):
        raise ValueError(f"alarm must be 1 to 16 values in 0..1, got {alarm!r}")
    return [int(round(v * 65535)) for v in values]


def supported_intents() -> dict[Intent | int, str]:
    """Every rendering intent the LittleCMS engine implements, with its description.

    Includes intents added by plugins; :attr:`Profile.supported_intents` lists the ones a
    given profile supports.

    Returns
    -------
    dict
        Intent (an :class:`Intent`, or the plain number for plugin intents) to its description.

    See Also
    --------
    Profile.supported_intents : Intents a given profile implements.

    Examples
    --------
    >>> import lcms2
    >>> lcms2.supported_intents()[lcms2.Intent.PERCEPTUAL]
    'Perceptual'
    """
    out: dict[Intent | int, str] = {}
    for code, desc in _lcms2.get_supported_intents():
        try:
            out[Intent(code)] = desc
        except ValueError:
            out[code] = desc
    return out


def get_alarm_codes() -> tuple[int, ...]:
    """The 16 gamut-check alarm values (process-wide), in 16-bit output encoding.

    .. deprecated:: 0.5
        Pass ``alarm=`` to :class:`Transform` or :func:`convert` instead.

    Returns
    -------
    tuple of int
        The alarm value of each of the 16 output channels.

    See Also
    --------
    set_alarm_codes : Change the alarm values.

    Examples
    --------
    >>> import lcms2
    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     len(lcms2.get_alarm_codes())
    16
    """
    warnings.warn(
        "get_alarm_codes() is deprecated; pass alarm= to Transform or convert",
        DeprecationWarning,
        stacklevel=2,
    )
    return _lcms2.get_alarm_codes()


def set_alarm_codes(codes: Sequence[int]) -> None:
    """Set the gamut-check alarm values (process-wide) for transforms without their own ``alarm``.

    .. deprecated:: 0.5
        Pass ``alarm=`` to :class:`Transform` or :func:`convert` instead.

    Parameters
    ----------
    codes : sequence of int
        The alarm value of each output channel, in 16-bit encoding.

    See Also
    --------
    get_alarm_codes : Read the current alarm values.
    Transform : Its ``alarm`` keyword sets the colour per transform.

    Examples
    --------
    >>> import lcms2
    >>> proof = lcms2.Transform("Rec.2020", "Rec.2020", proof="sRGB", gamut_check=True, alarm=(1, 0, 1))
    """
    global _global_alarm_set
    warnings.warn(
        "set_alarm_codes() is deprecated; pass alarm= to Transform or convert",
        DeprecationWarning,
        stacklevel=2,
    )
    _lcms2.set_alarm_codes(list(codes))
    _global_alarm_set = True


def set_adaptation_state(state: float) -> float:
    """Set the process-wide absolute-colorimetric adaptation state (0..1); returns the previous one.

    Parameters
    ----------
    state : float
        Adaptation state, from 0 (no adaptation) to 1 (full adaptation).

    Returns
    -------
    float
        The previous adaptation state.

    Examples
    --------
    >>> import lcms2
    >>> previous = lcms2.set_adaptation_state(1.0)
    >>> lcms2.set_adaptation_state(previous)
    1.0
    """
    return _lcms2.set_adaptation_state(float(state))
