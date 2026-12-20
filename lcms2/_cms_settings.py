"""
Process-wide Little CMS settings: adaptation state and the available intents.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from . import _lcms2
from ._constants import MAX_CHANNELS, U16_MAX, ColorSpaceSignature, Intent

__all__ = ["set_adaptation_state", "supported_intents"]

_DEFAULT_ALARM = {
    ColorSpaceSignature.RGB: (1.0, 0.0, 1.0),
    ColorSpaceSignature.CMY: (0.0, 1.0, 0.0),
    ColorSpaceSignature.CMYK: (0.0, 1.0, 0.0, 0.0),
}


def alarm_codes(alarm: Sequence[float] | None, space: Any) -> list[int] | None:
    """16-bit alarm codes for one transform; None uses the default colour for the space."""
    if alarm is None:
        alarm = _DEFAULT_ALARM.get(space)
        if alarm is None:
            return None
    values = np.asarray(alarm, dtype=np.float64).ravel()
    if not 1 <= values.size <= MAX_CHANNELS or not np.all((values >= 0.0) & (values <= 1.0)):
        raise ValueError(f"alarm must be 1 to {MAX_CHANNELS} values in 0..1, got {alarm!r}")
    return [int(round(v * U16_MAX)) for v in values]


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
