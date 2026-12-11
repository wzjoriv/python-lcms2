"""
Reading and writing ICC profiles (v2, v4 and v5) in pure NumPy.

- `ICCProfile`: a profile's header and raw tags.
- `ICCSpace`: a `~lcms2.spaces.ColorSpace` read from a profile.
- `write_icc_bytes`: serialize any `~lcms2.spaces.ColorSpace` as a profile
  (also available as `ColorSpace.to_icc_profile`).
- `write_output_profile`: an output (printer) profile with tables for every rendering intent.
- `read_colorant_table`: the colorants of a ``clrt`` tag with their PCS values.
- `ICCWriteResult`, `SampledError`: what the writers return.
- `ICCParseError`, `ICCWriteError`, `ICCWriteWarning`: reading and writing errors and warnings.
"""

from .._errors import ICCParseError, ICCWriteError, ICCWriteWarning
from ._colorants import read_colorant_table
from ._io.profile import ICCProfile
from ._space import ICCSpace
from ._versions import normalize_icc_version
from ._writer import write_icc_bytes
from ._writer.output import write_output_profile
from ._writer.result import ICCWriteResult, SampledError

__all__ = [
    "ICCProfile",
    "ICCSpace",
    "ICCParseError",
    "ICCWriteError",
    "ICCWriteWarning",
    "ICCWriteResult",
    "SampledError",
    "write_icc_bytes",
    "write_output_profile",
    "read_colorant_table",
    "normalize_icc_version",
]
