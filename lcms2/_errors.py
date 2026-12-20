"""
Exceptions raised by lcms2.
"""

from ._lcms2 import LCMSError

#: Raised when LittleCMS rejects an operation; the message is LittleCMS's own text.
#: A subclass of :class:`ValueError`.
CMSError = LCMSError


class ICCParseError(CMSError):
    """Raised when an ICC profile byte stream is malformed or unsupported."""


class ICCWriteError(CMSError):
    """Raised when a ColorSpace cannot be represented as a valid ICC profile."""


class ICCWriteWarning(UserWarning):
    """Issued when a ColorSpace is written as sampled lookup tables because it cannot be traced."""


class UnknownNameError(KeyError, ValueError):
    """Raised when a name is not in a registry: ``Profile.get``, ``ColorSpace.get`` or ``Colormap.get``.

    A subclass of both :class:`KeyError` and :class:`ValueError`, so code catching either keeps
    working. The message suggests close matches and names the method listing the valid names.

    Examples
    --------
    >>> import lcms2
    >>> try:
    ...     lcms2.ColorSpace.get("oklabb")
    ... except lcms2.UnknownNameError as e:
    ...     print(e)
    unknown color space 'oklabb'; did you mean 'oklab'? See ColorSpace.names() for the available names.
    """

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class UnknownProfileError(UnknownNameError, FileNotFoundError):
    """Raised by ``Profile(name)`` for a string that is neither a built-in name nor an existing file.

    Also a :class:`FileNotFoundError`, which ``Profile(name)`` raised before 0.9.
    """


__all__ = [
    "CMSError",
    "ICCParseError",
    "ICCWriteError",
    "ICCWriteWarning",
    "UnknownNameError",
    "UnknownProfileError",
]
