"""
Resolve ``lcms2.<Name>`` cross-references to the page that documents the object.

Names such as ``lcms2.ColorSpace`` and ``lcms2.delta_e`` are documented once, in their modules; documenting them
twice would make every short ``ColorSpace`` reference ambiguous.
"""

from __future__ import annotations

from typing import Any

#: top-level name -> documented name
ALIASES = {
    "lcms2.ColorSpace": "lcms2.spaces.ColorSpace",
    "lcms2.Colormap": "lcms2.colormap.Colormap",
    "lcms2.CIECAM02": "lcms2.colorimetry.CIECAM02",
    "lcms2.delta_e": "lcms2.colorimetry.delta_e",
    "lcms2.ICCParseError": "lcms2.icc.ICCParseError",
    "lcms2.ICCWriteError": "lcms2.icc.ICCWriteError",
    "lcms2.ICCWriteWarning": "lcms2.icc.ICCWriteWarning",
}


def _resolve(app: Any, env: Any, node: Any, contnode: Any) -> Any:
    if node.get("refdomain") != "py":
        return None
    target = node.get("reftarget", "")
    for alias, real in ALIASES.items():
        if target == alias or target.startswith(alias + "."):
            domain = env.get_domain("py")
            real_target = real + target[len(alias) :]
            return domain.resolve_xref(
                env, node["refdoc"], app.builder, node["reftype"], real_target, node, contnode
            )
    return None


def setup(app: Any) -> dict[str, Any]:
    app.connect("missing-reference", _resolve)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
