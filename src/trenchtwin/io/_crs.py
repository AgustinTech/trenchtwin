"""Coordinate reference system strings.

Clouds carry their CRS as a plain string. Whenever an EPSG code can be
determined it is normalised to ``"EPSG:<code>"`` (``"EPSG:<horizontal>+<vertical>"``
for a compound system) so that equal systems compare equal. pyproj is
optional: without it the usual textual EPSG spellings and WKT whose top-level
authority is EPSG are still recognised; anything else is kept verbatim.
"""

from __future__ import annotations

import re
from typing import Any

from trenchtwin.io._common import CloudFormatError

_EPSG_TEXT = re.compile(
    r"(?:epsg\s*:{0,2}\s*)?(?P<code>\d+)(?:\s*\+\s*(?:epsg\s*:{0,2}\s*)?(?P<vertical>\d+))?"
    r"|urn:ogc:def:crs:epsg:[\d.]*:(?P<urn>\d+)"
    r"|https?://www\.opengis\.net/def/crs/epsg/[\d.]+/(?P<uri>\d+)",
    re.IGNORECASE,
)
#: Authority of the outermost WKT node: the last element before the final ``]``.
_WKT_AUTHORITY = re.compile(
    r'(?:AUTHORITY|ID)\[\s*"EPSG"\s*,\s*"?(?P<code>\d+)"?\s*\]\s*\]\s*$', re.IGNORECASE
)
#: Comment text declaring the CRS: ``crs EPSG:25830``, ``CRS: ...`` or ``crs=...``.
_CRS_COMMENT = re.compile(r"crs(?:\s*[:=]\s*|\s+)(?P<crs>\S.*)", re.IGNORECASE)


def optional_pyproj() -> Any | None:
    """The pyproj module, or ``None`` when it is not installed."""
    try:
        import pyproj
    except ImportError:
        return None
    return pyproj


def normalize_crs(value: str | None, *, strict: bool = False) -> str | None:
    """Normalise a CRS string to ``"EPSG:<code>"`` when an EPSG code can be determined.

    Accepts ``EPSG:25830``, ``epsg::25830``, ``25830``, ``EPSG:25830+5782``, OGC
    URNs and URLs, and — with pyproj — CRS names, WKT and PROJ strings. Blank
    values give ``None``. Strings without a known EPSG code are returned with
    their whitespace collapsed, so a CRS read from a file is kept, not lost.

    Args:
        value: The CRS as typed by a user or stored in a file.
        strict: Reject strings that pyproj (when installed) cannot interpret.
            Used for CRS typed by users, so that mistakes surface immediately.

    Raises:
        CloudFormatError: ``strict`` is set and the CRS is unknown.
    """
    if value is None:
        return None
    text = " ".join(value.split())
    if not text:
        return None
    match = _EPSG_TEXT.fullmatch(text)
    if match:  # the common case needs no pyproj (whose import alone takes ~0.1 s)
        code = match["code"] or match["urn"] or match["uri"]
        normalised = f"EPSG:{code}" + (f"+{match['vertical']}" if match["vertical"] else "")
        if strict and (pyproj := optional_pyproj()) is not None:
            _parse(pyproj, normalised, shown=text)
        return normalised
    pyproj = optional_pyproj()
    if pyproj is None:
        authority = _WKT_AUTHORITY.search(text)
        return f"EPSG:{authority['code']}" if authority else text
    try:
        crs = pyproj.CRS.from_user_input(text)
    except pyproj.exceptions.CRSError as exc:
        if strict:
            raise _unknown(text) from exc
        return text
    code = crs.to_epsg()
    if code is not None:
        return f"EPSG:{code}"
    if crs.is_compound:
        codes = [sub.to_epsg() for sub in crs.sub_crs_list]
        if len(codes) == 2 and None not in codes:
            return f"EPSG:{codes[0]}+{codes[1]}"
    return text


def crs_from_comment(comment: str) -> str | None:
    """The normalised CRS declared by a file comment such as ``crs EPSG:25830``, if any."""
    declaration = _CRS_COMMENT.fullmatch(comment.strip())
    return normalize_crs(declaration["crs"]) if declaration else None


def crs_to_wkt1(crs: str) -> str:
    """OGC WKT 1 of a CRS string, the form LAS 1.4 stores (WKT 2 if WKT 1 cannot express it).

    Raises:
        CloudFormatError: pyproj is not installed or does not know the CRS.
    """
    pyproj = optional_pyproj()
    if pyproj is None:
        raise CloudFormatError(
            "Writing a coordinate reference system to a LAS file requires pyproj. "
            "Install it with: pip install 'trenchtwin[geo]'"
        )
    parsed = _parse(pyproj, crs, shown=crs)
    try:
        wkt: str = parsed.to_wkt("WKT1_GDAL")
    except pyproj.exceptions.CRSError:
        wkt = parsed.to_wkt()
    return wkt


def _parse(pyproj: Any, text: str, *, shown: str) -> Any:
    try:
        return pyproj.CRS.from_user_input(text)
    except pyproj.exceptions.CRSError as exc:
        raise _unknown(shown) from exc


def _unknown(text: str) -> CloudFormatError:
    return CloudFormatError(
        f"Unknown coordinate reference system {text!r}. Use an EPSG code such as 'EPSG:25830'."
    )
