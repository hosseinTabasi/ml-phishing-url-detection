"""URL-string feature extraction shared by training and the live checker.

No HTTP request is made. Features are derived from the URL text only, so the
same function can be used in ``train.py``, ``predict.py``, and ``app.py``.

The vector order is the module-level ``FEATURES`` list. Do not reorder it
without retraining and rewriting ``models/feature_names.json``.
"""

from __future__ import annotations

import ipaddress
from urllib.parse import urlparse

# Ordered feature names. Both training and inference must use this order.
FEATURES: list[str] = [
    "url_length",
    "n_dots",
    "n_hyphens",
    "n_slashes",
    "n_digits",
    "scheme_https",
    "scheme_http",
    "scheme_none",
    "n_suspicious_tokens",
    "ip_host",
    "n_subdomains",
    "has_at",
    "has_extra_slash",
    "is_shortening",
]

# Tokens often used in phishing campaigns. Matching is case-insensitive
# substring search on the full URL (including path and query).
SUSPICIOUS_TOKENS: tuple[str, ...] = (
    "login",
    "verify",
    "secure",
    "update",
    "bank",
    "free",
    "account",
    "confirm",
    "password",
    "webscr",
    "ebayisapi",
    "signin",
    "paypal",
    "wallet",
    "bonus",
)

# Known URL-shortening hosts. Compared against the parsed hostname.
SHORTENER_HOSTS: tuple[str, ...] = (
    "bit.ly",
    "tinyurl.com",
    "tinyurl",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "rebrand.ly",
)


def _parse(url: str) -> tuple[str, object]:
    """Return (scheme_kind, ParseResult).

    ``scheme_kind`` is ``https``, ``http``, or ``none``. When the string has
    no scheme, a dummy ``http://`` prefix is used only so ``urlparse`` can
    populate ``netloc``; that dummy scheme is not treated as HTTP.
    """
    raw = (url or "").strip()
    lower = raw.lower()
    if lower.startswith("https://"):
        return "https", urlparse(raw)
    if lower.startswith("http://"):
        return "http", urlparse(raw)
    if lower.startswith("//"):
        return "none", urlparse("http:" + raw)
    return "none", urlparse("http://" + raw)


def _hostname(parsed) -> str:
    host = (parsed.hostname or "").lower().rstrip(".")
    return host


def _is_ipv4_host(host: str) -> int:
    """1 if the hostname is an IPv4 address, else 0.

    IPv6 is ignored (the specification asks for IPv4 in the netloc).
    """
    if not host:
        return 0
    # urlparse already strips brackets and port into hostname.
    try:
        ipaddress.IPv4Address(host)
        return 1
    except ValueError:
        return 0


def _n_subdomains(host: str, ip_host: int) -> int:
    """Count labels to the left of the registrable-looking pair.

    ``example.com`` -> 0, ``www.example.com`` -> 1, ``a.b.example.com`` -> 2.
    Multi-part public suffixes such as ``co.uk`` are not special-cased; this
    is a student-level heuristic, not a PSL lookup.
    """
    if ip_host or not host:
        return 0
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return 0
    return len(parts) - 2


def _is_shortener(host: str) -> int:
    if not host:
        return 0
    for name in SHORTENER_HOSTS:
        if host == name or host.endswith("." + name):
            return 1
    return 0


def _has_extra_slash(url: str) -> int:
    """1 if '//' appears after the scheme separator (or in a schemeless URL)."""
    raw = (url or "")
    if "://" in raw:
        rest = raw.split("://", 1)[1]
    elif raw.startswith("//"):
        rest = raw[2:]
    else:
        rest = raw
    return int("//" in rest)


def _n_suspicious_tokens(url: str) -> int:
    lower = (url or "").lower()
    return sum(1 for tok in SUSPICIOUS_TOKENS if tok in lower)


def list_suspicious_tokens(url: str) -> list[str]:
    """Return the suspicious tokens that occur in ``url`` (for the UI)."""
    lower = (url or "").lower()
    return [tok for tok in SUSPICIOUS_TOKENS if tok in lower]


def extract_features(url: str) -> dict[str, float]:
    """Extract the numeric feature dict used in training and inference.

    Parameters
    ----------
    url:
        A URL string. It need not be well-formed; missing schemes are allowed.

    Returns
    -------
    dict
        Keys are exactly ``FEATURES``, values are floats (0/1 for flags).
    """
    raw = "" if url is None else str(url).strip()
    scheme_kind, parsed = _parse(raw)
    host = _hostname(parsed)
    ip_host = _is_ipv4_host(host)

    feats: dict[str, float] = {
        "url_length": float(len(raw)),
        "n_dots": float(raw.count(".")),
        "n_hyphens": float(raw.count("-")),
        "n_slashes": float(raw.count("/")),
        "n_digits": float(sum(ch.isdigit() for ch in raw)),
        "scheme_https": 1.0 if scheme_kind == "https" else 0.0,
        "scheme_http": 1.0 if scheme_kind == "http" else 0.0,
        "scheme_none": 1.0 if scheme_kind == "none" else 0.0,
        "n_suspicious_tokens": float(_n_suspicious_tokens(raw)),
        "ip_host": float(ip_host),
        "n_subdomains": float(_n_subdomains(host, ip_host)),
        "has_at": 1.0 if "@" in raw else 0.0,
        "has_extra_slash": float(_has_extra_slash(raw)),
        "is_shortening": float(_is_shortener(host)),
    }
    # Guarantee insertion order matches FEATURES (Python 3.7+ dict order).
    return {name: float(feats[name]) for name in FEATURES}


def features_to_vector(feats: dict[str, float]) -> list[float]:
    """Convert a feature dict to the canonical vector (FEATURES order)."""
    return [float(feats[name]) for name in FEATURES]


def extract_feature_vector(url: str) -> list[float]:
    """Convenience wrapper: URL -> vector in FEATURES order."""
    return features_to_vector(extract_features(url))


def suspicious_reasons(url: str) -> list[str]:
    """Short human-readable flags for the Streamlit app and demo script."""
    feats = extract_features(url)
    reasons: list[str] = []
    if feats["scheme_https"] < 0.5:
        reasons.append("no https")
    if feats["has_at"] >= 0.5:
        reasons.append("has_at")
    if feats["is_shortening"] >= 0.5:
        reasons.append("shortening")
    if feats["ip_host"] >= 0.5:
        reasons.append("ip host")
    if feats["has_extra_slash"] >= 0.5:
        reasons.append("extra //")
    tokens = list_suspicious_tokens(url)
    if tokens:
        reasons.append("suspicious words: " + ", ".join(tokens))
    return reasons
