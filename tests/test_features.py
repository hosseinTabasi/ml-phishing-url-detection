"""Unit tests for URL-string features. No network, no trained model."""

from src.feature_extraction import (
    FEATURES,
    extract_feature_vector,
    extract_features,
    list_suspicious_tokens,
    suspicious_reasons,
)


def test_https_scheme():
    feats = extract_features("https://www.example.com/path")
    assert feats["scheme_https"] == 1.0
    assert feats["scheme_http"] == 0.0
    assert feats["scheme_none"] == 0.0


def test_http_scheme():
    feats = extract_features("http://www.example.com/path")
    assert feats["scheme_https"] == 0.0
    assert feats["scheme_http"] == 1.0
    assert feats["scheme_none"] == 0.0


def test_no_scheme():
    feats = extract_features("www.example.com/path")
    assert feats["scheme_none"] == 1.0
    assert feats["scheme_https"] == 0.0
    assert feats["scheme_http"] == 0.0


def test_ipv4_host():
    feats = extract_features("http://192.168.1.10/login")
    assert feats["ip_host"] == 1.0
    assert feats["n_subdomains"] == 0.0


def test_non_ip_host():
    feats = extract_features("https://www.example.com")
    assert feats["ip_host"] == 0.0


def test_at_sign_in_url():
    feats = extract_features("http://user@phish.example/reset")
    assert feats["has_at"] == 1.0
    assert "has_at" in suspicious_reasons("http://user@phish.example/reset")


def test_no_at_sign():
    feats = extract_features("https://www.example.com/contact")
    assert feats["has_at"] == 0.0


def test_shortening_bitly():
    feats = extract_features("http://bit.ly/abc123")
    assert feats["is_shortening"] == 1.0


def test_shortening_tinyurl():
    feats = extract_features("https://tinyurl.com/y3kxyz")
    assert feats["is_shortening"] == 1.0


def test_shortening_tco():
    feats = extract_features("https://t.co/abc")
    assert feats["is_shortening"] == 1.0


def test_not_shortening():
    feats = extract_features("https://www.example.com")
    assert feats["is_shortening"] == 0.0


def test_extra_slash_after_scheme():
    feats = extract_features("http://example.com//login")
    assert feats["has_extra_slash"] == 1.0


def test_counts_and_tokens():
    url = "http://secure-login.example.com/verify-account"
    feats = extract_features(url)
    assert feats["url_length"] == float(len(url))
    assert feats["n_dots"] == float(url.count("."))
    assert feats["n_hyphens"] == float(url.count("-"))
    assert feats["n_slashes"] == float(url.count("/"))
    assert feats["n_suspicious_tokens"] >= 3.0
    tokens = list_suspicious_tokens(url)
    assert "login" in tokens
    assert "verify" in tokens
    assert "account" in tokens
    assert "secure" in tokens


def test_vector_order_matches_features_constant():
    feats = extract_features("https://www.example.com")
    vec = extract_feature_vector("https://www.example.com")
    assert list(feats.keys()) == FEATURES
    assert len(vec) == len(FEATURES)
    assert vec == [feats[name] for name in FEATURES]


def test_subdomain_count():
    assert extract_features("https://example.com")["n_subdomains"] == 0.0
    assert extract_features("https://www.example.com")["n_subdomains"] == 1.0
    assert extract_features("https://a.b.example.com")["n_subdomains"] == 2.0
