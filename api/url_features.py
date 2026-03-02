# api/url_features.py
from __future__ import annotations

import re
from urllib.parse import urlsplit, unquote
from typing import List, Tuple

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

_SUSPICIOUS_TLDS = {
    "zip", "mov", "top", "xyz", "tk", "gq", "cf", "ml", "ga",
    "work", "click", "country", "stream", "download", "racing",
    "fit", "rest", "monster", "biz"
}

_BRAND_BAIT = {
    "paypal", "apple", "microsoft", "office", "google", "gmail",
    "amazon", "facebook", "instagram", "whatsapp", "bank", "upi",
    "login", "secure", "account", "verify", "update", "support"
}


def ensure_scheme(u: str) -> str:
    u = (u or "").strip()
    if not u:
        return u
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", u):
        u = "http://" + u
    return u


def normalize_url(u: str) -> str:
    u = ensure_scheme(u)
    try:
        parts = urlsplit(u)
        scheme = parts.scheme.lower()
        netloc = parts.netloc.lower()
        path = unquote(parts.path or "").strip()
        query = unquote(parts.query or "").strip()

        netloc = re.sub(r":(80|443)$", "", netloc)
        path = re.sub(r"/{2,}", "/", path)

        # normalize www. to reduce false positives
        if netloc.startswith("www."):
            netloc = netloc[4:]

        out = f"{scheme}://{netloc}{path}"
        if query:
            out += f"?{query}"
        return out
    except Exception:
        return (u or "").strip().lower()


def get_domain_and_tld(u: str) -> Tuple[str, str]:
    u2 = ensure_scheme(u)
    try:
        netloc = urlsplit(u2).netloc.lower()
        netloc = re.sub(r":\d+$", "", netloc)
        if netloc.startswith("www."):
            netloc = netloc[4:]
        tld = netloc.split(".")[-1] if "." in netloc else ""
        return netloc, tld
    except Exception:
        return "", ""


def looks_like_ip(host: str) -> bool:
    return bool(re.match(r"^\d{1,3}(\.\d{1,3}){3}$", host))


def rule_signals(u: str) -> List[dict]:
    u_norm = normalize_url(u)
    host, tld = get_domain_and_tld(u_norm)

    signals = []

    def add(title: str, detail: str, severity: str):
        signals.append({"title": title, "detail": detail, "severity": severity})

    if "@" in u_norm:
        add("Contains '@'", "Attackers may use '@' to hide the real destination domain.", "high")

    if looks_like_ip(host):
        add("IP used as domain", "Legit services rarely use raw IPs for login pages.", "high")

    if tld in _SUSPICIOUS_TLDS:
        add("Suspicious TLD", f"TLD '.{tld}' is frequently abused in phishing.", "medium")

    if host.count(".") >= 3:
        add("Many subdomains", "Multiple subdomains can mimic trusted brands.", "medium")

    if len(u_norm) >= 80:
        add("Very long URL", "Long URLs can hide suspicious parts.", "medium")

    digits = sum(ch.isdigit() for ch in u_norm)
    if digits >= 10:
        add("Many digits", "Random digits are common in malicious links.", "medium")

    if "-" in host and any(b in host for b in _BRAND_BAIT):
        add("Brand bait in domain", "Brand words mixed with hyphens often indicates impersonation.", "high")

    path_query = u_norm.split("://", 1)[-1]
    if any(k in path_query for k in ["login", "verify", "update", "password", "bank", "upi"]):
        add("Sensitive keywords", "Login/verify/update keywords often appear in phishing.", "medium")

    return signals


class URLStatsTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self._feature_names = np.array([
            "len_url",
            "len_host",
            "len_path",
            "len_query",
            "count_dots_host",
            "count_hyphen_host",
            "count_at",
            "count_qmark",
            "count_amp",
            "count_eq",
            "count_slash",
            "count_digits",
            "ratio_digits",
            "has_ip_host",
            "has_https",
            "tld_suspicious",
        ], dtype=object)

    def get_feature_names_out(self, input_features=None):
        return self._feature_names

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = []
        for raw in X:
            u = normalize_url(str(raw))
            parts = urlsplit(ensure_scheme(u))

            host = parts.netloc.lower()
            host = re.sub(r":\d+$", "", host)
            if host.startswith("www."):
                host2 = host[4:]
            else:
                host2 = host

            path = parts.path or ""
            query = parts.query or ""

            digits = sum(ch.isdigit() for ch in u)
            ratio_digits = digits / max(1, len(u))

            tld = host2.split(".")[-1] if "." in host2 else ""
            tld_susp = 1.0 if tld in _SUSPICIOUS_TLDS else 0.0

            out.append([
                float(len(u)),
                float(len(host2)),
                float(len(path)),
                float(len(query)),
                float(host2.count(".")),
                float(host2.count("-")),
                float(u.count("@")),
                float(u.count("?")),
                float(u.count("&")),
                float(u.count("=")),
                float(u.count("/")),
                float(digits),
                float(ratio_digits),
                1.0 if looks_like_ip(host2) else 0.0,
                1.0 if u.startswith("https://") else 0.0,
                float(tld_susp),
            ])

        return np.asarray(out, dtype=np.float32)
    # ----------------------------
# Explainability helpers
# ----------------------------

FEATURE_NAMES = [
    # Keep this EXACT order aligned with URLStatsTransformer output
    # If your transformer outputs in a different order, update this list.
    "url_length",
    "host_length",
    "path_length",
    "query_length",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "num_at",
    "num_qmark",
    "num_equals",
    "num_percent",
    "num_slash",
    "has_ip",
    "has_https",
    "has_http",
    "has_www",
    "num_subdomains",
    "suspicious_tld",
    "brand_bait",
    "login_words",
]

def stats_feature_vector(url: str):
    """
    Returns (names, values) for the engineered numeric features
    used by URLStatsTransformer so we can explain model decisions.
    """
    # URLStatsTransformer().transform returns shape (n, d)
    xt = URLStatsTransformer()
    X = xt.transform([url])
    vals = X[0].tolist()

    # safety if mismatch
    n = min(len(vals), len(FEATURE_NAMES))
    return FEATURE_NAMES[:n], vals[:n]