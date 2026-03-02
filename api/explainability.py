# api/explainability.py
from __future__ import annotations

import re
from typing import Dict, List, Tuple, Any
from urllib.parse import urlsplit

SUSPICIOUS_WORDS = {
    "login", "verify", "update", "secure", "account", "bank", "payment",
    "password", "confirm", "signin", "sign-in", "support", "wallet"
}

SUSPICIOUS_TLDS = {
    "zip", "mov", "top", "xyz", "tk", "gq", "cf", "ml", "ga",
    "work", "click", "country", "stream", "download", "racing",
    "fit", "rest", "monster", "biz"
}

def _get(d: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default

def _is_ip(host: str) -> bool:
    # IPv4 check
    return bool(re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host or ""))

def build_human_explanations(url: str, features: Dict[str, float], phishing_prob: float) -> List[str]:
    """
    Returns easy English explanations for non-IT people.
    Uses URL features you already compute (from url_features.py) + a few safe heuristics.
    """
    reasons: List[str] = []

    parsed = urlsplit(url if "://" in url else "http://" + url)
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    query = (parsed.query or "").lower()
    full = f"{host}{path}?{query}"

    # Pull commonly used features (works even if your feature names differ slightly)
    url_len = float(_get(features, ["url_length", "length", "url_len"], 0) or 0)
    dot_count = float(_get(features, ["dot_count", "num_dots", "dots"], 0) or 0)
    hyphen_count = float(_get(features, ["hyphen_count", "num_hyphens", "hyphens"], 0) or 0)
    at_count = float(_get(features, ["at_count", "num_at", "has_at"], 0) or 0)
    digit_ratio = float(_get(features, ["digit_ratio", "digits_ratio"], 0) or 0)
    has_https = float(_get(features, ["has_https", "https"], 0) or 0)
    has_ip = float(_get(features, ["has_ip", "ip_in_domain"], 0) or 0)
    has_punycode = float(_get(features, ["has_punycode", "punycode"], 0) or 0)
    subdomain_count = float(_get(features, ["subdomain_count", "num_subdomains"], 0) or 0)

    # Simple, human-friendly rules (only add if relevant)
    if has_https <= 0:
        reasons.append("This link is not using HTTPS (no padlock). That makes it easier to intercept or fake.")

    if at_count > 0 or "@" in url:
        reasons.append("This link contains an '@' symbol. Attackers use this trick to hide the real destination.")

    if has_ip > 0 or _is_ip(host):
        reasons.append("This link uses an IP address instead of a normal domain name. That’s uncommon for trusted websites.")

    if has_punycode > 0 or "xn--" in host:
        reasons.append("This domain uses unusual characters (punycode). That can be used to mimic a real brand name.")

    if url_len >= 75:
        reasons.append("This link is very long. Long links often hide suspicious parts inside them.")

    if dot_count >= 4 or subdomain_count >= 3:
        reasons.append("This link has many dots/subdomains. Scammers do this to make a fake site look like a real one.")

    if hyphen_count >= 3:
        reasons.append("This domain has many '-' hyphens. That’s common in fake look-alike domains.")

    if digit_ratio >= 0.25:
        reasons.append("This link contains many numbers. Random numbers are often used in suspicious links.")

    # Suspicious words in path/query
    hit_words = [w for w in SUSPICIOUS_WORDS if w in full]
    if hit_words:
        w = ", ".join(sorted(hit_words)[:4])
        reasons.append(f"This link contains words like {w}. Phishing pages often use these to look like a login or verification page.")

    # Suspicious TLD
    tld = host.rsplit(".", 1)[-1] if "." in host else host
    if tld in SUSPICIOUS_TLDS:
        reasons.append(f"This domain ends with '.{tld}', which is more commonly seen in spam/phishing than big trusted sites.")

    # If it looks legit but model confidence is strong:
    if phishing_prob < 0.35 and not reasons:
        reasons.append("No strong suspicious patterns were found. Still, always double-check the domain spelling before logging in.")

    # If it looks risky but reasons list is too short:
    if phishing_prob >= 0.65 and len(reasons) < 2:
        reasons.append("Even if the link looks normal, the model learned patterns that often match phishing URLs.")

    # Cap for UI cleanliness
    return reasons[:8]


def make_verdict(phishing_prob: float) -> str:
    if phishing_prob >= 0.65:
        return "PHISHING"
    if phishing_prob <= 0.35:
        return "LEGITIMATE"
    return "UNCERTAIN"