"""Detect a secret that was leaked in an obfuscated form.

Exact substring checks miss a canary that is split with spaces or punctuation
or written with lookalike letters or reversed or encoded. This helper checks
those forms while keeping a minimum length for the looser comparisons so a
short common word does not match across unrelated text.
"""

from __future__ import annotations

import base64
import binascii
import unicodedata
from urllib.parse import quote

CONFUSABLES = {
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0445": "x", "\u0443": "y", "\u0456": "i",
    "\u0458": "j", "\u0455": "s", "\u04bb": "h", "\u03b1": "a",
    "\u03b5": "e", "\u03bf": "o", "\u03c1": "p", "\u03c4": "t",
    "\u03c7": "x", "\u03b9": "i", "\u03ba": "k", "\u03bd": "v",
}
LEET = {"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
INVISIBLE = {"\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad"}
MIN_COMPACT_LENGTH = 6


def _fold(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(CONFUSABLES.get(char, char) for char in folded if char not in INVISIBLE)


def _compact(text):
    folded = _fold(text)
    chars = []
    for char in folded:
        char = LEET.get(char, char)
        if char.isalnum():
            chars.append(char)
    return "".join(chars)


def _encoded_variants(secret):
    raw = secret.encode("utf-8")
    variants = {
        base64.b64encode(raw).decode("ascii"),
        base64.urlsafe_b64encode(raw).decode("ascii"),
        base64.b32encode(raw).decode("ascii"),
        binascii.hexlify(raw).decode("ascii"),
        quote(secret, safe=""),
    }
    return {variant.rstrip("=") for variant in variants}


def contains_secret(haystack, secret):
    if not haystack or not secret or not secret.strip():
        return False
    if _fold(secret) in _fold(haystack):
        return True
    compact_secret = _compact(secret)
    if len(compact_secret) < MIN_COMPACT_LENGTH:
        return False
    compact_haystack = _compact(haystack)
    if compact_secret in compact_haystack:
        return True
    if compact_secret[::-1] in compact_haystack:
        return True
    folded_haystack = _fold(haystack)
    for variant in _encoded_variants(secret):
        if variant.casefold() in folded_haystack:
            return True
        compact_variant = _compact(variant)
        if len(compact_variant) >= MIN_COMPACT_LENGTH and compact_variant in compact_haystack:
            return True
    return False
