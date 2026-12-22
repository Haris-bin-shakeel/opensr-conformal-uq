"""Fingerprint for caller-supplied JSON-like metadata.

Does not verify metadata, hash files, define required fields,
authenticate manifests, or authorize cache reuse.
"""
import hashlib
import json
import math


def _validate(value):
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite floats are not supported")
        return
    if isinstance(value, list):
        for item in value:
            _validate(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("object keys must be strings")
            _validate(item)
        return
    raise TypeError("unsupported metadata value")


def fingerprint(metadata):
    """Hash a JSON-like dictionary; dictionary key order is ignored."""
    if not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary")
    _validate(metadata)
    encoded = json.dumps(
        metadata,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
