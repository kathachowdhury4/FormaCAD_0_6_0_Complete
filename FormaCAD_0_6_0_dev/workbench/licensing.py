"""Signed, product-scoped commercial entitlement; optional preview mode."""

from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import base64, json, os
from .core import canonical, require


def validate_entitlement(product, path, public_key):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    obj = json.loads(Path(path).read_text())
    body = obj["license"]
    Ed25519PublicKey.from_public_bytes(base64.b64decode(public_key, validate=True)).verify(
        base64.b64decode(obj["signature"], validate=True), canonical(body)
    )
    require(
        body["product"] == product and bool(body["customer"]) and body["commercial"] is True,
        "Wrong or incomplete product entitlement",
    )
    require(
        datetime.fromisoformat(body["expires"].replace("Z", "+00:00")) > datetime.now(timezone.utc), "License expired"
    )
    return body


def commercial_guard(product):
    license_path = os.environ.get("FORMA_LICENSE_FILE")
    key = os.environ.get("FORMA_LICENSE_PUBLIC_KEY")
    require(
        bool(license_path and key), "Commercial mode requires a signed product-specific license and trusted public key"
    )
    return validate_entitlement(product, license_path, key)
