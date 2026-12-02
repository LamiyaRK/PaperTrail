"""Signed archive bundle: integrity that survives JPEG re-saving (the pixel watermark does not).

A bundle is a zip with archive.bin (run-length + Huffman layers), text.txt (OCR text, NFC) and manifest.json.
The manifest holds SHA-256 digests of both files and an HMAC-SHA256 over the digests, name and timestamp.
Any change to the text or the archive, or a wrong key, makes verification fail.
"""
import hashlib
import hmac
import io
import json
import time
import unicodedata
import zipfile


def _nfc(t):
    return unicodedata.normalize("NFC", t)


def _mac(key, name, ts, h_arch, h_text):
    msg = json.dumps([name, ts, h_arch, h_text], ensure_ascii=False).encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def make_bundle(archive_bytes, text, key, name="doc"):
    text_b = _nfc(text).encode("utf-8")
    ts = int(time.time())
    h_a, h_t = hashlib.sha256(archive_bytes).hexdigest(), hashlib.sha256(text_b).hexdigest()
    manifest = {"name": name, "created": ts, "sha256_archive": h_a, "sha256_text": h_t,
                "hmac": _mac(key, name, ts, h_a, h_t)}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("archive.bin", archive_bytes)
        z.writestr("text.txt", text_b)
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    return buf.getvalue()


def verify_bundle(bundle_bytes, key):
    """Returns (ok, reason)."""
    try:
        with zipfile.ZipFile(io.BytesIO(bundle_bytes)) as z:
            arch, text_b = z.read("archive.bin"), z.read("text.txt")
            m = json.loads(z.read("manifest.json"))
    except Exception as e:
        return False, f"not a valid PaperTrail bundle ({e})"
    if hashlib.sha256(arch).hexdigest() != m.get("sha256_archive"):
        return False, "archive was modified"
    if hashlib.sha256(text_b).hexdigest() != m.get("sha256_text"):
        return False, "text was modified"
    good = _mac(key, m.get("name"), m.get("created"), m["sha256_archive"], m["sha256_text"])
    if not hmac.compare_digest(good, m.get("hmac", "")):
        return False, "signature does not match (wrong key or forged manifest)"
    return True, "ok"
