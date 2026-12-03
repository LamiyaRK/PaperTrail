"""Run: python -m pytest tests -q   (or python tests/test_basic.py)"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from papertrail import archive, tamper, signature, ocr
from papertrail.archive import SearchIndex

KEY = b"test-key"


def test_codec_roundtrip():
    rng = np.random.default_rng(0)
    b = (rng.random((60, 90)) > 0.8).astype(np.uint8)
    assert (archive.decode_binary_layer(archive.encode_binary_layer(b)) == b).all()


def test_watermark_detects_edit():
    g = (np.random.default_rng(1).random((64, 64)) * 255).astype(np.uint8)
    w = tamper.embed_watermark(g, KEY)
    assert tamper.verify_watermark(w, KEY).sum() == 0
    w2 = w.copy(); w2[20:30, 20:30] = 0
    assert tamper.verify_watermark(w2, KEY).sum() > 0


def test_signature_bundle():
    blob = signature.make_bundle(b"archive-bytes", "হ্যালো world", KEY, "d1")
    assert signature.verify_bundle(blob, KEY)[0]
    assert not signature.verify_bundle(blob, b"other")[0]
    import io, zipfile
    zin = zipfile.ZipFile(io.BytesIO(blob)); out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n in zin.namelist():
            z.writestr(n, b"tampered" if n == "text.txt" else zin.read(n))
    assert signature.verify_bundle(out.getvalue(), KEY) == (False, "text was modified")


def test_search_is_ocr_tolerant():
    ix = SearchIndex(); ix.add("d1", "Office of the Controller of Examinations"); ix.add("d2", "দায়িত্ব সংরক্ষণ")
    assert ix.search("examinations")[0][0] == "d1"
    assert ix.search("examnations")[0][0] == "d1"     # one OCR misread
    assert ix.search("সংরক্ষণ")[0][0] == "d2"
    assert ix.search("zzzzzz") == []


def test_clean_ink_removes_rules_and_blobs():
    ink = np.zeros((400, 400), bool)
    ink[100:112, 50:150] = True         # a text-like stroke row
    ink[200, 10:390] = True             # long table rule
    ink[250:380, 250:390] = True        # big stamp/logo blob
    ink[105:140, 200] = True; ink[190:210, 60:64] = False  # glyph-like stroke crossing the rule
    ink[195:205, 120:125] = True                          # glyph touching the rule
    c = ocr.clean_ink(ink)
    assert c[105, 100] and not c[200, 100] and not c[300, 300]
    assert c[198, 122], "glyph touching a rule must survive"


def test_split_columns():
    ink = np.zeros((300, 600), bool)
    ink[20:280:10, 20:270] = True
    assert len(ocr.split_columns(ink)) == 1
    ink[20:280:10, 330:580] = True
    cols = ocr.split_columns(ink)
    assert len(cols) == 2 and cols[0][1] < 330 <= cols[1][0] + 5


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
