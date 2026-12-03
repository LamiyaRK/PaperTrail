"""Pluggable line recogniser: EasyOCR (Bangla + English) next to Tesseract.

Engine choice (env var PAPERTRAIL_OCR):
  auto       (default) EasyOCR if the package is installed, otherwise Tesseract only
  easyocr    EasyOCR reads every line; Tesseract is the fallback if EasyOCR fails or returns nothing
  hybrid     Tesseract first, EasyOCR only for low-confidence lines (the old PAPERTRAIL_ALT_OCR=easyocr behaviour)
  tesseract  Tesseract only

Setup (free, runs on CPU):  pip install easyocr
The first run downloads the Bengali + English models (~100 MB) to ~/.EasyOCR, so it needs internet once.
Set PAPERTRAIL_GPU=1 to use a CUDA GPU if you have one.

Add your own backend by returning (text, confidence 0-100) from recognise(img).
Measure before trusting it: python scripts/compare_engines.py data/real
"""
import importlib.util
import os

_reader = None
_failed = False


def mode():
    """Resolved engine: 'tesseract' | 'easyocr' | 'hybrid'."""
    m = os.environ.get("PAPERTRAIL_OCR", "").strip().lower()
    if not m and os.environ.get("PAPERTRAIL_ALT_OCR", "").lower() == "easyocr":
        m = "hybrid"  # backwards compatible with the old switch
    if m in ("tesseract", "hybrid", "easyocr"):
        pass
    else:  # auto
        m = "easyocr" if importlib.util.find_spec("easyocr") is not None else "tesseract"
    if m in ("easyocr", "hybrid") and _failed:
        return "tesseract"
    return m


def available():
    return mode() in ("easyocr", "hybrid")


def _get_reader():
    global _reader
    if _reader is None:
        import easyocr
        gpu = os.environ.get("PAPERTRAIL_GPU", "") == "1"
        _reader = easyocr.Reader(["bn", "en"], gpu=gpu, verbose=False)
    return _reader


def recognise(img):
    """img: uint8 gray or BGR crop of ONE text line. Returns (text, conf 0-100) or None if unavailable/empty."""
    global _failed
    if not available():
        return None
    try:
        reader = _get_reader()
        try:
            # the crop is already a single segmented line, so skip EasyOCR's detector and just recognise it
            res = reader.recognize(img, detail=1, paragraph=False)
        except TypeError:
            res = reader.readtext(img, detail=1, paragraph=False)
    except Exception as e:  # package missing, models could not be downloaded, ...
        print("EasyOCR disabled, falling back to Tesseract:", e)
        _failed = True
        return None
    res = [r for r in res if r[1].strip()]
    if not res:
        return None
    res.sort(key=lambda r: min(p[0] for p in r[0]))  # left-to-right
    return " ".join(r[1].strip() for r in res), 100.0 * sum(r[2] for r in res) / len(res)
