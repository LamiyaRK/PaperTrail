"""Optional second recogniser for lines Tesseract is unsure about (handwriting, odd fonts).

Enable with:  pip install easyocr   and   export PAPERTRAIL_ALT_OCR=easyocr
EasyOCR supports Bengali + English. It is only called for low-confidence lines, so speed cost stays small.
Add your own backend (TrOCR, a cloud OCR API...) by returning (text, confidence 0-100) from recognise(img).
Not benchmarked on Bangla handwriting here: measure it with scripts/eval_ocr_real.py before trusting it.
"""
import os

_reader = None
_failed = False


def available():
    return os.environ.get("PAPERTRAIL_ALT_OCR", "").lower() == "easyocr" and not _failed


def recognise(img):
    """img: uint8 gray or BGR line crop. Returns (text, conf 0-100) or None if the backend is unavailable."""
    global _reader, _failed
    if not available():
        return None
    try:
        if _reader is None:
            import easyocr
            _reader = easyocr.Reader(["bn", "en"], gpu=False, verbose=False)
        res = _reader.readtext(img, detail=1, paragraph=False)
    except Exception as e:  # missing package, no model download, etc.
        print("alt OCR disabled:", e)
        _failed = True
        return None
    if not res:
        return None
    res.sort(key=lambda r: min(p[0] for p in r[0]))  # left-to-right
    return " ".join(r[1] for r in res), 100.0 * sum(r[2] for r in res) / len(res)
