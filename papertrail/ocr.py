"""Bangla + English OCR (Tesseract LSTM models) with line-level output."""
import os

import cv2
import numpy as np
import pytesseract

import shutil

# tessdata folder: next to the project root by default, independent of the folder you start Python from
TESSDATA = os.path.abspath(os.environ.get(
    "PAPERTRAIL_TESSDATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tessdata")))


def _find_tesseract():
    """Locate tesseract even when the terminal's PATH does not include it (common on Windows)."""
    env = os.environ.get("TESSERACT_CMD")
    if env and os.path.exists(env):
        return env
    found = shutil.which("tesseract")
    if found:
        return found
    for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
              r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
              os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
              os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe"),
              os.path.expandvars(r"%PROGRAMDATA%\Tesseract-OCR\tesseract.exe")):
        if os.path.exists(p):
            return p
    return None


_cmd = _find_tesseract()
if _cmd:
    pytesseract.pytesseract.tesseract_cmd = _cmd


# Pass the language folder through the environment: quoting a --tessdata-dir option breaks on Windows,
# where the quote characters end up inside the path.
os.environ["TESSDATA_PREFIX"] = TESSDATA


def ocr_text(gray_or_bgr, lang="ben+eng", psm=6):
    cfg = f"--psm {psm}"
    return pytesseract.image_to_string(gray_or_bgr, lang=lang, config=cfg).strip()


def segment_lines(gray, min_height=12):
    """Text-line segmentation by horizontal projection profile of the (flattened, Otsu) ink map."""
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    prof = cv2.GaussianBlur((ink > 0).sum(1).astype(np.float32).reshape(-1, 1), (1, 0), 2.0).ravel()
    on = prof > max(2.0, 0.02 * prof.max())
    lines, start = [], None
    for y, v in enumerate(on):
        if v and start is None:
            start = y
        elif not v and start is not None:
            if y - start >= min_height:
                lines.append((start, y))
            start = None
    if start is not None and len(on) - start >= min_height:
        lines.append((start, len(on)))
    return lines


def ocr_lines(gray, lang="ben+eng", pad=10):
    """OCR every segmented line separately (psm 7) so Tesseract's page-layout analysis cannot drop lines."""
    out = []
    for y0, y1 in segment_lines(gray):
        crop = cv2.copyMakeBorder(gray[max(0, y0 - pad):y1 + pad], pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        txt = ocr_text(crop, lang=lang, psm=7)
        if len(txt) < 3:  # Tesseract's LSTM sometimes returns nothing for a line; raw-line mode recovers it
            txt = ocr_text(crop, lang=lang, psm=13)
        out.append(txt)
    return "\n".join(t for t in out if t)