"""Bangla + English OCR with line-level output. Engine: EasyOCR (bn+en) when installed, Tesseract LSTM otherwise (see recognisers.py)."""
import os
import re

import cv2
import numpy as np
import pytesseract

import shutil

from . import recognisers

# tessdata folder: next to the project root by default, independent of the folder you start Python from
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_best = os.path.join(_ROOT, "tessdata_best")
# Order: env var > tessdata_best (more accurate, run scripts/get_best_models.sh) > tessdata (fast, shipped)
TESSDATA = os.path.abspath(os.environ.get(
    "PAPERTRAIL_TESSDATA",
    _best if os.path.exists(os.path.join(_best, "ben.traineddata")) else os.path.join(_ROOT, "tessdata")))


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


def find_rules(ink):
    """Long thin straight lines (table rules, page borders): morphological opening with page-sized line kernels.
    Kernels are long (30% of width, 15% of height) so a Bangla headline (matra) over one word is never mistaken
    for a rule."""
    u8 = ink.astype(np.uint8)
    H, W = u8.shape
    hl = cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((1, max(30, int(0.3 * W))), np.uint8))
    vl = cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((max(30, int(0.15 * H)), 1), np.uint8))
    return (hl | vl) > 0


def _split(ink):
    """(rules, ink without rules, blob mask). Rules are cut out first so that glyphs touching a rule are not
    swallowed with it into one big connected component."""
    ink = ink.astype(bool)
    rules = find_rules(ink)
    rest = ink & ~(cv2.dilate(rules.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    H, W = ink.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=8)
    w, h, a = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_AREA]
    bad = (h > 0.12 * H) | (a > 0.02 * H * W) | (a < 6) | (w > 0.5 * W)   # stamps, logos, photos, specks
    bad[0] = False
    return rules, rest, bad[lab]


def clean_ink(ink):
    """Ink mask with table rules, borders, stamps and big logos removed (text glyphs touching a rule are kept)."""
    rules, rest, blobs = _split(ink)
    return rest & ~blobs


def erase_clutter(gray, ink):
    """Remove rules (inpaint, so strokes crossing a rule are reconstructed) and blobs (paint white) from the gray page
    so they cannot disturb OCR of the text lines they touch or cross."""
    rules, rest, blobs = _split(ink)
    if not rules.any() and not blobs.any():
        return gray
    out = gray.copy()
    if rules.any():
        m = cv2.dilate(rules.astype(np.uint8), np.ones((3, 3), np.uint8))
        out = cv2.inpaint(out, m, 3, cv2.INPAINT_TELEA)
    if blobs.any():
        out[cv2.dilate(blobs.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 255
    return out


def segment_lines(gray, min_height=12, ink=None):
    """Text-line segmentation by horizontal projection profile.
    If a learned ink mask is given it is used (after clean_ink); otherwise Otsu on the flattened gray image."""
    if ink is None:
        _, ink_u8 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink = ink_u8 > 0
    ink = clean_ink(ink)
    prof = cv2.GaussianBlur(ink.sum(1).astype(np.float32).reshape(-1, 1), (1, 0), 2.0).ravel()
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


def ocr_text_conf(img, lang="ben+eng", psm=7):
    """OCR one image; returns (text, mean word confidence 0-100 or None, words) where words is a list of
    {"t": text, "x0": left, "x1": right} in the pixel coordinates of img."""
    d = pytesseract.image_to_data(img, lang=lang, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for i, (t, c) in enumerate(zip(d["text"], d["conf"])):
        if t.strip():
            words.append({"t": t.strip(), "x0": int(d["left"][i]), "x1": int(d["left"][i] + d["width"][i])})
            try:
                c = float(c)
                if c >= 0:
                    confs.append(c)
            except ValueError:
                pass
    return " ".join(w["t"] for w in words), (float(np.mean(confs)) if confs else None), words


def _upscale(crop, target_h=64, max_scale=3.0):
    """Tesseract is much more accurate when text is ~30-40 px tall; small/blurry photos fall off a cliff below that."""
    h = crop.shape[0]
    sc = min(max_scale, max(1.0, target_h / max(h, 1)))
    if sc > 1.05:
        crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    return crop



# ---------- cleaning: keep only text that is really written on the page ----------
_BN = re.compile(r"[\u0980-\u09FF]")
_LAT = re.compile(r"[A-Za-z]")


def _is_letter(c):
    return c.isalnum() or "\u0980" <= c <= "\u09ff"   # Bengali vowel signs are not isalnum()


def _clean_tokens(toks, key=lambda t: t):
    """Drop punctuation-only tokens and lone single characters at the line ends."""
    toks = [t for t in toks if any(_is_letter(c) for c in key(t))]
    if len(toks) >= 3:
        while toks and len(key(toks[0])) == 1 and not key(toks[0]).isdigit() and key(toks[0]) not in "AIa":
            toks.pop(0)
        while toks and len(key(toks[-1])) == 1 and not key(toks[-1]).isdigit() and key(toks[-1]) not in "AIa":
            toks.pop()
    return toks


def _latin_dominant(t):
    return len(_LAT.findall(t)) > 2 * len(_BN.findall(t))


def clean_text(text):
    """Drop stray symbols and, on Latin-dominant lines, stray Bengali glyphs that come from smudges/wood/ruled lines."""
    t = _BN.sub(" ", text) if _latin_dominant(text) else text   # English line: Bengali glyphs here are noise
    return " ".join(_clean_tokens(t.split()))


def clean_words(words, raw_text):
    """Same cleaning for word boxes (keeps x positions, which the layout export needs)."""
    if _latin_dominant(raw_text):
        words = [dict(w, t=_BN.sub("", w["t"])) for w in words]
    return _clean_tokens([w for w in words if w["t"].strip()], key=lambda w: w["t"])


def is_junk(text, conf):
    """True for lines that are not text: ruled-line / wood-grain / stamp noise."""
    chars = [c for c in text if not c.isspace()]
    if len(chars) < 2:
        return True
    letters = sum(_is_letter(c) for c in chars)
    if letters / len(chars) < 0.6:
        return True
    words = text.split()
    if len(words) >= 3 and sum(len(w) == 1 for w in words) / len(words) > 0.5:
        return True
    if conf is not None and (conf < 25 or (conf < 45 and letters < 15)):
        return True
    return False


def bengali_share(lines, min_conf=65):
    """Share of confidently read letters that are Bengali (decides whether the page needs the Bengali model)."""
    bn = lat = 0
    for l in lines:
        if l.get("conf") is not None and l["conf"] >= min_conf:
            bn += len(_BN.findall(l["text"])); lat += len(_LAT.findall(l["text"]))
    return bn / max(1, bn + lat)


def _ocr_lines_raw(gray, lang="ben+eng", pad=10, ink=None, low_conf=60):
    """OCR every segmented line separately. Returns a list of dicts: box, text, conf, low_conf (bool).
    Lines whose first pass is empty or low-confidence are retried with other page-segmentation modes and the
    most confident result is kept."""
    out = []
    if ink is None:
        _, u8 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink = u8 > 0
    lines = segment_lines(gray, ink=ink)
    gray = erase_clutter(gray, ink)
    for y0, y1 in lines:
        crop = gray[max(0, y0 - pad):y1 + pad]
        w0 = crop.shape[1]
        crop = _upscale(crop)
        sc = crop.shape[1] / float(w0)
        crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        best = None
        if recognisers.mode() == "easyocr":  # EasyOCR (Bangla + English) reads every line
            best = recognisers.recognise(crop)
        if best is None or not best[0]:  # Tesseract: the engine in tesseract/hybrid mode, the fallback otherwise
            best = ocr_text_conf(crop, lang, 7)
            if len(best[0]) < 3 or best[1] is None or best[1] < low_conf:
                for psm in (13, 6):
                    alt = ocr_text_conf(crop, lang, psm)
                    if alt[0] and (best[1] is None or (alt[1] or 0) > best[1]):
                        best = alt
            if recognisers.mode() == "hybrid" and (best[1] is None or best[1] < low_conf):
                alt = recognisers.recognise(crop)  # second opinion for weak lines
                if alt and alt[0] and (best[1] is None or alt[1] > best[1]):
                    best = alt
        text, conf = best[0], best[1]
        words = [{"t": w["t"], "x0": (w["x0"] - pad) / sc, "x1": (w["x1"] - pad) / sc}
                 for w in (best[2] if len(best) > 2 else [])]
        if text:
            out.append({"box": (int(y0), int(y1)), "text": text, "conf": conf, "words": words,
                        "low_conf": conf is None or conf < low_conf})
    return out


def ocr_lines_detailed(gray, lang="auto", pad=10, ink=None, low_conf=60, keep_junk=False):
    """Clean line-wise OCR. lang="auto": read with Bengali+English first; if the page turns out to be English only,
    read it again with the English model alone (no Bengali look-alike glyphs). Noise lines are dropped unless keep_junk."""
    if ink is None:
        _, u8 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink = u8 > 0
    first_lang = "ben+eng" if lang == "auto" else lang
    lines = _ocr_lines_raw(gray, first_lang, pad, ink, low_conf)
    if lang == "auto" and recognisers.mode() != "easyocr" and lines and bengali_share(lines) < 0.03:
        lines = _ocr_lines_raw(gray, "eng", pad, ink, low_conf)      # English-only page
    out = []
    for l in lines:
        l["raw_text"] = l["text"]
        if l.get("words"):
            l["words"] = clean_words(l["words"], l["raw_text"])
            l["text"] = " ".join(w["t"] for w in l["words"])
        else:
            l["text"] = clean_text(l["text"])
        if keep_junk or not is_junk(l["text"], l["conf"]):
            out.append(l)
    return out


def ocr_lines(gray, lang="ben+eng", pad=10, ink=None):
    """Plain-text version of ocr_lines_detailed (kept for backward compatibility)."""
    return "\n".join(l["text"] for l in ocr_lines_detailed(gray, lang, pad, ink))
