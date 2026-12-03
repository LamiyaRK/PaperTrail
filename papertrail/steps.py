"""Step-by-step visualisation of the digital image processing pipeline (one picture per DIP operation)."""
import cv2
import numpy as np

from . import ocr

MAX_W = 1000


def _bgr(a):
    a = np.asarray(a)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) if a.ndim == 2 else a.copy()


def _fit(a, w=MAX_W):
    h0, w0 = a.shape[:2]
    if w0 <= w:
        return a
    return cv2.resize(a, (w, int(h0 * w / w0)), interpolation=cv2.INTER_AREA)


def _label(a, text):
    cv2.rectangle(a, (0, 0), (a.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(a, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return a


def build_steps(res, heat_overlay=None):
    """res: PaperTrail.process() result. Returns [{title, method, image(BGR uint8)}] in processing order."""
    st = res["stages"]
    out = []

    def add(title, method, img):
        out.append({"title": title, "method": method, "image": _fit(_bgr(img))})

    inp = st["input"]
    add("Input photo", "The original photo, resized to at most 2200 px. Shadows, a coloured background, perspective "
        "distortion and noise are all still present.", inp)

    corners = st.get("corners")
    if corners is not None:
        d = _bgr(inp)
        cv2.polylines(d, [corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 255), max(3, d.shape[1] // 250))
        add("Page detection", "GrabCut colour segmentation separates paper from table, then a 4-corner polygon "
            "(or min-area rectangle) is fitted to the paper region and shrunk 2.5% to drop edge strips.", d)
    else:
        add("Page detection", "No separate page found (the paper already fills the picture), so no cropping is done.", inp)

    add("Perspective correction", "A homography maps the 4 detected corners to a rectangle "
        "(cv2.getPerspectiveTransform + warpPerspective), flattening the keystone distortion and cropping the background.",
        st["rectified"])
    add("Deskew", f"Projection-profile (discrete Radon) search: the rotation angle that maximises the variance of "
        f"the row sums of the ink map. Estimated skew: {st.get('skew_angle', 0.0):.2f}°.", st["deskewed"])
    add("Illumination flattening", "Homomorphic-style correction: each colour channel is divided by its smooth "
        "background estimate (large median filter), I' = I / B x 245. Removes shadows and uneven light.", st["illumination"])
    gray = res["restored"]
    add("Wavelet denoising", "2-level db4 wavelet decomposition, BayesShrink soft thresholding of the detail "
        "coefficients, then reconstruction. Removes sensor noise while keeping stroke edges.", gray)

    ink = np.asarray(res["ink_mask"]).astype(bool)
    learned = _bgr(((~ink) * 255).astype(np.uint8))
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    o = _label(_bgr(otsu), "Classical Otsu")
    l = _label(learned.copy(), "PaperTrail learned classifier")
    if o.shape != l.shape:
        o = cv2.resize(o, (l.shape[1], l.shape[0]))
    add("Binarisation (ink / paper)", "Per-pixel gradient-boosted classifier on multi-scale, illumination-normalised "
        "features, with hysteresis thresholding. Left: global Otsu for comparison. Right: PaperTrail's ink mask.",
        np.hstack([o, l]))

    try:
        rules, rest, blobs = ocr._split(ink)
        c = _bgr(gray)
        c[cv2.dilate(rules.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (0, 0, 255)
        c[cv2.dilate(blobs.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (255, 120, 0)
        add("Clutter removal", "Morphological opening with long line kernels finds table rules and borders (red); "
            "connected-component size tests find stamps, logos and specks (blue). They are erased from the page "
            "before text recognition.", c)
    except Exception:
        pass

    lines = res.get("lines") or []
    W = gray.shape[1]
    seg = _bgr(gray)
    for ln in lines:
        y0, y1 = ln["box"]
        cv2.rectangle(seg, (2, y0), (W - 3, y1), (60, 180, 60), 2)
    add("Text-line segmentation", "Horizontal projection profile of the cleaned ink mask, smoothed with a Gaussian; "
        f"each run above threshold is one text line. {len(lines)} lines found.", seg)

    rec = _bgr(gray)
    for ln in lines:
        y0, y1 = ln["box"]
        col = (0, 140, 255) if ln.get("low_conf") else (60, 180, 60)
        words = ln.get("words") or [{"x0": 2, "x1": W - 3}]
        for w in words:
            cv2.rectangle(rec, (int(w["x0"]), y0), (int(w["x1"]), y1), col, 2)
    add("Text recognition", "Each line is upscaled and read by the OCR engine (Tesseract, or EasyOCR if installed) "
        "for Bangla + English. Green = confident, orange = low confidence (check by eye).", rec)

    if heat_overlay is not None:
        add("Tamper analysis", "SIFT keypoint matching with shift voting looks for copy-moved regions; the heat map "
            "marks suspicious areas. A fragile block watermark is added when the page is archived.", heat_overlay)
    return out
