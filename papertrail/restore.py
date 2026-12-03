"""Phone-photo restoration: page detection, perspective fix, deskew, illumination, deblur, denoise."""
import cv2
import numpy as np
import pywt

from .features import background


# ---------- geometry ----------
def order_corners(pts):
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)  # TL TR BR BL


def _detect_page_otsu(img_bgr):
    """Old detector: bright, large connected region -> min-area rectangle (fails when the table is as bright as the paper)."""
    h, w = img_bgr.shape[:2]
    s = 600.0 / max(h, w)
    small = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    L = cv2.GaussianBlur(lab[..., 0], (0, 0), 3)
    _, m = cv2.threshold(L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.15 * small.shape[0] * small.shape[1]:
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.01, 0.08, 15):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            quad = a.reshape(4, 2); break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    return order_corners(quad / s)


def _quad_from_mask(m, small_shape):
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    frac = cv2.contourArea(c) / float(small_shape[0] * small_shape[1])
    if frac < 0.2 or frac > 0.9:   # >0.9: the paper already fills the frame (a scan), nothing to crop
        return None
    hull = cv2.convexHull(c)
    rect = cv2.boxPoints(cv2.minAreaRect(hull))
    # a true 4-corner fit follows perspective (a phone held at an angle); the min-area rectangle is the safe
    # fallback for torn / curled / rounded edges where no clean quadrilateral exists
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.06, 11):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            quad = a.reshape(4, 2).astype(np.float32)
            if cv2.contourArea(quad) > 0.93 * cv2.contourArea(hull) and cv2.isContourConvex(quad.astype(np.int32)):
                return quad
            break
    return rect


def detect_page(img_bgr, shrink=0.025):
    """Find the sheet of paper in a photo (table, wood, desk around it) and return its 4 corners (TL TR BR BL),
    or None when the page already fills the picture / nothing sensible is found.
    GrabCut with colour models (seeded: centre = paper, border = background), so wood grain and shadows
    do not need to be darker than the paper. The result is shrunk a little so no background strip survives."""
    h, w = img_bgr.shape[:2]
    s = 500.0 / max(h, w)
    small = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    mask = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    mask[int(.12 * sh):int(.88 * sh), int(.12 * sw):int(.88 * sw)] = cv2.GC_PR_FGD
    mask[int(.35 * sh):int(.65 * sh), int(.35 * sw):int(.65 * sw)] = cv2.GC_FGD
    b = max(2, int(.02 * min(sh, sw)))
    mask[:b] = mask[-b:] = cv2.GC_BGD
    mask[:, :b] = mask[:, -b:] = cv2.GC_BGD
    try:
        cv2.grabCut(small, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
        m = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        quad = _quad_from_mask(m, small.shape)
    except cv2.error:
        quad = None
    if quad is None:
        return None
    c = order_corners(quad)
    centre = c.mean(0)
    c = centre + (c - centre) * (1.0 - 2 * shrink)   # pull the corners inwards
    return order_corners(c / s)



def rectify(img_bgr, corners, out_w=None):
    tl, tr, br, bl = corners
    wd = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    ht = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    W = int(out_w or wd); H = int(W * ht / wd)
    M = cv2.getPerspectiveTransform(corners, np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32))
    return cv2.warpPerspective(img_bgr, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def estimate_skew(gray, max_angle=15.0):
    """Projection-profile (discrete Radon) skew estimate: angle maximising row-sum variance of the ink map."""
    h, w = gray.shape
    gray = gray[int(.06 * h):int(.94 * h), int(.06 * w):int(.94 * w)]   # ignore the border: wood grain / edges bias the angle
    h, w = gray.shape
    s = 800.0 / max(h, w)
    g = cv2.resize(gray, None, fx=min(s, 1.0), fy=min(s, 1.0), interpolation=cv2.INTER_AREA)
    bgn = background(g, size=max(15, min(g.shape) // 8)).astype(np.float32)
    ink = np.clip(1.0 - g.astype(np.float32) / np.maximum(bgn, 1), 0, 1)
    ink = (ink > 0.12).astype(np.float32)
    hh, ww = ink.shape
    pad = np.zeros((int(hh * 1.5), int(ww * 1.5)), np.float32)
    oy, ox = (pad.shape[0] - hh) // 2, (pad.shape[1] - ww) // 2
    pad[oy:oy + hh, ox:ox + ww] = ink

    def score(a):
        M = cv2.getRotationMatrix2D((pad.shape[1] / 2, pad.shape[0] / 2), a, 1.0)
        r = cv2.warpAffine(pad, M, (pad.shape[1], pad.shape[0]), flags=cv2.INTER_LINEAR)
        p = r.sum(1)
        return float(np.var(np.diff(p)))

    coarse = np.arange(-max_angle, max_angle + 0.01, 1.0)
    best = coarse[int(np.argmax([score(a) for a in coarse]))]
    fine = np.arange(best - 1.0, best + 1.01, 0.1)
    return float(fine[int(np.argmax([score(a) for a in fine]))])


def rotate(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# ---------- photometric ----------
def flatten_illumination(img_bgr):
    """Homomorphic-style correction: divide each channel by its smooth background estimate."""
    out = np.empty_like(img_bgr)
    for c in range(3):
        bg = background(img_bgr[..., c]).astype(np.float32)
        out[..., c] = np.clip(img_bgr[..., c].astype(np.float32) / np.maximum(bg, 1) * 245, 0, 255).astype(np.uint8)
    return out


def wavelet_denoise(gray, wavelet="db4", level=2):
    """BayesShrink soft-thresholding of wavelet detail coefficients."""
    x = gray.astype(np.float32) / 255
    coeffs = pywt.wavedec2(x, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1][-1])) / 0.6745
    new = [coeffs[0]]
    for det in coeffs[1:]:
        sub = []
        for d in det:
            var = max(np.var(d) - sigma ** 2, 1e-12)
            t = sigma ** 2 / np.sqrt(var)
            sub.append(pywt.threshold(d, t, mode="soft"))
        new.append(tuple(sub))
    y = pywt.waverec2(new, wavelet)[: x.shape[0], : x.shape[1]]
    return np.clip(y * 255, 0, 255).astype(np.uint8)


def blur_level(gray):
    """Variance of Laplacian on a normalised copy (low = blurry)."""
    g = cv2.resize(gray, (800, int(800 * gray.shape[0] / gray.shape[1])), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def wiener_deblur(gray, sigma=1.2, K=0.02):
    """Frequency-domain Wiener deconvolution assuming an isotropic Gaussian PSF."""
    h, w = gray.shape
    x = gray.astype(np.float32) / 255
    pad = 16
    xp = np.pad(x, pad, mode="edge")
    H, W = xp.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    otf = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    Fx = np.fft.fft2(xp)
    G = np.conj(otf) / (np.abs(otf) ** 2 + K) * Fx
    y = np.real(np.fft.ifft2(G))[pad:pad + h, pad:pad + w]
    return np.clip(y * 255, 0, 255).astype(np.uint8)


def estimate_blur_sigma(gray):
    """Estimate Gaussian blur from edge-profile sharpness (maps Laplacian variance to a sigma)."""
    lv = blur_level(gray)
    return float(np.clip(2.6 - 0.9 * np.log10(max(lv, 1.0)), 0.0, 2.2))


def restore_document(img_bgr, do_geometry=True, do_deblur=False):
    """Full restoration pipeline. Returns the final grayscale/colour page and every intermediate stage."""
    stages = {"input": img_bgr}
    cur = img_bgr
    corners = None
    if do_geometry:
        corners = detect_page(cur)
        if corners is not None:
            cur = rectify(cur, corners)
        stages["rectified"] = cur
        ang = estimate_skew(cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY))
        if abs(ang) > 0.15:
            cur = rotate(cur, -ang)
        stages["deskewed"] = cur
        stages["skew_angle"] = ang
    cur = flatten_illumination(cur)
    stages["illumination"] = cur
    gray = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
    if do_deblur:
        sg = estimate_blur_sigma(gray)
        stages["blur_sigma"] = sg
        if sg > 0.6:
            gray = wiener_deblur(gray, sigma=sg, K=0.03)
    gray = wavelet_denoise(gray)
    stages["restored_gray"] = gray
    stages["corners"] = corners
    return gray, stages
