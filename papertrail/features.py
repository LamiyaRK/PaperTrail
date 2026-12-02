"""Multi-scale, illumination-normalised pixel features for stroke/background classification."""
import cv2
import numpy as np


def _odd(n):
    n = int(n)
    return n if n % 2 else n + 1


def background(gray, size=None):
    """Estimate paper background with a large median filter on a downsampled copy (fast)."""
    h, w = gray.shape
    size = size or max(15, min(h, w) // 12)
    scale = 0.25 if max(h, w) > 1000 else 0.5
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    k = _odd(max(5, size * scale))
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.medianBlur(small, _odd(k))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)


def normalise(img_bgr):
    """Return illumination-flattened grayscale in [0,1] (1 = paper) and the Lab image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bg = background(gray).astype(np.float32)
    norm = np.clip(gray.astype(np.float32) / np.maximum(bg, 1.0), 0, 1.2)
    return np.clip(norm, 0, 1), gray


def _local_stats(x, sigma):
    m = cv2.GaussianBlur(x, (0, 0), sigma)
    v = cv2.GaussianBlur(x * x, (0, 0), sigma) - m * m
    return m, np.sqrt(np.maximum(v, 1e-6))


def compute_features(img_bgr, return_names=False):
    h, w = img_bgr.shape[:2]
    norm, gray = normalise(img_bgr)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    feats, names = [], []

    def add(name, arr):
        feats.append(arr.astype(np.float32)); names.append(name)

    add("norm", norm)
    add("gray", gray.astype(np.float32) / 255)
    for c, n in zip(range(3), "BGR"):
        ch = img_bgr[..., c].astype(np.float32)
        bgc = background(img_bgr[..., c]).astype(np.float32)
        add(f"chan_{n}", np.clip(ch / np.maximum(bgc, 1), 0, 1))
    # colour distance from paper colour (separates faded bleed-through from real ink)
    bgl = np.stack([background(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[..., c]) for c in range(3)], -1).astype(np.float32)
    add("dE", np.sqrt(((lab - bgl) ** 2).sum(-1)) / 100)
    add("dL", (bgl[..., 0] - lab[..., 0]) / 100)
    add("sat", hsv[..., 1] / 255)
    otsu_t, _ = cv2.threshold((norm * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    add("norm_minus_otsu", norm - otsu_t / 255.0)

    for s in (2, 5, 12, 30):
        m, sd = _local_stats(norm, s)
        add(f"mean_s{s}", m); add(f"std_s{s}", sd); add(f"z_s{s}", (norm - m) / sd)
        add(f"sauvola_s{s}", norm - m * (1 + 0.3 * (sd / 0.5 - 1)))
    for s in (1, 2, 4):
        add(f"dog_s{s}", cv2.GaussianBlur(norm, (0, 0), s) - cv2.GaussianBlur(norm, (0, 0), s * 2))
    # gradient and Hessian ridge features: handwriting strokes are dark ridges
    for s in (1.0, 2.0, 3.5):
        g = cv2.GaussianBlur(norm, (0, 0), s)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        add(f"grad_s{s}", np.hypot(gx, gy))
        hxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3); hyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
        hxy = cv2.Sobel(gx, cv2.CV_32F, 0, 1, ksize=3)
        tr = hxx + hyy; det = np.sqrt(np.maximum((hxx - hyy) ** 2 / 4 + hxy ** 2, 0))
        add(f"ridge_s{s}", tr / 2 + det)  # largest Hessian eigenvalue (positive on dark ridges)
        add(f"blob_s{s}", tr)
    n8 = (norm * 255).astype(np.uint8)
    for k in (5, 11, 21, 35):
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        add(f"blackhat_{k}", cv2.morphologyEx(n8, cv2.MORPH_BLACKHAT, se).astype(np.float32) / 255)
    # stroke-width style context: darkness density at larger scales
    dark = (norm < otsu_t / 255.0).astype(np.float32)
    for s in (4, 12):
        add(f"darkdens_s{s}", cv2.GaussianBlur(dark, (0, 0), s))
    F = np.stack(feats, -1)
    return (F, names) if return_names else F
