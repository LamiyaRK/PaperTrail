"""Synthetic forgeries with exact ground-truth masks (for evaluating tamper detectors)."""
import cv2
import numpy as np

from .features import normalise


def _ink_box(norm, rng, ph, pw, min_ink=0.05, tries=200, avoid=None):
    H, W = norm.shape
    for _ in range(tries):
        y = int(rng.integers(0, H - ph)); x = int(rng.integers(0, W - pw))
        if (norm[y:y + ph, x:x + pw] < 0.72).mean() < min_ink:
            continue
        if avoid is not None and abs(y - avoid[0]) < ph * 1.3 and abs(x - avoid[1]) < pw * 1.3:
            continue
        return y, x
    return None


def _blend(dst, patch, y, x, feather=2.5):
    ph, pw = patch.shape[:2]
    m = np.zeros(dst.shape[:2], np.float32); m[y:y + ph, x:x + pw] = 1
    m = cv2.GaussianBlur(m, (0, 0), feather)[..., None]
    canvas = np.zeros_like(dst, np.float32); canvas[y:y + ph, x:x + pw] = patch
    return np.clip(dst * (1 - m) + canvas * m, 0, 255).astype(np.uint8)


def _box_mask(shape, boxes, pad=2):
    m = np.zeros(shape[:2], bool)
    for y, x, h, w in boxes:
        m[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad] = True
    return m


def splice(img, donor, rng, color_match=False):
    H, W = img.shape[:2]
    ph, pw = int(0.12 * H), int(0.2 * W)
    dn, _ = normalise(donor)
    dd = _ink_box(dn, rng, min(ph, donor.shape[0] - 1), min(pw, donor.shape[1] - 1))
    if dd is None:
        return None
    patch = donor[dd[0]:dd[0] + ph, dd[1]:dd[1] + pw].astype(np.float32)
    patch = cv2.resize(patch, (pw, ph)) if patch.shape[:2] != (ph, pw) else patch
    n, _ = normalise(img)
    y = int(rng.integers(0, H - ph)); x = int(rng.integers(0, W - pw))
    if color_match:
        tgt = np.median(img[y:y + ph, x:x + pw].reshape(-1, 3), 0)
        src = np.median(patch.reshape(-1, 3), 0)
        patch = patch * (tgt / np.maximum(src, 1))
    return _blend(img, patch, y, x), _box_mask(img.shape, [(y, x, ph, pw)])


def copy_move(img, rng, jitter=False):
    H, W = img.shape[:2]
    ph, pw = int(0.12 * H), int(0.2 * W)
    n, _ = normalise(img)
    s = _ink_box(n, rng, ph, pw, min_ink=0.08)
    if s is None:
        return None
    d = None
    for _ in range(100):
        y = int(rng.integers(0, H - ph)); x = int(rng.integers(0, W - pw))
        if abs(y - s[0]) > ph * 1.3 or abs(x - s[1]) > pw * 1.3:
            d = (y, x); break
    if d is None:
        return None
    patch = img[s[0]:s[0] + ph, s[1]:s[1] + pw].astype(np.float32)
    if jitter:
        patch = patch * 0.97 + np.random.default_rng(int(rng.integers(1 << 30))).normal(0, 2.0, patch.shape)
    out = _blend(img, patch, d[0], d[1])
    return out, _box_mask(img.shape, [(d[0], d[1], ph, pw), (s[0], s[1], ph, pw)])


def ink_swap(img, rng, dE=10.0):
    """Re-ink one region with a different pen: shift ink chroma (a*, b*) by dE, keep lightness."""
    H, W = img.shape[:2]
    ph, pw = int(0.1 * H), int(0.15 * W)
    n, _ = normalise(img)
    s = _ink_box(n, rng, ph, pw, min_ink=0.06)
    if s is None:
        return None
    y, x = s
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    ink = (n[y:y + ph, x:x + pw] < 0.78).astype(np.float32)
    ink = cv2.GaussianBlur(ink, (0, 0), 0.8)
    ang = rng.uniform(0, 2 * np.pi)
    lab[y:y + ph, x:x + pw, 1] += ink * dE * np.cos(ang)
    lab[y:y + ph, x:x + pw, 2] += ink * dE * np.sin(ang)
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    mask = np.zeros((H, W), bool)
    mask[y:y + ph, x:x + pw] = cv2.dilate((n[y:y + ph, x:x + pw] < 0.78).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return out, mask
