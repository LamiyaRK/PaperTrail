"""Tamper detection: (1) fragile block watermark with exact localisation, (2) blind forensic detectors."""
import hashlib
import hmac

import cv2
import numpy as np
import pywt
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .features import normalise

BLOCK = 16


# =============== 1. fragile watermark (for documents archived by PaperTrail) ===============
def _block_digest(key, idx, block):
    msb = (block & 0xFE).tobytes()
    return hashlib.sha256(hmac.new(key, idx.to_bytes(4, "big") + msb, hashlib.sha256).digest()).digest()


def pad_to_block(gray):
    h, w = gray.shape
    return np.pad(gray, ((0, (-h) % BLOCK), (0, (-w) % BLOCK)), mode="edge")


def embed_watermark(gray, key):
    """Hide an HMAC of each 16x16 block (its own 7 MSB planes + position) in that block's 256 LSBs."""
    g = pad_to_block(gray).copy()
    H, W = g.shape
    idx = 0
    for y in range(0, H, BLOCK):
        for x in range(0, W, BLOCK):
            blk = g[y:y + BLOCK, x:x + BLOCK]
            bits = np.unpackbits(np.frombuffer(_block_digest(key, idx, blk), np.uint8)).reshape(BLOCK, BLOCK)
            g[y:y + BLOCK, x:x + BLOCK] = (blk & 0xFE) | bits
            idx += 1
    return g


def verify_watermark(gray, key):
    """Return a boolean block grid: True where the block no longer matches its embedded signature."""
    g = pad_to_block(gray)
    H, W = g.shape
    bad = np.zeros((H // BLOCK, W // BLOCK), bool)
    idx = 0
    for by, y in enumerate(range(0, H, BLOCK)):
        for bx, x in enumerate(range(0, W, BLOCK)):
            blk = g[y:y + BLOCK, x:x + BLOCK]
            bits = np.unpackbits(np.frombuffer(_block_digest(key, idx, blk), np.uint8)).reshape(BLOCK, BLOCK)
            bad[by, bx] = not np.array_equal(blk & 1, bits)
            idx += 1
    return bad


def embed_watermark_color(img_bgr, key):
    """Per-channel watermark (distinct key per channel) so colour edits such as re-inking are caught too."""
    return np.dstack([embed_watermark(img_bgr[..., c], key + bytes([c])) for c in range(3)])


def verify_watermark_color(img_bgr, key):
    bad = None
    for c in range(3):
        b = verify_watermark(img_bgr[..., c], key + bytes([c]))
        bad = b if bad is None else (bad | b)
    return bad


def blocks_to_mask(bad, shape):
    m = np.kron(bad, np.ones((BLOCK, BLOCK), bool))
    return m[:shape[0], :shape[1]]


# =============== 2. blind forensic detectors (no prior archive needed) ===============
def _blockify(a, b):
    h, w = a.shape[:2]
    return h // b, w // b


def noise_inconsistency(img_bgr, block=32, scale=8.0):
    """Paper-noise and paper-tint inconsistency: spliced content carries another scan's noise/tint statistics."""
    norm, gray = normalise(img_bgr)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    g = gray.astype(np.float32)
    h, w = g.shape
    hh, ww = h // 2 * 2, w // 2 * 2
    _, (_, _, hd) = pywt.dwt2(g[:hh, :ww], "haar")
    hd = cv2.resize(np.abs(hd), (w, h), interpolation=cv2.INTER_NEAREST)
    paper = ~ndi.binary_dilation(norm < 0.85, iterations=4)
    nb_y, nb_x = h // block, w // block
    feat_n = np.full((nb_y, nb_x), np.nan, np.float32); feat_t = np.full((nb_y, nb_x, 2), np.nan, np.float32)
    for by in range(nb_y):
        for bx in range(nb_x):
            sl = (slice(by * block, (by + 1) * block), slice(bx * block, (bx + 1) * block))
            m = paper[sl]
            if m.mean() < 0.4:
                continue
            feat_n[by, bx] = np.log(np.median(hd[sl][m]) / 0.6745 + 1e-3)
            feat_t[by, bx] = [np.median(lab[sl][..., 1][m]), np.median(lab[sl][..., 2][m])]

    def robust_z(a):
        v = a[~np.isnan(a)]
        if len(v) < 8:
            return np.zeros_like(a)
        med = np.median(v); mad = 1.4826 * np.median(np.abs(v - med)) + 1e-3
        z = np.abs(a - med) / mad
        return np.nan_to_num(z, nan=0.0)

    zn = robust_z(feat_n)
    zt = np.maximum(robust_z(feat_t[..., 0]), robust_z(feat_t[..., 1]))
    z = np.maximum(zn, zt)
    z = ndi.uniform_filter(z, size=2, mode="nearest")
    full = cv2.resize(z.astype(np.float32), (nb_x * block, nb_y * block), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((h, w), np.float32); out[:full.shape[0], :full.shape[1]] = full
    return np.clip(out / scale, 0, 1)


def copy_move(img_bgr, min_votes=100, min_shift=40, ratio=0.6, tol=3, return_stats=False):
    """SIFT self-matching with shift-vector voting: a pasted region yields many matches sharing one shift."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    norm, _ = normalise(img_bgr)
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02)
    kp, des = sift.detectAndCompute((norm * 255).astype(np.uint8), None)
    out = np.zeros(gray.shape, np.float32)
    if des is None or len(kp) < 20:
        return (out, 0) if return_stats else out
    pts = np.array([k.pt for k in kp], np.float32)
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des, des, k=3)
    shifts, src, dst = [], [], []
    for m in knn:
        if len(m) < 3:
            continue
        m2, m3 = m[1], m[2]  # m[0] is the keypoint itself
        if m2.distance < ratio * m3.distance:
            v = pts[m2.trainIdx] - pts[m2.queryIdx]
            if np.hypot(*v) >= min_shift:
                shifts.append(v); src.append(m2.queryIdx); dst.append(m2.trainIdx)
    if len(shifts) < min_votes:
        return (out, 0) if return_stats else out
    shifts = np.array(shifts)
    best = 0
    for i, v in enumerate(shifts):
        close = np.hypot(*(shifts - v).T) <= tol
        close |= np.hypot(*(shifts + v).T) <= tol  # mirrored pair (j -> i) votes for the same relation
        best = max(best, int(close.sum()))
        if close.sum() >= min_votes:
            for idx in (src[i], dst[i]):
                cv2.circle(out, tuple(int(c) for c in pts[idx]), 14, 1.0, -1)
    out = cv2.GaussianBlur(out, (0, 0), 3)
    return (out, best) if return_stats else out


def ink_inconsistency(img_bgr, scale=8.0):
    """Flag handwriting components whose ink colour deviates from the page's dominant pen."""
    norm, gray = normalise(img_bgr)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ink = norm < 0.72
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    lab_cc, n = ndi.label(ink)
    if n < 10:
        return np.zeros(gray.shape, np.float32)
    darkest = ink & (norm < np.percentile(norm[ink], 45))  # core ink pixels, away from anti-aliased edges
    idx = np.arange(1, n + 1)
    cnt = ndi.sum(darkest, lab_cc, idx)
    feats = np.stack([ndi.sum(lab[..., c] * darkest, lab_cc, idx) / np.maximum(cnt, 1) for c in (0, 1, 2)], 1)
    valid = cnt >= 6
    if valid.sum() < 10:
        return np.zeros(gray.shape, np.float32)
    med = np.median(feats[valid], 0)
    mad = 1.4826 * np.median(np.abs(feats[valid] - med), 0) + 1.0
    z = np.abs(feats - med) / mad
    score = np.where(valid, np.max(z[:, 1:], axis=1), 0)  # chroma (a*, b*) is stable across lighting
    comp = np.concatenate([[0], np.clip(score / scale, 0, 1)])
    m = comp[lab_cc].astype(np.float32)
    return cv2.GaussianBlur(cv2.dilate(m, np.ones((9, 9), np.uint8)), (0, 0), 3)


def analyse(img_bgr, experimental=False, copy_move_votes=100):
    """Blind analysis. By default only the validated copy-move detector runs.

    The noise/tint and ink-colour detectors failed validation on real scans (scores inside forged regions were
    indistinguishable from natural variation), so they are only included when experimental=True.
    """
    maps = {"copy-move": copy_move(img_bgr, min_votes=copy_move_votes)}
    if experimental:
        maps["noise/tint"] = noise_inconsistency(img_bgr, scale=1000.0)
        maps["ink colour"] = ink_inconsistency(img_bgr, scale=1000.0)
    heat = np.maximum.reduce(list(maps.values()))
    mask = (heat > 0.5).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    regions = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 400:
            continue
        kinds = {k: float(m[lab == i].mean()) for k, m in maps.items()}
        regions.append({"box": [int(x), int(y), int(w), int(h)], "score": float(heat[lab == i].max()),
                        "reason": max(kinds, key=kinds.get)})
    return heat, maps, sorted(regions, key=lambda r: -r["score"])
