"""Official-style DIBCO metrics. Images are boolean arrays where True = text (foreground)."""
import numpy as np
from scipy.ndimage import convolve


def f_measure(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 100.0 * 2 * p * r / max(p + r, 1e-12)


def psnr(pred, gt):
    mse = np.mean(pred.astype(np.float64) != gt.astype(np.float64))
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return 100.0 * inter / max(union, 1)


def _drd_weights():
    idx = np.arange(-2, 3)
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    d = np.sqrt(yy ** 2 + xx ** 2)
    w = np.where(d == 0, 0.0, 1.0 / np.where(d == 0, 1, d))
    return w / w.sum()


_W = _drd_weights()


def drd(pred, gt):
    """Distance Reciprocal Distortion (Lu et al.), lower is better."""
    g = gt.astype(np.float32)
    flipped = np.argwhere(pred != gt)
    if len(flipped) == 0:
        return 0.0
    gp = np.pad(g, 2, mode="edge")
    total = 0.0
    chunk = 20000
    for s in range(0, len(flipped), chunk):
        ys, xs = flipped[s:s + chunk].T
        wins = np.stack([gp[ys + dy, xs + dx] for dy in range(5) for dx in range(5)], axis=1).reshape(-1, 5, 5)
        pv = pred[ys, xs].astype(np.float32)[:, None, None]
        total += (np.abs(wins - pv) * _W[None]).sum()
    h, w = gt.shape
    hh, ww = h // 8 * 8, w // 8 * 8
    blocks = g[:hh, :ww].reshape(hh // 8, 8, ww // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    nubn = max(int(((blocks.min(1) != blocks.max(1))).sum()), 1)
    return float(total / nubn)


def all_metrics(pred, gt):
    return {"FM": f_measure(pred, gt), "PSNR": psnr(pred, gt), "DRD": drd(pred, gt), "IoU": iou(pred, gt)}
