"""Two-column synthetic pages: single-column line finding vs column-aware reading order.
Run from the repo root: python scripts/eval_columns.py  (needs data/fonts/NotoSansBengali.ttf, see download_data.sh)"""
import sys, cv2, numpy as np
sys.path.insert(0, '.')
from papertrail import synth, restore, ocr
from papertrail.synth import cer

def column(seed, w=720):
    page, gt, boxes = synth.render_page(seed=seed, n_lines=9, size=(w, 1000), font_px=22)
    keep = [i for i, b in enumerate(boxes) if b[2] < w - 12]       # lines clipped by the narrow column are
    for i, b in enumerate(boxes):                                  # painted out so ground truth stays exact
        if i not in keep:
            page[max(0, b[1] - 6):b[3] + 6, :] = page[0, 0]
    return page, [gt.split("\n")[i] for i in keep]

def run(mode, seed):
    a, ta = column(seed); b, tb = column(seed + 50)
    page = np.hstack([a, np.full((a.shape[0], 70, 3), a[0, 0], np.uint8), b])
    ph = synth.phone_photo(page, seed=seed)[0]
    gray, st = restore.restore_document(ph)
    if mode == "single-column":
        orig = ocr.split_columns; ocr.split_columns = lambda ink: [(0, ink.shape[1])]
        L = ocr.ocr_lines_detailed(gray); ocr.split_columns = orig
    else:
        L = ocr.ocr_lines_detailed(gray)
    gt = " ".join(ta + tb)                                          # reading order: left column, then right
    return cer(gt, " ".join(l["text"] for l in L))

for mode in ("single-column", "column-aware"):
    v = [run(mode, s) for s in range(4)]
    print(f"{mode:14s} mean CER {100*np.mean(v):5.1f}%  per-seed {[round(100*x,1) for x in v]}")
