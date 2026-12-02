"""Tamper evaluation on synthetic forgeries made from real H-DIBCO scans.
A: blind SIFT copy-move detector.  B: fragile watermark (archived documents)."""
import sys, glob, os, cv2, numpy as np, pandas as pd
sys.path.insert(0, '.')
from sklearn.metrics import roc_auc_score
from papertrail import forge, tamper

D = os.environ.get('PAPERTRAIL_DATA', 'data/suite/data')
names = sorted(os.path.basename(f)[:-4] for f in glob.glob(D + '/images/*.png'))
test = [n for n in names if n[:4] in ('2016', '2018')][:int(sys.argv[1]) if len(sys.argv) > 1 else 8]
def load(n, maxside=1800):
    im = cv2.imread(f'{D}/images/{n}.png'); s = maxside / max(im.shape[:2])
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
rng = np.random.default_rng(7)
kinds = {
    'Splice (foreign scan)': lambda im, dn: forge.splice(im, dn, rng, False),
    'Splice (colour-matched)': lambda im, dn: forge.splice(im, dn, rng, True),
    'Copy-move (exact)': lambda im, dn: forge.copy_move(im, rng, False),
    'Copy-move (noise+gain)': lambda im, dn: forge.copy_move(im, rng, True),
    'Re-inked (dE=15)': lambda im, dn: forge.ink_swap(im, rng, 15),
    'Re-inked (dE=6)': lambda im, dn: forge.ink_swap(im, rng, 6),
}
KEY = b'eval-key'
A, B, fa_blind, fa_wm = [], [], [], []
for k, n in enumerate(test):
    im = load(n); donor = load(test[(k + 3) % len(test)])
    heat0, _, reg0 = tamper.analyse(im); fa_blind.append(len(reg0) > 0)
    wm = tamper.embed_watermark_color(im, KEY); fa_wm.append(bool(tamper.verify_watermark_color(wm, KEY).any()))
    for name, fn in kinds.items():
        # ---- A: blind copy-move detector (only copy-move forgeries are in its scope)
        if name.startswith('Copy-move'):
            o = fn(im, donor)
            if o is not None:
                f, gt = o; heat, _, reg = tamper.analyse(f)
                sel = np.random.default_rng(0).choice(gt.size, 60000, replace=False)
                pred = heat > 0.5; tp = (pred & gt).sum(); pr = tp / max(pred.sum(), 1); rc = tp / max(gt.sum(), 1)
                A.append({'forgery': name, 'pixel_AUC': roc_auc_score(gt.ravel()[sel], heat.ravel()[sel]),
                          'pixel_F1': 200 * pr * rc / max(pr + rc, 1e-9), 'detected': any(
                              gt[r['box'][1]:r['box'][1] + r['box'][3], r['box'][0]:r['box'][0] + r['box'][2]].mean() > 0.1 for r in reg)})
        # ---- B: watermark on the archived (padded, colour) image
        wmi = wm.copy()
        o = fn(wmi, donor if donor.shape == wmi.shape else cv2.resize(donor, (wmi.shape[1], wmi.shape[0])))
        if o is None: continue
        f, gt = o
        ys, xs = np.nonzero(gt); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        comp = wm.copy(); comp[y0:y1, x0:x1] = f[y0:y1, x0:x1]   # edit confined to the forged region
        changed = (comp != wm).any(-1)
        bad = tamper.verify_watermark_color(comp, KEY)
        true_blocks = np.add.reduceat(np.add.reduceat(changed, np.arange(0, changed.shape[0], 16), 0), np.arange(0, changed.shape[1], 16), 1) > 0
        B.append({'forgery': name, 'detected': bool(bad.any()) if true_blocks.any() else None,
                  'block_recall': float((bad & true_blocks).sum() / max(true_blocks.sum(), 1)),
                  'block_precision': float((bad & true_blocks).sum() / max(bad.sum(), 1)),
                  'changed_blocks': int(true_blocks.sum())})
    print(n, flush=True)
dfa = pd.DataFrame(A); dfb = pd.DataFrame(B).dropna(subset=['detected'])
sa = dfa.groupby('forgery').agg(images=('pixel_AUC', 'count'), detection_rate=('detected', 'mean'), pixel_AUC=('pixel_AUC', 'mean'), pixel_F1=('pixel_F1', 'mean'))
sb = dfb.groupby('forgery').agg(images=('detected', 'count'), detection_rate=('detected', 'mean'), block_recall=('block_recall', 'mean'), block_precision=('block_precision', 'mean'))
print('A. Blind copy-move detector'); print(sa.round(3)); print('false alarms on pristine scans: %.2f' % np.mean(fa_blind))
print('B. Fragile watermark (archived colour pages)'); print(sb.round(3)); print('false alarms on untouched archived pages: %.2f' % np.mean(fa_wm))
sa.round(3).to_csv('results/tamper_blind_summary.csv'); sb.round(3).to_csv('results/tamper_watermark_summary.csv')
