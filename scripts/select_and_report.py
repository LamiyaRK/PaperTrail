"""Nested threshold selection on out-of-fold probability maps, then final tables/figures for binarisation.

For every fold f, the post-processing configuration is chosen using ONLY images from the other folds,
then applied to fold f. No test image influences its own threshold."""
import sys, glob, os, json, cv2, numpy as np, pandas as pd
sys.path.insert(0, '.')
from scipy.stats import wilcoxon
from papertrail.binarize import postprocess
from papertrail.metrics import f_measure, all_metrics

D = os.environ.get('PAPERTRAIL_DATA', 'data/suite/data')
names = sorted(os.path.basename(f)[:-4] for f in glob.glob(D + '/images/*.png'))
fold_of = {n: int(n.split('_')[1]) % 5 for n in names}
gt = {n: cv2.imread(f'{D}/gt/{n}_gt.bmp', 0) < 128 for n in names}
P = {(n, s): cv2.imread(f'results/oof/{n}_{s}.png', 0).astype(np.float32) / 255 for n in names for s in ('p1', 'p2')}

CFG = {f'thr={t:.2f}': ('thr', t) for t in np.arange(0.5, 0.96, 0.05)}
for hi in (0.85, 0.95):
    for lo in (0.6, 0.75):
        CFG[f'hyst hi={hi} lo={lo}'] = ('hyst', (hi, lo))
def apply(cfg, p):
    kind, v = CFG[cfg]
    return p >= v if kind == 'thr' else postprocess(p, hi=v[0], lo=v[1], min_area=10, smooth=0.7)

fm = {}
for s in ('p1', 'p2'):
    for n in names:
        for c in CFG:
            fm[(s, n, c)] = f_measure(apply(c, P[(n, s)]), gt[n])
    print('cached', s, flush=True)

rows, chosen = [], {}
for s, label in (('p1', 'PaperTrail stage 1'), ('p2', 'PaperTrail (two-stage)')):
    for f in range(5):
        train = [n for n in names if fold_of[n] != f]
        best = max(CFG, key=lambda c: np.mean([fm[(s, n, c)] for n in train]))
        chosen[(s, f)] = best
        for n in [n for n in names if fold_of[n] == f]:
            m = all_metrics(apply(best, P[(n, s)]), gt[n])
            rows.append({'image': n, 'year': n[:4], 'fold': f, 'method': label, **m})
df = pd.concat([pd.DataFrame(rows), pd.concat([pd.read_csv(f) for f in sorted(glob.glob('results/binarization_folds_*.csv'))]).drop_duplicates(['image', 'method'], keep='last')], ignore_index=True)
df.to_csv('results/binarization_all.csv', index=False)
summ = df.groupby('method').agg(FM=('FM', 'mean'), FM_std=('FM', 'std'), PSNR=('PSNR', 'mean'), DRD=('DRD', 'mean'), IoU=('IoU', 'mean')).sort_values('FM', ascending=False)
print(summ.round(2))
summ.round(3).to_csv('results/binarization_summary.csv')
print(df.pivot_table(index='method', columns='year', values='FM', aggfunc='mean').round(1))
print('chosen configs:', {f'{k[0]}-fold{k[1]}': v for k, v in chosen.items()})
best_base = summ.drop(index=[m for m in summ.index if m.startswith('PaperTrail')]).index[0]
a = df[df.method == 'PaperTrail (two-stage)'].sort_values('image')['FM'].values
b = df[df.method == best_base].sort_values('image')['FM'].values
print('best baseline:', best_base, '| paired Wilcoxon p =', wilcoxon(a, b).pvalue, '| wins', int((a > b).sum()), '/', len(a))
json.dump({'best_baseline': best_base, 'wilcoxon_p': float(wilcoxon(a, b).pvalue), 'wins': int((a > b).sum()), 'n': len(a),
           'chosen': {f'{k[0]}-fold{k[1]}': v for k, v in chosen.items()}}, open('results/binarization_stats.json', 'w'))
