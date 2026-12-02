"""5-fold cross-validated benchmark on H-DIBCO 2014/2016/2018 (folds stratified by year, split by image)."""
import sys, glob, os, time, json, cv2, numpy as np, pandas as pd
sys.path.insert(0, '.')
from papertrail.binarize import BASELINES, PaperTrailBinarizer, postprocess
from papertrail.metrics import all_metrics

D = os.environ.get('PAPERTRAIL_DATA', 'data/suite/data')
OUT = 'results'; os.makedirs(f'{OUT}/oof', exist_ok=True)
names = sorted(os.path.basename(f)[:-4] for f in glob.glob(D + '/images/*.png'))
load = lambda n: (cv2.imread(f'{D}/images/{n}.png'), cv2.imread(f'{D}/gt/{n}_gt.bmp', 0) < 128)
fold_of = {n: int(n.split('_')[1]) % 5 for n in names}  # 10 images/year -> 2 per year per fold
folds = [int(a) for a in sys.argv[1:]] or range(5)
rows = []
for f in folds:
    tr = [n for n in names if fold_of[n] != f]; te = [n for n in names if fold_of[n] == f]
    t0 = time.time()
    data = [load(n) for n in tr]
    model = PaperTrailBinarizer().fit([d[0] for d in data], [d[1] for d in data])
    print(f'fold {f}: trained on {len(tr)} imgs in {time.time()-t0:.0f}s', flush=True)
    for n in te:
        im, gt = load(n)
        p1, p2 = model.predict_stages(im)
        cv2.imwrite(f'{OUT}/oof/{n}_p1.png', (p1 * 255).astype(np.uint8)); cv2.imwrite(f'{OUT}/oof/{n}_p2.png', (p2 * 255).astype(np.uint8))
        res = {}
        for k, fn in BASELINES.items(): res[k] = fn(im)
        for k, pred in res.items():
            rows.append({'image': n, 'year': n[:4], 'fold': f, 'method': k, **all_metrics(pred, gt)})
        print(n, {k: round(r['FM'], 1) for r in rows[-len(res):] for k in [r['method']]}, flush=True)
        pd.DataFrame(rows).to_csv(f'{OUT}/binarization_folds_{"_".join(map(str, folds))}.csv', index=False)
