"""Synthetic Bangla/English phone photos -> restoration -> OCR. Geometry accuracy, character error rate, search retrieval."""
import sys, os, json, time, cv2, numpy as np, pandas as pd
sys.path.insert(0, '.')
from papertrail.synth import render_page, phone_photo, cer
from papertrail.restore import restore_document
from papertrail.ocr import ocr_text, ocr_lines
from papertrail.archive import SearchIndex

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
os.makedirs('results/ocr_samples', exist_ok=True)
rows, corner_err, idx = [], [], SearchIndex()
otsu = lambda g: cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
for s in range(N):
    page, truth, _ = render_page(seed=100 + s)
    photo, true_c = phone_photo(page, seed=200 + s)
    restored, st = restore_document(photo)
    raw = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    geo = cv2.cvtColor(st['deskewed'], cv2.COLOR_BGR2GRAY)
    runs = {
        'Clean render, Tesseract page mode (upper bound)': lambda: ocr_text(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)),
        'Raw photo, Tesseract page mode': lambda: ocr_text(raw),
        'Naive grayscale+Otsu, Tesseract page mode': lambda: ocr_text(otsu(raw)),
        'Raw photo, line-wise OCR': lambda: ocr_lines(raw),
        'PaperTrail restored, Tesseract page mode': lambda: ocr_text(restored),
        'PaperTrail restored, line-wise OCR': lambda: ocr_lines(restored),
    }
    for k, fn in runs.items():
        txt = fn()
        rows.append({'page': s, 'condition': k, 'CER': cer(truth, txt)})
        if k == 'PaperTrail restored, line-wise OCR':
            idx.add(f'page_{s}', txt)
    c = st['corners']
    if c is not None:
        corner_err.append(float(np.mean(np.linalg.norm(c - true_c, axis=1)) / np.hypot(*page.shape[:2][::-1]) * 100))
    print(s, {r['condition'][:22]: round(r['CER'], 3) for r in rows[-6:]}, flush=True)
    if s < 3:
        cv2.imwrite(f'results/ocr_samples/photo_{s}.jpg', photo); cv2.imwrite(f'results/ocr_samples/restored_{s}.png', restored)
df = pd.DataFrame(rows); df.to_csv('results/ocr_cer.csv', index=False)
summary = df.groupby('condition')['CER'].agg(['mean', 'median', 'std']).sort_values('mean')
print(summary.round(4)); summary.round(4).to_csv('results/ocr_summary.csv')
print('mean page-corner error: {:.2f} percent of page diagonal; pages detected {}/{}'.format(np.mean(corner_err), len(corner_err), N))
hits = []
for q in ['আর্কাইভে', 'শিক্ষার্থী', 'serial', 'examination', 'দায়িত্ব']:
    got = {n for n, _ in idx.search(q, 50)}
    exp = {f'page_{s}' for s in range(N) if q.lower() in render_page(seed=100 + s)[1].lower()}
    tp = len(got & exp)
    hits.append({'query': q, 'relevant': len(exp), 'retrieved': len(got), 'recall': tp / max(len(exp), 1), 'precision': tp / max(len(got), 1)})
sdf = pd.DataFrame(hits); print(sdf); sdf.to_csv('results/search_eval.csv', index=False)
json.dump({'corner_err_pct_diag': float(np.mean(corner_err)), 'n_detected': len(corner_err), 'n': N}, open('results/geometry.json', 'w'))
