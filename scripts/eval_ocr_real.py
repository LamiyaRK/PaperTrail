"""CER on your own real photos. Put images in data/real/ as NAME.jpg|png with ground truth NAME.txt (UTF-8).
Usage: python scripts/eval_ocr_real.py [data/real]   (writes results/ocr_real.csv)"""
import sys, os, glob, unicodedata, cv2, csv
sys.path.insert(0, '.')
from papertrail import restore, ocr

def norm(s): return " ".join(unicodedata.normalize("NFC", s).split())
def lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]

d = sys.argv[1] if len(sys.argv) > 1 else "data/real"
rows = []
for f in sorted(glob.glob(d + "/*")):
    if f.lower().endswith((".jpg", ".jpeg", ".png")):
        gt_path = os.path.splitext(f)[0] + ".txt"
        if not os.path.exists(gt_path):
            continue
        gt = norm(open(gt_path, encoding="utf-8").read())
        gray, _ = restore.restore_document(cv2.imread(f))
        hyp = norm(" ".join(l["text"] for l in ocr.ocr_lines_detailed(gray)))
        cer = lev(gt, hyp) / max(1, len(gt))
        rows.append((os.path.basename(f), round(cer, 4)))
        print(f"{os.path.basename(f):30s} CER {cer*100:5.1f}%")
if rows:
    os.makedirs("results", exist_ok=True)
    csv.writer(open("results/ocr_real.csv", "w", newline="")).writerows([("image", "CER")] + rows)
    print("mean CER %.1f%%" % (100 * sum(r[1] for r in rows) / len(rows)))
else:
    print("no image+txt pairs found in", d)
