"""Compare OCR engines (Tesseract vs EasyOCR vs hybrid) on your own photos.
Put images in data/real/ as NAME.jpg|png with ground truth NAME.txt (UTF-8).
Usage: python scripts/compare_engines.py [data/real]   (writes results/engine_compare.csv)"""
import sys, os, glob, csv, unicodedata, cv2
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
pairs = [(f, os.path.splitext(f)[0] + ".txt") for f in sorted(glob.glob(d + "/*"))
         if f.lower().endswith((".jpg", ".jpeg", ".png")) and os.path.exists(os.path.splitext(f)[0] + ".txt")]
if not pairs:
    sys.exit(f"no image+txt pairs found in {d}")
engines = ["tesseract", "easyocr", "hybrid"]
rows, tot = [], {e: [] for e in engines}
for f, g in pairs:
    gt = norm(open(g, encoding="utf-8").read())
    gray, _ = restore.restore_document(cv2.imread(f))
    row = [os.path.basename(f)]
    for e in engines:
        os.environ["PAPERTRAIL_OCR"] = e
        hyp = norm(" ".join(l["text"] for l in ocr.ocr_lines_detailed(gray)))
        cer = lev(gt, hyp) / max(1, len(gt)); tot[e].append(cer); row.append(round(cer, 4))
    rows.append(row); print(row)
print("mean CER:", {e: f"{100 * sum(v) / len(v):.1f}%" for e, v in tot.items()})
os.makedirs("results", exist_ok=True)
csv.writer(open("results/engine_compare.csv", "w", newline="")).writerows([["image"] + engines] + rows)
