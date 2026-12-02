"""Stress test: synthetic pages with page border, table rules and a stamp, photographed. Compares line segmentation modes.
Run from the repo root: python scripts/eval_clutter.py   (needs data/fonts/NotoSansBengali.ttf, see download_data.sh)"""
import sys, os, cv2, numpy as np, time
sys.path.insert(0,'.')
from papertrail import synth, restore, ocr
from papertrail.pipeline import PaperTrail
from papertrail.synth import cer
pt=PaperTrail()
def clutter(page, seed):
    p=page.copy(); h,w=p.shape[:2]; rng=np.random.default_rng(seed)
    c=(60,55,60)
    cv2.rectangle(p,(25,25),(w-25,h-25),c,3)                       # page border
    cv2.line(p,(40,int(h*0.5)),(w-40,int(h*0.5)),c,2)              # long table rule
    cv2.line(p,(w//2,40),(w//2,int(h*0.5)),c,2)                    # vertical table rule
    cx,cy=w-170,h-170                                              # stamp: ring + filled star-ish blob
    cv2.circle(p,(cx,cy),95,(120,50,50),6); cv2.circle(p,(cx,cy),60,(120,50,50),4)
    cv2.circle(p,(cx,cy),22,(120,50,50),-1)
    return p
def run(page, seed, mode):
    ph=synth.phone_photo(page, seed=seed); ph=ph[0] if isinstance(ph,tuple) else ph
    gray,st=restore.restore_document(ph)
    if mode=="no-clean":
        orig=ocr.clean_ink; ocr.clean_ink=lambda m:m; oe=ocr.erase_clutter; ocr.erase_clutter=lambda g,i:g
        lines=ocr.ocr_lines_detailed(gray); ocr.clean_ink=orig; ocr.erase_clutter=oe
    elif mode=="otsu+clean":
        lines=ocr.ocr_lines_detailed(gray)
    else:
        ink=pt.binarise(st['illumination']) if True else None
        lines=ocr.ocr_lines_detailed(gray, ink=ink)
    return " ".join(l["text"] for l in lines), len(lines)
rows={}
for seed in range(5):
    page,gt,_=synth.render_page(seed=seed, n_lines=9)
    for tag,pg in (("clean page",page),("cluttered page",clutter(page,seed))):
        for mode in ("no-clean","otsu+clean","learned ink+clean"):
            t,n=run(pg,seed,mode)
            rows.setdefault((tag,mode),[]).append(cer(gt.replace("\n"," "),t))
    print("seed",seed,"done",flush=True)
for k,v in rows.items(): print(f"{k[0]:15s} {k[1]:18s} mean CER {100*np.mean(v):5.1f}%  per-seed {[round(100*x,1) for x in v]}")
