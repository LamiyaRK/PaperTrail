# PaperTrail

Restore, read, verify and archive degraded university documents (certificates, transcripts, exam scripts, notices), with Bangla and English support.

Input: a bad photo or scan. Output: a flattened, straightened page, a clean ink mask, searchable Bangla/English text, an integrity-protected archive and (optionally) copy-paste warnings.

## Pipeline

```
photo -> page detection + perspective fix + deskew -> illumination flattening (+ optional Wiener deblur, wavelet denoise)
      -> learned ink/background classifier -> line segmentation + Bangla/English OCR (Tesseract)
      -> archive (run-length + Huffman text layer, low-res colour layer, per-block watermark) + full-text search
```

## Results (all numbers come from `results/`; reproduce with `scripts/`)

### 1. Binarisation on real degraded documents (the main result)
30 real handwritten documents (H-DIBCO 2014, 2016, 2018) with pixel-level ground truth. **5-fold cross-validation split by image**; the post-processing setting was selected on the other four folds only (the same setting won in every fold).

| Method | F-measure (%) | PSNR (dB) | DRD (lower better) | IoU (%) |
|---|---|---|---|---|
| **PaperTrail (single stage, shipped)** | **89.3** | **18.9** | **4.3** | **81.7** |
| PaperTrail (two stage) | 89.0 | 18.8 | 5.0 | 81.5 |
| Background-normalised Otsu | 83.2 | 16.9 | 9.3 | 73.4 |
| Sauvola | 78.4 | 16.0 | 10.3 | 67.8 |
| Otsu | 76.6 | 15.4 | 22.5 | 66.6 |
| Adaptive Gaussian | 74.9 | 13.8 | 17.3 | 61.5 |
| Niblack | 47.3 | 7.5 | 82.8 | 32.8 |

By year (PaperTrail / best classical): 2014: 95.1 / 92.3, 2016: 89.8 / 88.0, 2018: 82.9 / 69.3.
PaperTrail beats the best classical method on 25 of 30 images (paired Wilcoxon p = 0.00015). The second stage did not help, so the shipped model is single-stage. See `results/fig_qualitative.png` (out-of-fold predictions, including the failure case 2018_05, where faint lower text is missed).

Caveats: only 30 images; the hysteresis threshold (0.95) sits at the edge of the searched grid; not compared with published H-DIBCO competition entries.

### 2. Geometry and restoration (synthetic phone photos, ground truth known)
- Page detection: 10/10 pages found, mean corner error 0.43% of the page diagonal.
- Pixel-aligned photometric test (shadow + blur + noise), PSNR: degraded 20.3 dB -> illumination flattening 23.3 -> + Wiener deblur + wavelet denoise 25.5 (blur sigma 1.0). **SSIM falls with the Wiener step (0.875 -> 0.72)**, so deblur is off by default. The automatic blur-sigma estimator is unreliable and not used.

### 3. Bangla/English OCR (10 synthetic printed pages, Noto Sans Bengali + DejaVu, Tesseract `ben+eng`)

| Condition | Character error rate |
|---|---|
| Clean render (upper bound) | 0.9% |
| **PaperTrail: geometry fix + line-wise OCR** | **1.6%** |
| Naive grayscale + Otsu | 4.9% |
| Raw phone photo | 5.0% |
| PaperTrail restored image, plain Tesseract page mode | 5.8% |

Honest reading: the gain comes from page correction plus my own line segmentation (Tesseract's automatic layout dropped whole Bangla lines), not from the photometric restoration itself. The empty-line fallback was added after inspecting failures on these same pages, so 1.6% is slightly optimistic. Printed text only; handwritten Bangla is **not** evaluated.
Search (SQLite FTS5) precision was 1.0 on 5 queries; recall 0.33-1.0 (one query lost to OCR misreads).

### 4. Tamper detection (synthetic forgeries on real scans)
**A. Fragile watermark (documents archived by PaperTrail).** Each 16x16 block stores an HMAC of itself in its LSBs (51 dB PSNR, per channel). On 8 pages x 6 forgery types (two splices, two copy-moves, two re-inks): detection 100%, block-level localisation precision and recall 1.0, 0 false alarms on untouched pages. This is by construction (a hash check), so read it as *integrity verification*, not forgery detection: it only protects documents archived beforehand, any change (even legitimate) is flagged, JPEG destroys it, and it cannot tell whether a document was already forged before archiving.

**B. Blind copy-move detector (SIFT + shift voting).** Strength = number of matches in the strongest shift cluster:

| Document type | Pristine | Copy-move forged |
|---|---|---|
| Printed (6 pages) | 57-77 | 157-379 |
| Handwritten (10 pages) | mostly 0-6 (outliers 16, 86) | 3-274 |

Default `min_votes=100` gave no false alarms on this sample but catches only about half of handwritten copy-moves; `min_votes=8` caught 8/8 in the larger test (pixel AUC about 0.90) but flagged 3 of 8 pristine handwritten scans. The threshold was chosen from the same small sample used to report it.

**C. Failed and disabled:** the noise/tint and ink-colour detectors had no usable signal on real historical scans (scores inside forged regions matched natural variation, AUC about 0.5-0.69). They are kept behind `analyse(experimental=True)` and should not be used.

### 5. Compression
Text layer (run-length + Huffman, lossless round trip verified): 12.0 KB vs 17.9 KB PNG vs 47.4 KB raw 1-bit on one page. Full archive of a 6.8 MB phone photo: about 26 KB. Single pages only, so no averages are claimed.

### 6. Speed
About 13 s per page on one CPU core with candidate gating (about 40 s without it; the boosted-tree prediction dominates). No GPU needed, but not real-time.

## Limitations
- Handwritten Bangla OCR was not tested; OCR evaluation is synthetic and printed.
- Models trained on 30 documents; expect lower scores on very different paper or ink.
- Blind forgery detection is limited to copy-move; splicing and re-inking are only caught via the watermark.
- Many steps use library functions (OpenCV, SciPy, PyWavelets, Tesseract). Written from scratch here: metrics, Sauvola/Niblack, line segmentation, skew estimation, Wiener deconvolution, run-length + Huffman codec, block watermark, copy-move voting. The classifier (gradient-boosted trees) is not a method from the DIP textbook.

## Run it
```bash
pip install -r requirements.txt        # plus system package: tesseract-ocr
./download_data.sh                     # dataset, Bangla/English OCR models, font
export PAPERTRAIL_DATA=data/suite/data PAPERTRAIL_FONT=data/fonts/NotoSansBengali.ttf PAPERTRAIL_TESSDATA=tessdata
python app.py                          # web UI at http://localhost:5000 (drag-and-drop, before/after slider, verify tab)
python scripts/benchmark_binarization.py 0 1 2 3 4   # ~40 min on 1 core, then:
python scripts/select_and_report.py
python scripts/eval_restoration_ocr.py 10; python scripts/eval_photometric.py; python scripts/eval_tamper.py 8
python scripts/train_final.py
```
Set `PAPERTRAIL_KEY` to your own watermark key; the default `change-me` is for demos only.

## Data credit
Images: H-DIBCO 2014/2016/2018 document image binarisation competitions (via the public mirror cloned by `download_data.sh`); check the competition terms before reuse. OCR models: Tesseract `tessdata_fast`. Font: Noto Sans Bengali (OFL). Reference text: Gonzalez & Woods, *Digital Image Processing*, 4th ed.

## Update: OCR and search improvements
- **Line crops are upscaled** (text height target ~64 px) before Tesseract. On a degraded copy of the demo page (0.35x, JPEG q30) CER fell from 61% to 19% (one synthetic page, so indicative only); clean page 1.9% -> 0.3% together with `tessdata_best`.
- **`tessdata_best` models** are used automatically if present: run `scripts/get_best_models.sh`.
- **Line segmentation uses the learned ink mask** (`clean_ink` removes table rules, borders, stamps and logos first).
- **Per-line confidence**: `ocr_lines_detailed` returns text, confidence and a `low_conf` flag; low-confidence lines are retried with other page-segmentation modes. `/process` now returns `lines` so the UI can highlight uncertain lines.
- **OCR-tolerant search**: FTS5 trigram index, NFC normalisation, and a trigram-overlap fuzzy fallback (e.g. "examnation" still finds "Examinations").
- `scripts/eval_ocr_real.py` computes CER on your own photos (`data/real/NAME.jpg` + `NAME.txt`). Do this before claiming anything about real documents.
- Fixed a bug in `app.py` (`/download/<name>` route argument mismatch).
- Still not solved: handwriting (Tesseract cannot read it; add a second recogniser for low-confidence lines).
- **Speed (about 3x faster):** the classifier now skips pixels that are clearly paper (`PaperTrail(gate=0.9)`; `gate=None` restores the old behaviour). Demo page: binarisation 26.1 s -> 5.7 s, whole pipeline 13.5 s, with 0 differing pixels. On four H-DIBCO images (707x1761 to 1064x2417 px) gate 0.9 gave identical masks while classifying 16-62% of pixels; gate 0.85 changed pixels on one image. Benchmark scripts still use the ungated path, so the reported 5-fold numbers are unchanged. Note that the final model was trained on all 30 images, so that 4-image check is in-sample and only shows gated == ungated, not accuracy on new data.
- **New exports:** searchable PDF (`/pdf/<id>`), signed bundle (`/bundle/<id>`, verified with `/verify_bundle`), optional EasyOCR second recogniser for weak lines (`PAPERTRAIL_ALT_OCR=easyocr`), unit tests (`python tests/test_basic.py`).
- **Clutter handling (tested on synthetic stress pages):** table rules and borders are now cut out of the ink mask first (long-line morphological opening), stamps/logos are removed, and the gray page is cleaned (rules inpainted, blobs whitened) before line OCR. First version removed whole connected components, which also deleted words touching a rule; fixed. On 5 synthetic pages with a page border, two table rules and a stamp (`scripts/eval_clutter.py`), mean CER: old pipeline 20.0%, Otsu + cleaning 2.7%, learned ink mask + cleaning 2.3%. Clean pages are unchanged (0.4-0.7%). Caveat: the clutter was drawn by us and is exactly what the cleaning targets, so real forms, hand-drawn boxes, coloured stamps with text, and handwriting over rules will do worse.

## Update: EasyOCR engine (Bangla + English)
- `pip install easyocr` (free, CPU is fine; first run downloads the `bn`+`en` models once). PaperTrail then uses it automatically (`PAPERTRAIL_OCR=auto`).
- Engines via `PAPERTRAIL_OCR`: `auto` (default), `easyocr`, `hybrid` (Tesseract first, EasyOCR for weak lines), `tesseract`. If EasyOCR is missing or fails, Tesseract is used.
- Not yet benchmarked here: run `python scripts/compare_engines.py data/real` on your own photos before claiming which engine is better.
- The searchable-PDF export still builds its text layer with Tesseract.
- **Formatted Word export (`/docx/<id>`, button "Word document (.docx)")**: headings, centred titles, paragraphs and real tables are rebuilt from the OCR word positions (`papertrail/export.py`). Low-confidence text is highlighted yellow. Needs `pip install python-docx`. Layout rules are heuristics: check multi-column pages and unruled tables by eye.
- Fixed route argument names in `app.py` (`/download/<name>`, `/pdf/<name>`, `/bundle/<name>`).
- **Processing steps tab** (`/steps/<id>`, `papertrail/steps.py`): click "Show processing steps" to walk through every DIP operation with its picture and a one-line method (input, page detection, perspective correction, deskew, illumination flattening, wavelet denoising, binarisation vs Otsu, clutter removal, line segmentation, recognition, tamper analysis). Back / Next / Play, arrow keys work.
