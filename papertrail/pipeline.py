"""End-to-end PaperTrail pipeline: restore -> binarise -> OCR -> tamper analysis -> archive."""
import os
import time

import cv2
import joblib
import numpy as np

from . import archive, ocr, restore, tamper
from .binarize import PaperTrailBinarizer, otsu

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "binarizer.joblib")
WATERMARK_KEY = os.environ.get("PAPERTRAIL_KEY", "change-me").encode()


class PaperTrail:
    def __init__(self, model_path=MODEL_PATH, threshold=0.8, gate=0.9):
        self.threshold = threshold
        self.gate = gate  # skip clearly-paper pixels in the classifier (speed); None = classify every pixel
        self.model = joblib.load(model_path) if os.path.exists(model_path) else None

    def binarise(self, bgr):
        if self.model is None:  # fall back to classical method if no trained model is present
            return otsu(bgr)
        return self.model.predict(bgr, gate=self.gate)

    def process(self, img_bgr, run_ocr=True, run_tamper=True):
        t0 = time.time()
        gray, st = restore.restore_document(img_bgr)
        page = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        colour_page = st["illumination"]
        ink = self.binarise(colour_page)
        res = {"stages": st, "restored": gray, "ink_mask": ink}
        if run_ocr:
            lines = ocr.ocr_lines_detailed(gray, ink=ink)
            res["lines"] = lines  # per-line text + confidence, low_conf lines should be highlighted in the UI
            res["text"] = "\n".join(l["text"] for l in lines)
        if run_tamper:
            heat, maps, regions = tamper.analyse(colour_page)
            res.update(heat=heat, tamper_maps=maps, regions=regions)
        blob = archive.pack_document(ink, colour_page)
        res["archive_bytes"] = blob
        res["compression"] = {"original_bytes": int(img_bgr.nbytes), "archive_bytes": len(blob),
                              "ratio_vs_raw": img_bgr.nbytes / len(blob)}
        res["watermarked"] = tamper.embed_watermark_color(colour_page, WATERMARK_KEY)
        res["seconds"] = time.time() - t0
        return res
