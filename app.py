"""PaperTrail web app. Run: python app.py  ->  http://localhost:5000"""
import base64
import cv2
import numpy as np
from flask import Flask, request, jsonify, send_file, Response

from papertrail.archive import SearchIndex
from papertrail.pipeline import PaperTrail, WATERMARK_KEY
from papertrail import tamper, signature, export, steps as _steps, ocr as _ocr
import pytesseract

app = Flask(__name__, static_folder="static")
pt = PaperTrail()
index = SearchIndex()
docs = {}
extras = {}  # per document: restored gray page, archive bytes, OCR text (for PDF / signed bundle export)

def b64(img):
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf).decode()

@app.get("/")
def home():
    return send_file("static/index.html")

def _read(f):
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read that image file")
    return img

@app.post("/process")
def process():
    try:
        img = _read(request.files["file"])
    except Exception as e:
        return jsonify(error=str(e)), 400
    if max(img.shape[:2]) > 2200:
        s = 2200 / max(img.shape[:2]); img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    r = pt.process(img)
    name = f"doc_{len(docs) + 1}"; docs[name] = cv2.imencode(".png", r["watermarked"])[1].tobytes(); index.add(name, r["text"])
    extras[name] = {"restored": r["restored"], "archive": r["archive_bytes"], "text": r["text"], "lines": r.get("lines", [])}
    heat = cv2.applyColorMap((np.clip(r["heat"], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    over = cv2.addWeighted(cv2.cvtColor(r["restored"], cv2.COLOR_GRAY2BGR), 0.6, heat, 0.4, 0)
    deskewed = r["stages"].get("deskewed", img)
    try:
        extras[name]["steps"] = _steps.build_steps(r, over)
    except Exception as e:  # the steps view must never break normal processing
        print("steps view failed:", e); extras[name]["steps"] = []
    return jsonify(id=name, seconds=r["seconds"], text=r["text"], lines=[{"text": l["text"], "conf": l["conf"], "low_conf": l["low_conf"]} for l in r.get("lines", [])], regions=r["regions"], skew=float(r["stages"].get("skew_angle", 0.0)),
                   archive_kb=r["compression"]["archive_bytes"] / 1024, ratio=r["compression"]["ratio_vs_raw"],
                   images={"input": b64(deskewed), "restored": b64(r["restored"]), "ink": b64(((~r["ink_mask"]) * 255).astype(np.uint8)),
                           "suspicion": b64(over)})

@app.get("/download/<name>")
def download(name):
    if name not in docs:
        return jsonify(error="unknown document"), 404
    return Response(docs[name], mimetype="image/png")

@app.get("/steps/<name>")
def steps_view(name):
    """Every processing stage as an image, in order (loaded when the user opens the Processing steps tab)."""
    if name not in extras:
        return jsonify(error="unknown document"), 404
    return jsonify(steps=[{"title": s["title"], "method": s["method"], "image": b64(s["image"])}
                          for s in extras[name].get("steps", [])])

@app.get("/docx/<name>")
def docx_export(name):
    """Formatted Word document: headings, paragraphs and real tables rebuilt from the recognised lines."""
    if name not in extras:
        return jsonify(error="unknown document"), 404
    e = extras[name]
    data = export.to_docx(e["lines"], e["restored"].shape[1])
    return Response(data, mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": f"attachment; filename={name}.docx"})

@app.get("/pdf/<name>")
def pdf(name):
    """Searchable PDF: restored page image with an invisible Bangla/English text layer."""
    if name not in extras:
        return jsonify(error="unknown document"), 404
    data = pytesseract.image_to_pdf_or_hocr(extras[name]["restored"], lang="ben+eng", extension="pdf")
    return Response(data, mimetype="application/pdf", headers={"Content-Disposition": f"attachment; filename={name}.pdf"})

@app.get("/bundle/<name>")
def bundle(name):
    """Signed archive bundle (zip). Survives re-saving, unlike the pixel watermark."""
    if name not in extras:
        return jsonify(error="unknown document"), 404
    e = extras[name]
    return Response(signature.make_bundle(e["archive"], e["text"], WATERMARK_KEY, name), mimetype="application/zip",
                    headers={"Content-Disposition": f"attachment; filename={name}.ptbundle.zip"})

@app.post("/verify_bundle")
def verify_bundle():
    ok, reason = signature.verify_bundle(request.files["file"].read(), WATERMARK_KEY)
    return jsonify(ok=ok, reason=reason)

@app.post("/verify")
def verify():
    img = _read(request.files["file"])
    bad = tamper.verify_watermark_color(img, WATERMARK_KEY)
    mask = tamper.blocks_to_mask(bad, tamper.pad_to_block(img[..., 0]).shape)[: img.shape[0], : img.shape[1]]
    over = img.copy(); over[mask] = (0.5 * over[mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    return jsonify(tampered_blocks=int(bad.sum()), total_blocks=int(bad.size), overlay=b64(over))

@app.get("/search")
def search():
    return jsonify(index.search(request.args.get("q", "")))

if __name__ == "__main__":
    app.run(debug=False, port=5000)
