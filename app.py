"""PaperTrail web app. Run: python app.py  ->  http://localhost:5000"""
import base64
import cv2
import numpy as np
from flask import Flask, request, jsonify, send_file, Response

from papertrail.archive import SearchIndex
from papertrail.pipeline import PaperTrail, WATERMARK_KEY
from papertrail import tamper

app = Flask(__name__, static_folder="static")
pt = PaperTrail()
index = SearchIndex()
docs = {}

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
    heat = cv2.applyColorMap((np.clip(r["heat"], 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    over = cv2.addWeighted(cv2.cvtColor(r["restored"], cv2.COLOR_GRAY2BGR), 0.6, heat, 0.4, 0)
    deskewed = r["stages"].get("deskewed", img)
    return jsonify(id=name, seconds=r["seconds"], text=r["text"], regions=r["regions"], skew=float(r["stages"].get("skew_angle", 0.0)),
                   archive_kb=r["compression"]["archive_bytes"] / 1024, ratio=r["compression"]["ratio_vs_raw"],
                   images={"input": b64(deskewed), "restored": b64(r["restored"]), "ink": b64(((~r["ink_mask"]) * 255).astype(np.uint8)),
                           "suspicion": b64(over)})

@app.get("/download/<name>")
def download(name):
    if name not in docs:
        return jsonify(error="unknown document"), 404
    return Response(docs[name], mimetype="image/png")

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
