"""Synthetic Bangla/English document pages and realistic phone-photo degradation (ground truth known)."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import os
BANGLA_FONT = os.environ.get("PAPERTRAIL_FONT", "data/fonts/NotoSansBengali.ttf")
ENGLISH_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

BN = [
    "ঢাকা বিশ্ববিদ্যালয়ের পরীক্ষা নিয়ন্ত্রকের দপ্তর",
    "এই মর্মে প্রত্যয়ন করা যাচ্ছে যে শিক্ষার্থী সফলভাবে স্নাতক পরীক্ষা সম্পন্ন করেছে।",
    "পরীক্ষার ফলাফল প্রকাশের তারিখ পনেরো জানুয়ারি দুই হাজার চব্বিশ।",
    "নথিটি ডিজিটাল আর্কাইভে সংরক্ষণের জন্য প্রস্তুত করা হয়েছে।",
    "সকল শিক্ষার্থীকে নির্ধারিত সময়ের মধ্যে আবেদনপত্র জমা দিতে হবে।",
    "গ্রন্থাগারের পুরোনো নথিপত্র সংরক্ষণ করা আমাদের দায়িত্ব।",
    "এই সনদপত্র কর্তৃপক্ষের স্বাক্ষর ও সিল ছাড়া বৈধ নয়।",
    "বিভাগীয় প্রধানের অনুমোদনক্রমে ফলাফল চূড়ান্ত করা হলো।",
]
EN = [
    "Office of the Controller of Examinations, University Registry",
    "This is to certify that the student has completed the examination.",
    "The result was published on 15 January 2024 under serial 20413.",
    "This document has been prepared for long term digital archiving.",
    "All applications must be submitted within the stipulated time.",
    "Preserving old library records is our shared responsibility.",
]


def _paper(h, w, rng):
    base = np.array([228, 238, 245], np.float32)  # BGR warm paper
    low = cv2.resize(rng.normal(0, 1, (h // 160 + 2, w // 160 + 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    grain = rng.normal(0, 1, (h, w)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 0.8)
    paper = base[None, None, :] + (low * 4 + grain * 3)[..., None]
    return np.clip(paper, 0, 255)


def render_page(seed=0, n_lines=12, size=(1240, 1000), font_px=34):
    """Return (page_bgr uint8, ground-truth text, bounding boxes per line)."""
    rng = np.random.default_rng(seed)
    h, w = size[1], size[0]
    paper = _paper(h, w, rng)
    fb = ImageFont.truetype(BANGLA_FONT, font_px)
    fe = ImageFont.truetype(ENGLISH_FONT, int(font_px * 0.9))
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    lines, boxes = [], []
    y = 70
    pool = [("bn", t) for t in BN] + [("en", t) for t in EN]
    order = rng.permutation(len(pool))
    for k in range(n_lines):
        lang, text = pool[order[k % len(pool)]]
        f = fb if lang == "bn" else fe
        d.text((70, y), text, font=f, fill=255)
        bb = d.textbbox((70, y), text, font=f)
        lines.append(text); boxes.append(bb)
        y += int(font_px * 2.0)
        if y > h - 80:
            break
    m = np.asarray(mask, np.float32) / 255
    ink = np.array([40, 35, 38], np.float32)
    page = paper * (1 - m[..., None]) + ink[None, None, :] * m[..., None]
    return np.clip(page, 0, 255).astype(np.uint8), "\n".join(lines), boxes


def phone_photo(page, seed=0, blur=None, noise=None, shadow=True, perspective=True, jpeg=None):
    """Simulate a hand-held photo: perspective + rotation on a table, uneven light, blur, noise, JPEG."""
    rng = np.random.default_rng(seed)
    h, w = page.shape[:2]
    H, W = int(h * 1.35), int(w * 1.35)
    table = np.stack([np.full((H, W), v, np.float32) for v in (60, 85, 120)], -1)
    table += cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 6)[..., None] * 10
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    ox, oy = (W - w) / 2, (H - h) / 2
    dst = src + np.array([ox, oy], np.float32)
    if perspective:
        j = rng.uniform(-0.05, 0.05, (4, 2)) * np.array([w, h])
        dst = dst + j.astype(np.float32)
        ang = np.deg2rad(rng.uniform(-5, 5)); c = np.array([W / 2, H / 2])
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        dst = ((dst - c) @ R.T + c).astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page.astype(np.float32), M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    cover = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
    cover = cv2.GaussianBlur(cover, (0, 0), 1.0)[..., None]
    img = warped * cover + table * (1 - cover)
    if shadow:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        a = rng.uniform(0, 2 * np.pi)
        grad = 1 - 0.30 * ((xx * np.cos(a) + yy * np.sin(a)) / max(H, W))
        cx, cy = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H
        blob = 1 - 0.28 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (0.18 * W) ** 2)))
        img = img * (grad * blob)[..., None]
    sig = rng.uniform(0.8, 1.8) if blur is None else blur
    if sig > 0:
        img = cv2.GaussianBlur(img, (0, 0), sig)
    nz = rng.uniform(4, 8) if noise is None else noise
    img = img + rng.normal(0, nz, img.shape) + rng.normal(0, nz / 3, (H, W, 1))
    img = np.clip(img, 0, 255).astype(np.uint8)
    q = int(rng.integers(40, 70)) if jpeg is None else jpeg
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img, cv2.perspectiveTransform(src[None], M)[0]  # true page corners in photo coords


def cer(ref, hyp):
    """Character error rate (Levenshtein / len(ref)) after whitespace normalisation."""
    a = " ".join(ref.split()); b = " ".join(hyp.split())
    if not a:
        return 0.0 if not b else 1.0
    prev = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        cur = np.empty_like(prev); cur[0] = i
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return float(prev[-1] / len(a))
