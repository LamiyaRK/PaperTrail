import os
"""Pixel-aligned restoration test (no geometry): PSNR/SSIM of shadow+blur+noise removal against the clean render."""
import sys, cv2, numpy as np, pandas as pd
sys.path.insert(0, '.')
from skimage.metrics import structural_similarity as ssim
from papertrail.synth import render_page, phone_photo
from papertrail import restore as R
rows = []
for s in range(10):
    page, truth, _ = render_page(seed=300 + s)
    h, w = page.shape[:2]
    for sig in (1.0, 1.8):
        photo, _ = phone_photo(page, seed=400 + s, blur=sig, perspective=False)
        H, W = photo.shape[:2]; oy, ox = (H - h) // 2, (W - w) // 2
        deg = cv2.cvtColor(photo[oy:oy + h, ox:ox + w], cv2.COLOR_BGR2GRAY)
        clean = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        flat = cv2.cvtColor(R.flatten_illumination(photo[oy:oy + h, ox:ox + w]), cv2.COLOR_BGR2GRAY)
        conds = {'Degraded photo': deg, 'Illumination flattening': flat,
                 '+ wavelet denoise': R.wavelet_denoise(flat),
                 '+ Wiener (true sigma) + denoise': R.wavelet_denoise(R.wiener_deblur(flat, sig, 0.03)),
                 '+ Wiener (fixed sigma 1.0) + denoise': R.wavelet_denoise(R.wiener_deblur(flat, 1.0, 0.03))}
        for k, im in conds.items():
            # compare after matching global gain (paper level differs between render and flattening)
            a = im.astype(np.float32); a = a * (np.median(clean) / max(np.median(a), 1))
            a = np.clip(a, 0, 255).astype(np.uint8)
            mse = np.mean((a.astype(float) - clean) ** 2)
            rows.append({'blur_sigma': sig, 'condition': k, 'PSNR': 10 * np.log10(255 ** 2 / mse), 'SSIM': ssim(a, clean)})
df = pd.DataFrame(rows); df.to_csv('results/photometric.csv', index=False)
print(df.groupby(['blur_sigma', 'condition'])[['PSNR', 'SSIM']].mean().round(3))
