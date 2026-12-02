"""Binarisation: classical baselines plus the PaperTrail learned model (gradient boosting on multi-scale features)."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier

from .features import compute_features, normalise


# ---------------- classical baselines (implemented from scratch where simple) ----------------
def otsu(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return b > 0


def _integral_stats(g, win):
    g = g.astype(np.float64)
    r = win // 2
    gp = np.pad(g, r + 1, mode="reflect")
    s = gp.cumsum(0).cumsum(1); s2 = (gp ** 2).cumsum(0).cumsum(1)
    h, w = g.shape
    def box(a):
        return a[win:win + h, win:win + w] - a[:h, win:win + w] - a[win:win + h, :w] + a[:h, :w]
    n = win * win
    m = box(s) / n
    v = box(s2) / n - m * m
    return m, np.sqrt(np.maximum(v, 0))


def sauvola(img_bgr, win=51, k=0.2, R=128.0):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    m, sd = _integral_stats(g, win | 1)
    return g < m * (1 + k * (sd / R - 1))


def niblack(img_bgr, win=51, k=-0.2):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    m, sd = _integral_stats(g, win | 1)
    return g < m + k * sd


def adaptive_gauss(img_bgr, win=51, c=10):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, win | 1, c) > 0


def normalised_otsu(img_bgr):
    """Illumination flattening (background division) followed by Otsu."""
    norm, _ = normalise(img_bgr)
    n8 = (norm * 255).astype(np.uint8)
    _, b = cv2.threshold(n8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return b > 0


BASELINES = {
    "Otsu": otsu,
    "Niblack": niblack,
    "Sauvola": sauvola,
    "Adaptive Gaussian": adaptive_gauss,
    "Background-norm + Otsu": normalised_otsu,
}


# ---------------- post-processing ----------------
def postprocess(prob, hi=0.65, lo=0.35, min_area=12, smooth=0.8):
    """Hysteresis thresholding on the probability map, then speckle removal."""
    p = cv2.GaussianBlur(prob.astype(np.float32), (0, 0), smooth) if smooth else prob
    strong = p >= hi
    weak = p >= lo
    lab, n = ndi.label(weak, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    out = keep[lab]
    if min_area:
        lab2, n2 = ndi.label(out, structure=np.ones((3, 3)))
        sizes = ndi.sum(out, lab2, np.arange(n2 + 1))
        ok = sizes >= min_area
        ok[0] = False
        out = ok[lab2]
    return out


# ---------------- learned model ----------------
class PaperTrailBinarizer:
    """Two-stage (auto-context) gradient-boosting binariser trained on pixel features.

    Stage 1 is an ensemble of two models trained on disjoint halves of the training images; stage 2 sees the
    stage-1 probability context. Stage-2 training uses out-of-fold stage-1 maps, so it never trusts a model on
    images that model was fitted on.
    """

    def __init__(self, n_per_image=16000, max_iter=150, seed=0, two_stage=True):
        self.n_per_image, self.max_iter, self.seed, self.two_stage = n_per_image, max_iter, seed, two_stage
        self.m1 = []
        self.m2 = None

    def _sample(self, F, gt, rng):
        fg = np.flatnonzero(gt.ravel())
        near = ndi.binary_dilation(gt, iterations=6) & ~gt
        hard = np.flatnonzero(near.ravel())
        easy = np.flatnonzero((~gt & ~near).ravel())
        k = self.n_per_image
        pick = lambda a, n: rng.choice(a, size=min(n, len(a)), replace=False) if len(a) else a
        idx = np.concatenate([pick(fg, k // 2), pick(hard, k // 3), pick(easy, k // 6)])
        return F.reshape(-1, F.shape[-1])[idx], gt.ravel()[idx].astype(int), idx

    @staticmethod
    def _context(F, prob):
        p = prob.astype(np.float32)
        ctx = [p]
        for s in (2, 5, 12):
            ctx.append(cv2.GaussianBlur(p, (0, 0), s))
        ctx.append(cv2.morphologyEx(p, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
        ctx.append(cv2.morphologyEx(p, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        return np.concatenate([F, np.stack(ctx, -1)], -1)

    def _mk(self):
        return HistGradientBoostingClassifier(max_iter=self.max_iter, learning_rate=0.1, max_leaf_nodes=48,
                                              l2_regularization=1.0, random_state=self.seed)

    @staticmethod
    def _predict_map(model, F, mask=None):
        """Probability map. If mask (bool HxW) is given, only those pixels are classified; the rest get 0."""
        h, w, c = F.shape
        flat = F.reshape(-1, c)
        out = np.zeros(len(flat), np.float32)
        idx = np.arange(len(flat)) if mask is None else np.flatnonzero(mask.ravel())
        for s in range(0, len(idx), 400000):
            sel = idx[s:s + 400000]
            out[sel] = model.predict_proba(flat[sel])[:, 1]
        return out.reshape(h, w)

    @staticmethod
    def candidate_mask(F, gate):
        """Pixels that could be ink: flattened intensity (feature 0, paper = 1) below `gate`, dilated 7x7.
        Clearly-paper pixels are skipped by the classifier. On 4 H-DIBCO test images gate=0.9 gave identical
        masks (0.000% pixels differ) while classifying only 16-62% of the pixels."""
        return cv2.dilate((F[..., 0] < gate).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    def fit(self, images, gts):
        n = len(images)
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(n)
        halves = [order[: n // 2], order[n // 2:]]
        rows = {}  # image index -> (X, y, idx); features are computed once here
        for i in range(n):
            rows[i] = self._sample(compute_features(images[i]), gts[i], rng)
        for h in halves:
            X = np.concatenate([rows[i][0] for i in h]); y = np.concatenate([rows[i][1] for i in h])
            self.m1.append(self._mk().fit(X, y))
        if not self.two_stage:
            return self
        X2, y2 = [], []
        for k, h in enumerate(halves):
            for i in h:  # predicted by the model that never saw this image
                F = compute_features(images[i])
                p = self._predict_map(self.m1[1 - k], F)
                Fc = self._context(F, p).reshape(-1, F.shape[-1] + 6)
                idx = rows[i][2]
                X2.append(Fc[idx]); y2.append(rows[i][1])
        self.m2 = self._mk().fit(np.concatenate(X2), np.concatenate(y2))
        return self

    def predict_stages(self, img_bgr, gate=None):
        """Return (stage-1 probability, final probability). gate: see candidate_mask (None = classify every pixel)."""
        F = compute_features(img_bgr)
        mask = None if gate is None else self.candidate_mask(F, gate)
        p1 = np.mean([self._predict_map(m, F, mask) for m in self.m1], axis=0)
        p2 = self._predict_map(self.m2, self._context(F, p1)) if (self.two_stage and self.m2 is not None) else p1
        return p1, p2

    def predict_proba(self, img_bgr, gate=None):
        return self.predict_stages(img_bgr, gate)[1]

    def predict(self, img_bgr, hi=0.95, lo=0.6, min_area=10, smooth=0.7, gate=None):
        """Default post-processing = configuration chosen by leave-one-fold-out selection in all 5 folds."""
        return postprocess(self.predict_proba(img_bgr, gate), hi=hi, lo=lo, min_area=min_area, smooth=smooth)
