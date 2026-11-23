# -*- coding: utf-8 -*-
"""
app/ai/face_ferplus.py   (SRDS FR-20 to FR-22: facial-expression CNN)

A pretrained facial-expression CNN (FER+, "emotion-ferplus-8" from the ONNX Model Zoo,
trained on a large public set of face photos). Input: a 64 x 64 grey picture of the face.
Output: 8 emotions, which are grouped into the app's expression labels:

    Question  = surprise + fear        (raised brows / wide eyes)
    Negation  = anger + disgust + contempt
    Happy     = happiness
    Sad       = sadness
    Neutral   = neutral
    (Affirmation is a nod - it cannot be seen in one picture, so it is not produced here)

File:  app/ai/model/emotion-ferplus-8.onnx      (about 35 MB, see README_FER.md)
onnxruntime is imported only when the model is first used.
"""
import base64
import os
import threading

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MODEL_FILE = "emotion-ferplus-8.onnx"
SIZE = 64
MAX_BATCH = 20
NEUTRAL_WEIGHT = float(os.environ.get("FACE_NEUTRAL_WEIGHT", "0.25"))
SAD_BOOST = float(os.environ.get("FACE_SAD_BOOST", "2.5"))
NEG_BOOST = float(os.environ.get("FACE_NEG_BOOST", "2.5"))
DEBUG = os.environ.get("FACE_DEBUG", "").strip() in ("1", "true", "yes")

FER_NAMES = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
GROUPS = {
    "Neutral": ["neutral"],
    "Happy": ["happiness"],
    "Sad": ["sadness"],
    "Question": ["surprise", "fear"],
    "Negation": ["anger", "disgust", "contempt"],
}


EQUALIZE = os.environ.get("FACE_EQUALIZE", "1").strip() not in ("0", "false", "no")
TTA = os.environ.get("FACE_TTA", "1").strip() not in ("0", "false", "no")


def _equalize(img):
    """Evens out light and contrast of a 64x64 grey picture (0..255)."""
    im = np.clip(img, 0, 255).astype(np.uint8)
    hist = np.bincount(im.ravel(), minlength=256)
    cdf = hist.cumsum()
    nz = cdf[cdf > 0][0]
    if cdf[-1] == nz:
        return img
    lut = np.round((cdf - nz) / float(cdf[-1] - nz) * 255.0).clip(0, 255)
    return lut[im].astype(np.float32)


def _zoom(img, frac):
    """Centre part of the picture (frac of the side), scaled back to 64x64."""
    n = img.shape[0]
    side = max(8, int(round(n * frac)))
    a = (n - side) // 2
    part = img[a:a + side, a:a + side]
    ys = np.linspace(0, side - 1, n)
    y0 = np.floor(ys).astype(int)
    y1 = np.minimum(y0 + 1, side - 1)
    wy = (ys - y0)[:, None]
    rows = part[y0, :] * (1 - wy) + part[y1, :] * wy
    xs = np.linspace(0, side - 1, n)
    x0 = np.floor(xs).astype(int)
    x1 = np.minimum(x0 + 1, side - 1)
    wx = (xs - x0)[None, :]
    return (rows[:, x0] * (1 - wx) + rows[:, x1] * wx).astype(np.float32)

class FerPlusUnavailable(Exception):
    """onnxruntime or the model file is missing."""


def _softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


class FerPlusClassifier:
    def __init__(self, model_dir=None):
        self._dir = model_dir or MODEL_DIR
        self._session = None
        self._input = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self):
        return self._session is not None

    def files_present(self):
        return os.path.exists(os.path.join(self._dir, MODEL_FILE))

    def load(self):
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            path = os.path.join(self._dir, MODEL_FILE)
            if not os.path.exists(path):
                raise FerPlusUnavailable(f"{MODEL_FILE} is not in app/ai/model/.")
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise FerPlusUnavailable("onnxruntime is not installed (pip install onnxruntime).") from exc
            self._session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self._input = self._session.get_inputs()[0].name

    @staticmethod
    def _decode(b64):
        try:
            raw = base64.b64decode(b64, validate=True)
        except Exception as exc:
            raise ValueError("each face picture must be base64 text") from exc
        if len(raw) != SIZE * SIZE:
            raise ValueError(f"each face picture must be {SIZE * SIZE} bytes ({SIZE} x {SIZE} grey)")
        return np.frombuffer(raw, dtype=np.uint8).astype(np.float32).reshape(1, 1, SIZE, SIZE)

    def _robust_probs(self, x):
        """x: 1x1x64x64 float32. Returns the 8 FER+ probabilities, averaged
        over a few versions of the same picture."""
        img = x[0, 0]
        if EQUALIZE:
            img = _equalize(img)
        versions = [img]
        if TTA:
            versions = [img, img[:, ::-1], _zoom(img, 0.85), _zoom(img, 0.85)[:, ::-1]]
        total = None
        for v in versions:
            inp = np.ascontiguousarray(v, dtype=np.float32).reshape(1, 1, SIZE, SIZE)
            p = _softmax(self._session.run(None, {self._input: inp})[0][0])
            total = p if total is None else total + p
        return total / len(versions)

    def predict(self, faces):
        """faces: list of base64 strings (64 x 64 grey bytes).
        Returns [{"label", "confidence", "emotions": {name: prob}}, ...]."""
        if not isinstance(faces, (list, tuple)) or not faces:
            raise ValueError("send at least one face picture")
        if len(faces) > MAX_BATCH:
            raise ValueError(f"send at most {MAX_BATCH} face pictures at a time")
        batch = [self._decode(f) for f in faces]
        self.load()
        out = []
        for x in batch:
            probs = self._robust_probs(x)
            emo = {n: float(p) for n, p in zip(FER_NAMES, probs)}
            # FER+ leans towards "neutral": turn that lean down so normal
            # (not forced) expressions are noticed.
            wt = dict(emo)
            wt["neutral"] *= NEUTRAL_WEIGHT
            wt["sadness"] *= SAD_BOOST
            for _n in ("anger", "disgust", "contempt"):
                wt[_n] *= NEG_BOOST
            tot = sum(wt.values()) or 1.0
            grouped = {g: sum(wt[n] for n in names) / tot for g, names in GROUPS.items()}
            label = max(grouped, key=grouped.get)
            if DEBUG:
                top = sorted(emo.items(), key=lambda kv: -kv[1])[:3]
                print("[FACE]", label, ", ".join("%s %.2f" % kv for kv in top))
            out.append({
                "label": label,
                "confidence": round(grouped[label], 4),
                "emotions": {k: round(v, 3) for k, v in emo.items()},
            })
        return out
