# -*- coding: utf-8 -*-
"""
app/ai/forest_features.py   (version 2, 21 Nov 2026)

Turns ONE signed word (60 frames x 132 numbers, the output of hand_tidy.tidy_hands)
into ONE row of numbers for the Random Forest (SRDS: Random Forest word classifier).

Version 2 changes (each one measured with a leave-one-device-out test, see train_forest_v2.py):
  * the depth number (z) of every landmark is left out       - z differs a lot between cameras
  * mean/std/min/max/thirds are taken only over the frames where that hand is visible
    (version 1 also averaged the empty frames, so a missed hand looked like another sign)
  * NEW finger-shape numbers per hand: 5 fingertip-to-wrist distances, 10 fingertip-to-fingertip
    distances, 15 finger-joint angles (these do not change when the hand is rotated or moved)
  * NEW two-hand numbers: vector and distance between the two wrists, wrist speed per hand
Summaries per number: mean, std, min, max, mean of first/middle/last third, mean frame-to-frame change.
  90 tidy numbers x 8 = 720   +   67 extra numbers x 8 = 536   ->   1256 features.

The SAME file is used by the training script and on the server.
"""
import warnings

import numpy as np

N_FRAMES = 60
N_TIDY = 132
N_FEATURES = 1256
VERSION = 2
_EPS = 1e-6
_KEEP = [i for i in range(N_TIDY) if not (i < 126 and i % 3 == 2)]          # tidy numbers without z
_HAND_OF = np.array([i // 63 if i < 126 else (i - 126) // 2 if i < 130 else -1
                     for i in range(N_TIDY)])[_KEEP]                          # 0 / 1 / -1 (= present flags)
_TIPS = [4, 8, 12, 16, 20]
_PAIRS = [(a, b) for i, a in enumerate(_TIPS) for b in _TIPS[i + 1:]]


def _summarize(P, M=None):
    """P: (N, T, D) -> (N, 8*D).  M: optional bool mask, same shape (True = use this value)."""
    th = np.array_split(np.arange(P.shape[1]), 3)
    if M is None:
        parts = [P.mean(1), P.std(1), P.min(1), P.max(1)] + [P[:, t].mean(1) for t in th]
    else:
        Q = np.where(M, P, np.nan)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            parts = [np.nanmean(Q, 1), np.nanstd(Q, 1), np.nanmin(Q, 1), np.nanmax(Q, 1)]
            parts += [np.nanmean(Q[:, t], 1) for t in th]
        parts = [np.nan_to_num(p) for p in parts]          # hand never visible -> 0
    parts.append(np.abs(np.diff(P, axis=1)).mean(1))
    return np.concatenate(parts, 1).astype(np.float32)


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + _EPS)


def batch_features(tidy):
    """tidy: (N, 60, 132) array -> (N, 1256) float32 feature rows."""
    T = np.asarray(tidy, dtype=np.float32)
    if T.ndim != 3 or T.shape[2] != N_TIDY:
        raise ValueError(f"expected a (clips, frames, {N_TIDY}) array, got {T.shape}")
    N, F = T.shape[0], T.shape[1]
    rel = T[..., :126].reshape(N, F, 2, 21, 3)
    wxy = T[..., 126:130].reshape(N, F, 2, 2)
    pr = T[..., 130:132]
    prm = pr[..., None]

    base = T[..., _KEEP]
    M = np.ones(base.shape, bool)
    for k in (0, 1):
        M[..., _HAND_OF == k] = (pr[..., k] > 0)[..., None]
    out = [_summarize(base, M)]

    extra = [np.linalg.norm(rel[..., _TIPS, :], axis=-1) * prm,                               # 2 x 5
             np.stack([np.linalg.norm(rel[..., a, :] - rel[..., b, :], axis=-1)
                       for a, b in _PAIRS], -1) * prm]                                         # 2 x 10
    angs = []
    for f in range(5):
        ch = [0, 1 + 4 * f, 2 + 4 * f, 3 + 4 * f, 4 + 4 * f]
        for j in range(1, 4):
            u = _unit(rel[..., ch[j - 1], :] - rel[..., ch[j], :])
            v = _unit(rel[..., ch[j + 1], :] - rel[..., ch[j], :])
            angs.append((u * v).sum(-1))
    extra.append(np.stack(angs, -1) * prm)                                                     # 2 x 15
    both = (pr[..., 0] * pr[..., 1])[..., None]
    dv = (wxy[:, :, 1] - wxy[:, :, 0]) * both
    extra.append(np.concatenate([dv, np.linalg.norm(dv, axis=-1, keepdims=True)], -1))       # 3
    prev = np.concatenate([pr[:, :1], pr[:, :-1]], 1)
    extra.append(np.diff(wxy, axis=1, prepend=wxy[:, :1]) * (pr * prev)[..., None])           # 2 x 2
    E = np.concatenate([e.reshape(N, F, -1) for e in extra], -1)
    out.append(_summarize(E))
    return np.concatenate(out, 1).astype(np.float32)


def clip_features(tidy):
    """tidy: (60, 132) array -> (1256,) float32 feature row (same signature as version 1)."""
    t = np.asarray(tidy, dtype=np.float32)
    if t.ndim != 2 or t.shape[1] != N_TIDY:
        raise ValueError(f"expected a (frames, {N_TIDY}) array, got {t.shape}")
    return batch_features(t[None])[0]
