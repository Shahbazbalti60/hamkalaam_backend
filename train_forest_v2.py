# -*- coding: utf-8 -*-
r"""
train_forest_v2.py  -  retrains the 71-word Random Forest (version 2 features).

Run from E:\Projects\hamkalaam_backend with the venv:
    venv\Scripts\python.exe train_forest_v2.py

What it does (it only READS psl_sequences.npz; the live model is NOT touched):
  1. loads E:\Projects\psl_sequences.npz, removes exact duplicate clips
  2. fixes the toothpaste/toothbrush label swap in mobile_data (in memory only; the .npz is unchanged).
     Evidence: on laptop+webcam toothpaste is two-handed and toothbrush one-handed, on mobile the
     opposite; a forest trained without mobile calls all 32 mobile 'toothpaste' clips 'toothbrush'
     and all 31 mobile 'toothbrush' clips 'toothpaste'.
  3. leave-one-device-out test (train on 2 devices, test on the 3rd) with version 2 features + speed aug
  4. random 80/20 split: version 1 vs version 2 features (comparable with the old 99.0 % figure)
  5. picks the "confident" threshold from the leave-one-device-out probabilities
  6. trains the final forest on ALL clips (+3 speed-augmented copies) and writes it to
     app\ai\model_v2_staging\  (psl_forest.joblib, forest_labels.json, forest_results.json)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AI = os.path.join(HERE, "app", "ai")
STAGING = os.path.join(AI, "model_v2_staging")
NPZ = sys.argv[1] if len(sys.argv) > 1 else r"E:\Projects\psl_sequences.npz"
sys.path.insert(0, STAGING)                       # version 2 forest_features.py (staged copy)
sys.path.insert(1, AI)
import forest_features as ff2                     # noqa: E402  (staged version 2)
from hand_tidy import tidy_hands                  # noqa: E402
import importlib.util                             # noqa: E402

_spec = importlib.util.spec_from_file_location("ff1", os.path.join(AI, "backup_before_v2_2026-11-21", "forest_features.py"))
ff1 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ff1)
assert ff2.VERSION == 2 and ff2.N_FEATURES == 1256

import joblib                                     # noqa: E402
import sklearn                                    # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

TREES, LEAF, AUG_COPIES, SEED = 200, 2, 3, 42


def forest():
    return RandomForestClassifier(n_estimators=TREES, min_samples_leaf=LEAF, max_features="sqrt",
                                  n_jobs=-1, random_state=SEED)


def speed_aug(clip, rng):
    """speed change + start/end offset, like the live segmenter cutting a sign a bit differently"""
    a, b = rng.uniform(-8, 8), 59 + rng.uniform(-8, 8)
    return clip[np.clip(np.round(np.linspace(a, b, 60)), 0, 59).astype(int)]


def v2(X):
    return ff2.batch_features(tidy_hands(X))


def v1(X):
    return np.stack([ff1.clip_features(c) for c in tidy_hands(X)])


def train_aug(X, y, rng):
    Xa = np.stack([speed_aug(X[i], rng) for _ in range(AUG_COPIES) for i in range(len(X))])
    return np.concatenate([v2(X), v2(Xa)]), np.concatenate([y] * (AUG_COPIES + 1))


def main():
    t_start = time.time()
    z = np.load(NPZ, allow_pickle=False)
    X, y, dev = z["X"], z["y"].astype(int), z["device"].astype(int)
    words, devs = [str(w) for w in z["words"]], [str(d) for d in z["devices"]]
    seen, keep = set(), []
    for i in range(len(X)):
        k = X[i].tobytes()
        if k not in seen:
            seen.add(k); keep.append(i)
    print(f"clips: {len(X)}  ->  {len(keep)} after removing {len(X) - len(keep)} exact duplicates")
    X, y, dev = X[keep], y[keep], dev[keep]

    mob = dev == devs.index("mobile_data")
    tp, tb = words.index("toothpaste"), words.index("toothbrush")
    swap_tp, swap_tb = mob & (y == tp), mob & (y == tb)
    y[swap_tp], y[swap_tb] = tb, tp
    print(f"label fix: {swap_tp.sum()} mobile 'toothpaste' -> toothbrush, {swap_tb.sum()} mobile 'toothbrush' -> toothpaste")

    live_words = json.load(open(os.path.join(AI, "model", "forest_labels.json"), encoding="utf-8"))["words"]
    assert live_words == words, "word list differs from the live forest_labels.json"

    # ---- 3. leave-one-device-out ----
    print("\n=== LEAVE-ONE-DEVICE-OUT (version 2 features + speed augmentation) ===")
    F2 = v2(X)
    rng = np.random.default_rng(SEED)
    conf_all, ok_all, t3_all, yt_all, pr_all, fold_res = [], [], [], [], [], {}
    for d, dn in enumerate(devs):
        tr, te = dev != d, dev == d
        Ftr, ytr = train_aug(X[tr], y[tr], rng)
        rf = forest().fit(Ftr, ytr)
        p = rf.predict_proba(F2[te]); cls = rf.classes_
        m = np.isin(y[te], cls)
        p, yt = p[m], y[te][m]
        order = np.argsort(p, 1)[:, ::-1]
        pred = cls[order[:, 0]]
        t3 = (cls[order[:, :3]] == yt[:, None]).any(1)
        fold_res[dn] = (100 * (pred == yt).mean(), 100 * t3.mean(), int(m.sum()))
        print(f"  test on {dn:12s}: accuracy {fold_res[dn][0]:5.1f}%   top-3 {fold_res[dn][1]:5.1f}%   ({m.sum()} clips)")
        conf_all.append(p.max(1)); ok_all.append(pred == yt); t3_all.append(t3); yt_all.append(yt); pr_all.append(pred)
    conf, ok, t3 = np.concatenate(conf_all), np.concatenate(ok_all), np.concatenate(t3_all)
    yt, pred = np.concatenate(yt_all), np.concatenate(pr_all)
    lodo_acc, lodo_t3 = 100 * ok.mean(), 100 * t3.mean()
    print(f"  POOLED: accuracy {lodo_acc:.1f}%   top-3 {lodo_t3:.1f}%   (version 1 features, no fix: 82.3%)")
    pw = sorted(((100 * ok[yt == w].mean(), words[w]) for w in np.unique(yt)))
    print("  15 weakest: " + ", ".join(f"{n} {a:.0f}%" for a, n in pw[:15]))

    # ---- 5. confidence threshold ----
    print("\n=== CONFIDENCE THRESHOLD (from the leave-one-device-out answers) ===")
    print("  threshold  answers kept  accuracy of kept answers")
    table = []
    for t in (0.20, 0.25, 0.30, 0.35, 0.40, 0.42, 0.45, 0.50, 0.55, 0.60):
        k = conf >= t
        table.append((t, 100 * k.mean(), 100 * ok[k].mean() if k.any() else 0.0))
        print(f"    {t:.2f}       {table[-1][1]:5.1f}%        {table[-1][2]:5.1f}%")
    good = [t for t, kept, acc in table if acc >= 95.0]
    confident = round(min(good), 2) if good else 0.42
    print(f"  chosen threshold: {confident}  (lowest value where kept answers are >= 95% correct)")

    # ---- 4. random 80/20 split, v1 vs v2 ----
    print("\n=== RANDOM 80/20 SPLIT (same signers/sessions in train and test; easy, like the old 99.0%) ===")
    idx = np.arange(len(X))
    tr_i, te_i = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    F1 = v1(X)
    a1 = 100 * (forest().fit(F1[tr_i], y[tr_i]).predict(F1[te_i]) == y[te_i]).mean()
    Ftr, ytr = train_aug(X[tr_i], y[tr_i], np.random.default_rng(SEED))
    a2 = 100 * (forest().fit(Ftr, ytr).predict(F2[te_i]) == y[te_i]).mean()
    print(f"  version 1 features: {a1:.1f}%    version 2 features + speed aug: {a2:.1f}%   ({len(te_i)} test clips)")

    # ---- 6. final model on all clips ----
    print("\n=== FINAL MODEL (all clips + speed-augmented copies) ===")
    Ftr, ytr = train_aug(X, y, np.random.default_rng(SEED))
    rf = forest().fit(Ftr, ytr)
    os.makedirs(STAGING, exist_ok=True)
    mpath = os.path.join(STAGING, "psl_forest.joblib")
    joblib.dump(rf, mpath, compress=3)
    size_mb = os.path.getsize(mpath) / 1e6
    with open(os.path.join(STAGING, "forest_labels.json"), "w", encoding="utf-8") as f:
        json.dump({"words": words, "confident": confident, "feature_version": 2}, f, ensure_ascii=False, indent=1)
    results = {
        "forest_main_test_acc": round(a2 / 100, 4),
        "forest_lodo_acc": round(lodo_acc / 100, 4),
        "forest_lodo_top3": round(lodo_t3 / 100, 4),
        "forest_lodo_per_device": {k: round(v[0] / 100, 4) for k, v in fold_res.items()},
        "forest_trees": TREES, "forest_file_mb": round(size_mb, 1),
        "forest_clips": int(len(X)), "forest_features": ff2.N_FEATURES, "feature_version": 2,
        "forest_sklearn": sklearn.__version__,
        "notes": "v2 features (no z, visible-frame stats, finger shape, two-hand), speed augmentation x3, "
                 "mobile toothpaste/toothbrush label swap fixed; lodo = leave-one-device-out",
    }
    with open(os.path.join(STAGING, "forest_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"  saved to {STAGING}  (model {size_mb:.1f} MB, {len(Ftr)} training rows)")
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. The live model was NOT changed.")


if __name__ == "__main__":
    main()
