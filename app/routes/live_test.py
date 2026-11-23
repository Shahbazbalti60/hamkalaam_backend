# -*- coding: utf-8 -*-
"""
app/routes/live_test.py   -  Live Accuracy Test (admin only)

The admin picks a word in the app, signs it once through the normal live pipeline,
and the server keeps that one sign with its TRUE word, so real live accuracy can be
measured (overall, per word, most common mistakes).

    TEST ONLY: these clips are NEVER used for training.
    They are kept in uploads/live_test/clips.jsonl (not in the dataset, not in git),
    and train_forest_v2.py never reads this folder.

Only MediaPipe landmarks are saved (60 frames x 126 numbers) - no video, no picture.

Endpoints:
    POST   /api/admin/live-test/clip        -> recognise one sign and save it with the true word
    GET    /api/admin/live-test/summary     -> live accuracy (current model only; ?all_models=1 = all)
    DELETE /api/admin/live-test/clip/<id>   -> remove one bad recording

LIVE_TEST_DIR in .env (optional) changes the folder (used for testing).
"""
import json
import os
import threading
import uuid
from collections import Counter
from datetime import datetime

import numpy as np
from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from marshmallow import Schema, fields, ValidationError, validate

from app.ai.forest_classifier import ModelUnavailable

live_test_bp = Blueprint("live_test", __name__, url_prefix="/api/admin/live-test")

_BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_FILE_LOCK = threading.Lock()
TEST_ONLY_NOTE = ("TEST ONLY - live accuracy test clips (MediaPipe landmarks + true word). "
                  "NEVER use these clips for training.")


def _folder():
    return os.environ.get("LIVE_TEST_DIR") or os.path.join(_BACKEND_ROOT, "uploads", "live_test")


def _clips_path():
    return os.path.join(_folder(), "clips.jsonl")


def _ensure_file():
    """Creates the folder, a README and the clips file (its first line is the TEST ONLY note)."""
    folder = _folder()
    os.makedirs(folder, exist_ok=True)
    readme = os.path.join(folder, "README_TEST_ONLY.txt")
    if not os.path.exists(readme):
        with open(readme, "w", encoding="utf-8") as f:
            f.write(TEST_ONLY_NOTE + "\nOne line per signed word in clips.jsonl. "
                    "Made by the Live Accuracy Test screen (admin).\n")
    path = _clips_path()
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"_note": TEST_ONLY_NOTE}) + "\n")
    return path


def _read_rows():
    path = _clips_path()
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "_note" not in row:
                rows.append(row)
    return rows


def _classifier():
    from app.routes.recognition import _sequence_classifier   # the same object the app uses
    return _sequence_classifier


def _require_admin():
    from app.routes.admin import _require_admin as check
    return check()


class ClipSchema(Schema):
    frames = fields.List(
        fields.List(fields.Float(), validate=validate.Length(equal=126)),
        required=True, validate=validate.Length(min=5, max=300))
    true_word = fields.Str(required=True, validate=validate.Length(min=1, max=64))
    camera = fields.Str(load_default="front", validate=validate.OneOf(["front", "back"]))
    raw_count = fields.Int(load_default=None, allow_none=True, validate=validate.Range(min=0, max=10000))
    duration_ms = fields.Int(load_default=None, allow_none=True, validate=validate.Range(min=0, max=60000))
    hand_frames = fields.Int(load_default=None, allow_none=True, validate=validate.Range(min=0, max=300))


clip_schema = ClipSchema()


def _public(row):
    """A saved row without the landmark numbers (for the app)."""
    return {k: v for k, v in row.items() if k != "frames"}


@live_test_bp.route("/clip", methods=["POST"])
@jwt_required()
def save_clip():
    if err := _require_admin():
        return err
    try:
        data = clip_schema.load(request.get_json(silent=True) or {})
    except ValidationError as e:
        return jsonify({"error": "Validation failed", "details": e.messages}), 400

    clf = _classifier()
    try:
        clf.load()
    except ModelUnavailable as exc:
        return jsonify({"error": str(exc)}), 503
    if data["true_word"] not in clf.words:
        return jsonify({"error": f"'{data['true_word']}' is not a word of the current model"}), 400

    meta = {k: data.get(k) for k in ("raw_count", "duration_ms", "hand_frames")}
    try:
        # same pipeline as the normal app (same tracker per camera), but not written to the live log
        result = clf.predict(data["frames"], camera=data["camera"], meta=meta, log=False)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if result.get("reason") == "no_hand":
        return jsonify({"error": "No hand was found in this sign - nothing saved. Please sign again.",
                        "reason": "no_hand"}), 422

    arr = np.asarray(data["frames"], dtype=np.float32)
    if arr.shape[0] != clf.SEQ_LEN:     # store exactly what the model saw (60 frames)
        arr = arr[np.round(np.linspace(0, arr.shape[0] - 1, clf.SEQ_LEN)).astype(int)]
    top3_words = [t["word"] for t in result["top3"]]
    row = {
        "id": uuid.uuid4().hex[:12],
        "t": datetime.utcnow().isoformat() + "Z",
        "user_id": get_jwt_identity(),
        "true_word": data["true_word"],
        "guess": result["word"],
        "confidence": result["confidence"],
        "top3": result["top3"],
        "correct": result["word"] == data["true_word"],
        "in_top3": data["true_word"] in top3_words,
        "uncertain": result["uncertain"],
        "threshold": clf.CONFIDENT,
        "mirrored": result.get("mirrored"),
        "camera": data["camera"],
        "raw_count": meta["raw_count"], "duration_ms": meta["duration_ms"], "hand_frames": meta["hand_frames"],
        "model_version": clf.model_version,
        "test_only": True,
        "frames": np.round(arr, 4).tolist(),
    }
    with _FILE_LOCK:
        path = _ensure_file()
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        n_word = sum(1 for r in _read_rows()
                     if r.get("true_word") == row["true_word"] and r.get("model_version") == row["model_version"])
    out = _public(row)
    out["clips_for_word"] = n_word
    return jsonify(out), 201


@live_test_bp.route("/summary", methods=["GET"])
@jwt_required()
def summary():
    if err := _require_admin():
        return err
    clf = _classifier()
    try:
        clf.load()
    except ModelUnavailable as exc:
        return jsonify({"error": str(exc)}), 503
    version = clf.model_version
    all_models = request.args.get("all_models") in ("1", "true", "yes")
    with _FILE_LOCK:
        rows_all = _read_rows()
    versions = Counter(r.get("model_version") for r in rows_all)
    rows = rows_all if all_models else [r for r in rows_all if r.get("model_version") == version]
    thr = clf.CONFIDENT

    def rate(part, total):
        return round(part / total, 4) if total else None

    n = len(rows)
    correct = sum(1 for r in rows if r.get("correct"))
    in_top3 = sum(1 for r in rows if r.get("in_top3"))
    sure = [r for r in rows if (r.get("confidence") or 0) >= thr]
    per_word = []
    for w in clf.words:
        wr = [r for r in rows if r.get("true_word") == w]
        c = sum(1 for r in wr if r.get("correct"))
        guesses = Counter(r.get("guess") for r in wr if not r.get("correct"))
        per_word.append({"word": w, "clips": len(wr), "correct": c,
                         "in_top3": sum(1 for r in wr if r.get("in_top3")),
                         "accuracy": rate(c, len(wr)),
                         "wrong_guesses": [{"word": g, "count": k} for g, k in guesses.most_common(3)]})
    mistakes = Counter((r.get("true_word"), r.get("guess")) for r in rows if not r.get("correct"))
    by_camera = {}
    for cam in ("front", "back"):
        cr = [r for r in rows if r.get("camera") == cam]
        by_camera[cam] = {"clips": len(cr), "accuracy": rate(sum(1 for r in cr if r.get("correct")), len(cr))}
    return jsonify({
        "model_version": version,
        "all_models": all_models,
        "threshold": thr,
        "clips": n,
        "words_tested": sum(1 for p in per_word if p["clips"]),
        "words_total": len(clf.words),
        "accuracy": rate(correct, n),
        "top3_accuracy": rate(in_top3, n),
        "confident_share": rate(len(sure), n),
        "confident_accuracy": rate(sum(1 for r in sure if r.get("correct")), len(sure)),
        "by_camera": by_camera,
        "per_word": per_word,
        "mistakes": [{"true_word": t, "guess": g, "count": k} for (t, g), k in mistakes.most_common(10)],
        "clips_by_model_version": [{"model_version": v, "clips": k} for v, k in versions.most_common()],
        "note": "TEST ONLY - these clips are never used for training",
    }), 200


@live_test_bp.route("/clip/<clip_id>", methods=["DELETE"])
@jwt_required()
def delete_clip(clip_id):
    if err := _require_admin():
        return err
    path = _clips_path()
    with _FILE_LOCK:
        if not os.path.exists(path):
            return jsonify({"error": "Clip not found"}), 404
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        kept, found = [], False
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                kept.append(line)
                continue
            if row.get("id") == clip_id:
                found = True
                continue
            kept.append(line)
        if not found:
            return jsonify({"error": "Clip not found"}), 404
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(kept)
        os.replace(tmp, path)
    return jsonify({"message": "Clip deleted", "id": clip_id}), 200
