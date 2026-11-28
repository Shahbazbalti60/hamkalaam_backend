"""
app/routes/dataset.py

Dataset management endpoints for HamKalaam.
Handles the taxonomy of PSL words (DatasetWord) and the samples
collected for each word (DatasetSample). All endpoints require a
valid JWT; mutating endpoints (POST/DELETE) are admin-only.

Endpoints:
    POST   /api/dataset/word         -> add new PSL word
    GET    /api/dataset/words        -> all words + sample counts
    DELETE /api/dataset/word/<id>    -> delete a word (+ its samples)
    GET    /api/dataset/statistics   -> stats for the admin dashboard
    POST   /api/dataset/word/<id>/sample -> upload one recorded sample video
    PUT    /api/dataset/word/<id>    -> edit a word (Urdu text / gloss / domain)
    GET    /api/dataset/word/<id>/samples -> list the samples of one word
    DELETE /api/dataset/sample/<id>  -> delete one sample (record + video file)
"""

import json
import logging
import os
import shutil
import subprocess
import uuid
from datetime import datetime

import numpy as np

from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from marshmallow import Schema, fields, ValidationError, validate
from sqlalchemy.exc import IntegrityError

from app import db
from app import sample_landmarks as sl
from app.models.user import User, DatasetWord, DatasetSample

# NOTE: url_prefix is set here AND when registering in app/__init__.py's
# auth_bp registration style used '/api/auth' at register time. Pick ONE
# place to set it, not both, or routes will double up (e.g. /api/dataset/api/dataset/word).
# This file sets it here; register with app.register_blueprint(dataset_bp) — no url_prefix arg.
dataset_bp = Blueprint("dataset", __name__, url_prefix="/api/dataset")

# Where recorded sample videos are stored on the server's disk:
#   <backend root>/uploads/dataset_samples/<word_id>/<random>.webm|mp4
# (add "uploads/" to .gitignore so videos never end up in git)
_BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
UPLOAD_ROOT = os.path.join(_BACKEND_ROOT, "uploads", "dataset_samples")
ALLOWED_VIDEO_EXTENSIONS = {"webm", "mp4", "mov", "mkv"}
_EBML_MAGIC = b"\x1a\x45\xdf\xa3"                       # WebM / Matroska
_MP4_BOXES = {b"ftyp"}                                  # MP4
_MOV_BOXES = {b"ftyp", b"moov", b"mdat", b"free", b"wide", b"skip", b"pnot"}  # QuickTime


def _looks_like_video(head, ext):
    """True if the file's first bytes match its extension (never trust the name alone)."""
    if ext in ("webm", "mkv"):
        return head[:4] == _EBML_MAGIC
    if ext == "mp4":
        return len(head) >= 8 and head[4:8] in _MP4_BOXES
    if ext == "mov":
        return len(head) >= 8 and head[4:8] in _MOV_BOXES
    return False


log = logging.getLogger("hamkalaam.dataset")

# Light is measured like the browser light meter: every frame shrunk to 32 x 24,
# brightness = 0.299 R + 0.587 G + 0.114 B (0-255), averaged over the picture.
_LIGHT_W, _LIGHT_H = 32, 24


def _video_duration(ffprobe, path):
    """Real length of the video in seconds (container length, else last video packet)."""
    out = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
        capture_output=True, text=True, timeout=20, check=True).stdout
    try:
        d = float(json.loads(out)["format"]["duration"])
        if d > 0:
            return d
    except (KeyError, TypeError, ValueError):
        pass
    # Browser WebM files often have no length in the header: use the packet times.
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts_time,duration_time", "-of", "csv=p=0", path],
        capture_output=True, text=True, timeout=20, check=True).stdout
    ends = []
    for line in out.split():
        parts = [p for p in line.split(",") if p not in ("", "N/A")]
        try:
            ends.append(sum(float(p) for p in parts[:2]))
        except ValueError:
            continue
    return max(ends) if ends else None


def _measure_video(path):
    """Real duration and light of a saved video, measured with ffprobe/ffmpeg.

    Returns {"duration_seconds", "lighting_level", "light_min", "light_max", "frames"}
    or None when ffmpeg is not installed or the file cannot be read (the upload
    then keeps the values the app sent). Never raises.
    """
    ffprobe, ffmpeg = shutil.which("ffprobe"), shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        log.warning("ffmpeg/ffprobe not found: sample duration and light are not measured from the video")
        return None
    try:
        duration = _video_duration(ffprobe, path)
        # passthrough: only the real frames (phone files may claim 120 fps, and
        # ffmpeg would otherwise repeat frames to fill that rate).
        # "-fps_mode" is ffmpeg 5.1+, "-vsync 0" the same for older versions.
        raw = None
        for frame_opt in (["-fps_mode", "passthrough"], ["-vsync", "0"]):
            try:
                raw = subprocess.run(
                    [ffmpeg, "-v", "error", "-i", path, "-an", *frame_opt,
                     "-vf", f"scale={_LIGHT_W}:{_LIGHT_H}:flags=area,format=rgb24",
                     "-f", "rawvideo", "-"],
                    capture_output=True, timeout=60, check=True).stdout
                break
            except subprocess.CalledProcessError:
                continue
        if raw is None:
            raise ValueError("ffmpeg could not decode the video")
        frame_bytes = _LIGHT_W * _LIGHT_H * 3
        n = len(raw) // frame_bytes
        result = {"duration_seconds": round(duration, 3) if duration else None,
                  "lighting_level": None, "light_min": None, "light_max": None, "frames": n}
        if n:
            rgb = np.frombuffer(raw[:n * frame_bytes], dtype=np.uint8).reshape(n, -1, 3).astype(np.float32)
            per_frame = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).mean(axis=1)
            result.update(lighting_level=round(float(per_frame.mean()), 1),
                          light_min=round(float(per_frame.min()), 1),
                          light_max=round(float(per_frame.max()), 1))
        return result
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        log.warning("Could not measure the sample video: %s", exc)
        return None


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _current_user():
    """Return the User row for the JWT identity, or None."""
    user_id = get_jwt_identity()
    return db.session.get(User, user_id)


def _require_admin():
    """
    Returns None if the current user is an admin.
    Otherwise returns a (response, status_code) tuple to short-circuit
    the route, e.g.:  if err := _require_admin(): return err
    """
    user = _current_user()
    if user is None:
        return jsonify({"error": "User not found"}), 404
    # User.role defaults to 'User' (capitalized) in the model, so compare
    # case-insensitively rather than assuming a lowercase 'admin' string.
    if (user.role or "").lower() != "admin":
        return jsonify({"error": "Admin access required"}), 403
    return None


def _iso(dt):
    """UTC datetime -> ISO string ending in 'Z' (the app converts to local time)."""
    return dt.isoformat() + "Z" if dt else None


# ─────────────────────────────────────────────────────────────
# Validation schema
# ─────────────────────────────────────────────────────────────

class DatasetWordSchema(Schema):
    # Model column is String(100) — keep max lengths in sync with user.py.
    urdu_word = fields.Str(required=True, validate=validate.Length(min=1, max=100))
    # english_gloss/domain are nullable in the model, so not required here,
    # but still validated if provided.
    english_gloss = fields.Str(required=False, allow_none=True, validate=validate.Length(max=100))
    domain = fields.Str(required=False, allow_none=True, validate=validate.Length(max=50))


word_schema = DatasetWordSchema()


# ─────────────────────────────────────────────────────────────
# POST /api/dataset/word
# ─────────────────────────────────────────────────────────────

@dataset_bp.route("/word", methods=["POST"])
@jwt_required()
def add_word():
    if err := _require_admin():
        return err

    json_data = request.get_json(silent=True) or {}

    try:
        data = word_schema.load(json_data)
    except ValidationError as e:
        return jsonify({"error": "Validation failed", "details": e.messages}), 400

    # Prevent duplicate Urdu words in the taxonomy
    existing = DatasetWord.query.filter_by(urdu_word=data["urdu_word"]).first()
    if existing:
        return jsonify({"error": "This word already exists in the dataset"}), 409

    word = DatasetWord(
        urdu_word=data["urdu_word"],
        english_gloss=data.get("english_gloss"),
        domain=data.get("domain"),
        sample_count=0,
    )
    db.session.add(word)

    try:
        db.session.commit()
    except IntegrityError:
        # Safety net in case of a race condition past the earlier
        # existence check (urdu_word has a DB-level unique constraint).
        db.session.rollback()
        return jsonify({"error": "This word already exists in the dataset"}), 409

    return jsonify({
        "message": "Word added successfully",
        "word": {
            "id": word.id,
            "urdu_word": word.urdu_word,
            "english_gloss": word.english_gloss,
            "domain": word.domain,
            "sample_count": word.sample_count,
            "created_at": word.created_at.isoformat() if word.created_at else None,
        }
    }), 201


# ─────────────────────────────────────────────────────────────
# GET /api/dataset/words
# ─────────────────────────────────────────────────────────────

@dataset_bp.route("/words", methods=["GET"])
@jwt_required()
def get_words():
    domain_filter = request.args.get("domain")

    query = DatasetWord.query
    if domain_filter:
        query = query.filter_by(domain=domain_filter)

    words = query.order_by(DatasetWord.created_at.desc()).all()

    result = []
    for w in words:
        # sample_count on the row is a cached counter; recompute live too
        # in case samples were added/removed without updating the counter.
        live_count = DatasetSample.query.filter_by(word_id=w.id).count()
        result.append({
            "id": w.id,
            "urdu_word": w.urdu_word,
            "english_gloss": w.english_gloss,
            "domain": w.domain,
            "sample_count": live_count,
            "created_at": w.created_at.isoformat() if w.created_at else None,
        })

    return jsonify({"words": result, "total": len(result)}), 200


# ─────────────────────────────────────────────────────────────
# DELETE /api/dataset/word/<id>
# ─────────────────────────────────────────────────────────────

@dataset_bp.route("/word/<int:word_id>", methods=["DELETE"])
@jwt_required()
def delete_word(word_id):
    if err := _require_admin():
        return err

    word = db.session.get(DatasetWord, word_id)
    if word is None:
        return jsonify({"error": "Word not found"}), 404

    # Remove dependent samples first (no cascade assumed on the FK).
    DatasetSample.query.filter_by(word_id=word.id).delete()
    db.session.delete(word)
    db.session.commit()

    # Also remove this word's recorded videos from disk.
    shutil.rmtree(os.path.join(UPLOAD_ROOT, str(word_id)), ignore_errors=True)

    return jsonify({"message": f"Word '{word.urdu_word}' and its samples were deleted"}), 200


# ─────────────────────────────────────────────────────────────
# GET /api/dataset/statistics
# ─────────────────────────────────────────────────────────────

@dataset_bp.route("/statistics", methods=["GET"])
@jwt_required()
def get_statistics():
    total_words = DatasetWord.query.count()
    total_samples = DatasetSample.query.count()

    words = DatasetWord.query.all()
    per_word = []
    for w in words:
        count = DatasetSample.query.filter_by(word_id=w.id).count()
        per_word.append({
            "word_id": w.id,
            "urdu_word": w.urdu_word,
            "english_gloss": w.english_gloss,
            "sample_count": count,
        })

    # Words below the 50-sample-per-word target (see FYP dataset plan)
    TARGET_SAMPLES_PER_WORD = 50
    under_target = [p for p in per_word if p["sample_count"] < TARGET_SAMPLES_PER_WORD]

    avg_samples = (total_samples / total_words) if total_words else 0

    return jsonify({
        "total_words": total_words,
        "total_samples": total_samples,
        "average_samples_per_word": round(avg_samples, 2),
        "target_samples_per_word": TARGET_SAMPLES_PER_WORD,
        "words_under_target": len(under_target),
        "per_word": per_word,
    }), 200


# ─────────────────────────────────────────────────────────────
# POST /api/dataset/word/<id>/sample   (multipart/form-data)
# ─────────────────────────────────────────────────────────────

@dataset_bp.route("/word/<int:word_id>/sample", methods=["POST"])
@jwt_required()
def upload_sample(word_id):
    """
    Receives ONE recorded take for a word.
    Form fields (at least one of the two files):
        landmarks        (file, JSON, schema 1)  every frame + the chosen 60-frame sign
        video            (file)  .webm / .mp4 / .mov / .mkv  ("Keep video" in the app)
        duration_seconds (float, optional)  app value, used only if nothing better exists
        lighting_level   (float, optional)  app value, used only if nothing better exists
    Everything is checked BEFORE anything is written; a bad file saves nothing.
    """
    if err := _require_admin():
        return err

    user = _current_user()
    word = db.session.get(DatasetWord, word_id)
    if word is None:
        return jsonify({"error": "Word not found"}), 404

    video = request.files.get("video")
    if video is not None and not video.filename:
        video = None
    lm_file = request.files.get("landmarks")
    if lm_file is not None and not lm_file.filename:
        lm_file = None
    if video is None and lm_file is None:
        return jsonify({"error": "No video or landmark file was sent"}), 400

    # ---- 1. check everything first ------------------------------------------
    lm_data = facts = None
    flags = []
    if lm_file is not None:
        raw = lm_file.stream.read(sl.MAX_JSON_BYTES + 1)
        if len(raw) > sl.MAX_JSON_BYTES:
            return jsonify({"error": "Landmark file is too large"}), 400
        try:
            lm_data = json.loads(raw.decode("utf-8"))
            facts = sl.validate(lm_data)
        except (UnicodeDecodeError, ValueError) as exc:
            msg = str(exc) if isinstance(exc, sl.LandmarkError) else "not valid JSON"
            return jsonify({"error": f"Landmark file is not valid: {msg}"}), 400
        flags = sl.compute_flags(lm_data, facts)

    ext = None
    if video is not None:
        ext = video.filename.rsplit(".", 1)[-1].lower() if "." in video.filename else ""
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            return jsonify({
                "error": "Unsupported video type",
                "allowed": sorted(ALLOWED_VIDEO_EXTENSIONS),
            }), 400
        head = video.stream.read(12)
        video.stream.seek(0)
        if not _looks_like_video(head, ext):
            return jsonify({"error": "File content is not a valid video"}), 400

    # ---- 2. write the files (same random name for video and JSON) --------------
    word_dir = os.path.join(UPLOAD_ROOT, str(word.id))
    os.makedirs(word_dir, exist_ok=True)
    stem = uuid.uuid4().hex
    rel_dir = f"uploads/dataset_samples/{word.id}"
    written = []
    try:
        video_rel = None
        measured = {}
        if video is not None:
            video_path = os.path.join(word_dir, f"{stem}.{ext}")
            video.save(video_path)
            written.append(video_path)
            video_rel = f"{rel_dir}/{stem}.{ext}"
            # real length and light, measured from the video itself
            measured = _measure_video(video_path) or {}

        # duration: video > landmark frames > app stopwatch
        duration = measured.get("duration_seconds")
        duration_source = "video" if duration is not None else None
        if duration is None and facts and facts["duration_ms"] is not None:
            duration, duration_source = round(facts["duration_ms"] / 1000.0, 3), "landmarks"
        if duration is None:
            duration = request.form.get("duration_seconds", type=float)
            duration_source = "app" if duration is not None else None
        # light: video > landmark frames (same formula, measured on the phone) > app meter
        light = measured.get("lighting_level")
        light_source = "video" if light is not None else None
        if light is None and facts and facts["light_avg"] is not None:
            light, light_source = round(facts["light_avg"], 1), "landmarks"
        if light is None:
            light = request.form.get("lighting_level", type=float)
            light_source = "app" if light is not None else None

        sample = DatasetSample(
            word_id=word.id,
            file_path=video_rel,
            duration_seconds=duration,
            signer_id=user.id if user else None,
            lighting_level=light,
        )
        if facts is not None:
            sample.landmarks_path = f"{rel_dir}/{stem}.json"
            sample.frame_count = facts["frame_count"]
            sample.hand_frames = facts["hand_frames"]
            sample.sign_ms = facts["sign_ms"]
            sample.sign_frames = facts["sign_frames"]
            sample.fps = round(facts["fps"], 2) if facts["fps"] is not None else None
            sample.dropped_frames = facts["dropped"]
            sample.analysis_rate = facts["rate"]
            sample.flags = ",".join(flags)
            sample.detector = facts["detector"]
        db.session.add(sample)
        db.session.flush()

        if lm_data is not None:
            # what the server decided is stored with the app's data
            lm_data["server"] = {
                "sample_id": sample.id,
                "word_id": word.id,
                "urdu_word": word.urdu_word,
                "label": (word.english_gloss or "").strip(),
                "signer_id": user.id if user else None,
                "received_at": datetime.utcnow().isoformat() + "Z",
                "flags": flags,
                "frame_count": facts["frame_count"],
                "hand_frames": facts["hand_frames"],
                "fps": facts["fps"],
                "video_file": video_rel,
                "duration_seconds": duration,
                "duration_source": duration_source,
                "lighting_level": light,
                "light_source": light_source,
            }
            json_path = os.path.join(word_dir, f"{stem}.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(lm_data, f, ensure_ascii=False, separators=(",", ":"))
            written.append(json_path)

        live_count = DatasetSample.query.filter_by(word_id=word.id).count()
        word.sample_count = live_count
        db.session.commit()
    except Exception:
        db.session.rollback()
        for path in written:
            try:
                os.remove(path)
            except OSError:
                pass
        raise

    return jsonify({
        "message": "Sample saved",
        "sample_id": sample.id,
        "sample_count": live_count,
        "duration_seconds": duration,
        "duration_source": duration_source,
        "lighting_level": light,
        "light_source": light_source,
        "light_min": measured.get("light_min"),
        "light_max": measured.get("light_max"),
        "has_video": video_rel is not None,
        "has_landmarks": facts is not None,
        "flags": flags,
        "frame_count": facts["frame_count"] if facts else None,
        "hand_frames": facts["hand_frames"] if facts else None,
        "sign_ms": facts["sign_ms"] if facts else None,
        "sign_frames": facts["sign_frames"] if facts else None,
        "fps": round(facts["fps"], 2) if facts and facts["fps"] is not None else None,
        "dropped_frames": facts["dropped"] if facts else None,
    }), 201


# ─────────────────────────────────────────────────────────────
# PUT /api/dataset/word/<id>   (edit a word)
# ─────────────────────────────────────────────────────────────

@dataset_bp.route("/word/<int:word_id>", methods=["PUT"])
@jwt_required()
def update_word(word_id):
    if err := _require_admin():
        return err

    word = db.session.get(DatasetWord, word_id)
    if word is None:
        return jsonify({"error": "Word not found"}), 404

    json_data = request.get_json(silent=True) or {}
    try:
        data = word_schema.load(json_data, partial=True)
    except ValidationError as e:
        return jsonify({"error": "Validation failed", "details": e.messages}), 400

    new_urdu = data.get("urdu_word")
    if new_urdu is not None and new_urdu != word.urdu_word:
        clash = DatasetWord.query.filter_by(urdu_word=new_urdu).first()
        if clash and clash.id != word.id:
            return jsonify({"error": "Another word already uses this Urdu text"}), 409
        word.urdu_word = new_urdu
    if "english_gloss" in data:
        word.english_gloss = data["english_gloss"]
    if "domain" in data:
        word.domain = data["domain"]

    try:
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        return jsonify({"error": "Another word already uses this Urdu text"}), 409

    return jsonify({
        "message": "Word updated",
        "word": {
            "id": word.id,
            "urdu_word": word.urdu_word,
            "english_gloss": word.english_gloss,
            "domain": word.domain,
        },
    }), 200


# ─────────────────────────────────────────────────────────────
# GET /api/dataset/word/<id>/samples
# ─────────────────────────────────────────────────────────────

@dataset_bp.route("/word/<int:word_id>/samples", methods=["GET"])
@jwt_required()
def list_samples(word_id):
    if err := _require_admin():
        return err

    word = db.session.get(DatasetWord, word_id)
    if word is None:
        return jsonify({"error": "Word not found"}), 404

    samples = DatasetSample.query.filter_by(word_id=word.id).order_by(DatasetSample.id.asc()).all()
    result = []
    for s in samples:
        captured = getattr(s, "captured_at", None) or getattr(s, "created_at", None)
        result.append({
            "id": s.id,
            "file_path": s.file_path,
            "duration_seconds": s.duration_seconds,
            "lighting_level": s.lighting_level,
            "signer_id": s.signer_id,
            "captured_at": _iso(captured),
            "has_video": bool(s.file_path),
            "has_landmarks": bool(s.landmarks_path),
            "frame_count": s.frame_count,
            "hand_frames": s.hand_frames,
            "sign_ms": s.sign_ms,
            "sign_frames": s.sign_frames,
            "fps": s.fps,
            "dropped_frames": s.dropped_frames,
            "analysis_rate": s.analysis_rate,
            "flags": [f for f in (s.flags or "").split(",") if f],
            "detector": s.detector,
        })
    return jsonify({"samples": result, "total": len(result)}), 200


# ─────────────────────────────────────────────────────────────
# DELETE /api/dataset/sample/<id>
# ─────────────────────────────────────────────────────────────

@dataset_bp.route("/sample/<int:sample_id>", methods=["DELETE"])
@jwt_required()
def delete_sample(sample_id):
    if err := _require_admin():
        return err

    sample = db.session.get(DatasetSample, sample_id)
    if sample is None:
        return jsonify({"error": "Sample not found"}), 404

    word_id = sample.word_id
    paths = [p for p in (sample.file_path, sample.landmarks_path) if p]

    db.session.delete(sample)
    db.session.flush()

    live_count = DatasetSample.query.filter_by(word_id=word_id).count()
    word = db.session.get(DatasetWord, word_id)
    if word is not None:
        word.sample_count = live_count
    db.session.commit()

    # Remove the video and the landmark file from disk (only inside the uploads folder).
    root = os.path.abspath(UPLOAD_ROOT) + os.sep
    prefix = "uploads/dataset_samples/"
    for rel in paths:
        rel = rel.replace("\\", "/")
        if not rel.startswith(prefix):
            continue
        full = os.path.abspath(os.path.join(UPLOAD_ROOT, rel[len(prefix):]))
        if full.startswith(root) and os.path.isfile(full):
            try:
                os.remove(full)
            except OSError as exc:
                log.warning("Could not delete sample file %s: %s", rel, exc)

    return jsonify({"message": "Sample deleted", "sample_count": live_count}), 200
