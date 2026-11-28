"""
app/routes/health.py

Public health check (no login needed):
    GET /api/health -> {"status": "ok", "database": bool,
                        "model_loaded": bool, "model_files_found": bool}

Shows only yes/no values: no secrets, no paths, no error text.
"model_loaded" stays false until the model is first used (it loads lazily).
"""
import logging
import os

from flask import Blueprint, jsonify

from app import db

health_bp = Blueprint("health", __name__, url_prefix="/api")
log = logging.getLogger("hamkalaam.health")


@health_bp.route("/health", methods=["GET"])
def health():
    try:
        db.session.execute(db.text("SELECT 1"))
        database = True
    except Exception as exc:
        db.session.rollback()
        log.warning("Health check: database not reachable: %s", exc)
        database = False

    model_loaded = False
    model_files_found = False
    try:
        from app.ai import forest_classifier as fm
        from app.routes.recognition import _sequence_classifier as clf
        model_loaded = bool(clf.is_loaded)
        model_dir = clf._model_dir
        model_files_found = all(
            os.path.isfile(os.path.join(model_dir, getattr(clf, attr, getattr(fm, attr))))
            for attr in ("MODEL_FILE", "LABELS_FILE"))
    except Exception as exc:
        log.warning("Health check: model status not available: %s", exc)

    return jsonify({
        "status": "ok",
        "database": database,
        "model_loaded": model_loaded,
        "model_files_found": model_files_found,
    }), 200
