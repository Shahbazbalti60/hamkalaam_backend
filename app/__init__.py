import logging
import os
from logging.handlers import RotatingFileHandler

from flask import Flask, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_jwt_extended import JWTManager
from flask_bcrypt import Bcrypt
from flask_mail import Mail
from flask_cors import CORS
from werkzeug.exceptions import HTTPException
from app.config import Config

db = SQLAlchemy()
jwt = JWTManager()
bcrypt = Bcrypt()
mail = Mail()

_BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOG_DIR = os.path.join(_BACKEND_ROOT, "logs")
LOG_FILE = os.path.join(LOG_DIR, "hamkalaam.log")
log = logging.getLogger("hamkalaam")


def _debug_on():
    return (os.environ.get("DEBUG") or "").strip().lower() in ("1", "true", "yes", "on")


def _setup_logging(app):
    """logs/hamkalaam.log, 1 MB per file, 5 files in total (1 current + 4 old)."""
    os.makedirs(LOG_DIR, exist_ok=True)
    targets = [log, app.logger, logging.getLogger("waitress")]
    if any(getattr(h, "_hamkalaam", False) for h in log.handlers):
        handler = next(h for h in log.handlers if getattr(h, "_hamkalaam", False))
    else:
        handler = RotatingFileHandler(LOG_FILE, maxBytes=1024 * 1024, backupCount=4,
                                      encoding="utf-8", delay=True)
        handler._hamkalaam = True
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s [%(name)s] %(message)s"))
    for lg in targets:
        if handler not in lg.handlers:
            lg.addHandler(handler)
        if lg.level == logging.NOTSET or lg.level > logging.INFO:
            lg.setLevel(logging.INFO)


def _register_error_handlers(app):
    """Short JSON replies for normal HTTP errors and unexpected crashes.

    Login-token errors (expired / invalid / revoked token) are NOT handled
    here: Flask-JWT-Extended registers its own, more specific handlers for
    them, and Flask always picks the most specific one, so those replies
    stay exactly as before (the app relies on them to renew the token)."""

    @app.errorhandler(HTTPException)
    def _http_error(e):
        if e.code == 413:
            return jsonify({"error": "Request too large (max 50 MB)"}), 413
        return jsonify({"error": e.name}), e.code

    if _debug_on():
        return  # debug mode: let the Flask debugger show the full error

    @app.errorhandler(Exception)
    def _crash(e):
        log.exception("Unhandled error: %s", e)
        return jsonify({"error": "Internal server error"}), 500


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    _setup_logging(app)

    # Initialize extensions
    db.init_app(app)
    jwt.init_app(app)
    bcrypt.init_app(app)
    mail.init_app(app)
    CORS(app)

    _register_error_handlers(app)

    # JWT token blacklist check
    from app.models.user import TokenBlacklist
    @jwt.token_in_blocklist_loader
    def check_if_token_revoked(jwt_header, jwt_payload):
        jti = jwt_payload['jti']
        token = TokenBlacklist.query.filter_by(jti=jti).first()
        return token is not None

    # Register blueprints
    from app.routes.auth import auth_bp
    app.register_blueprint(auth_bp, url_prefix='/api/auth')
    from app.routes.dataset import dataset_bp
    app.register_blueprint(dataset_bp)
    from app.routes.session import session_bp
    app.register_blueprint(session_bp)
    from app.routes.admin import admin_bp
    app.register_blueprint(admin_bp)
    from app.routes.recognition import recognition_bp
    app.register_blueprint(recognition_bp)
    from app.routes.audio import audio_bp
    app.register_blueprint(audio_bp)
    from app.routes.account import account_bp
    app.register_blueprint(account_bp)
    from app.routes.live_test import live_test_bp   # Live Accuracy Test (admin, TEST ONLY clips)
    app.register_blueprint(live_test_bp)
    from app.routes.health import health_bp          # public GET /api/health
    app.register_blueprint(health_bp)
    # Create all tables
    with app.app_context():
        db.create_all()

    return app
