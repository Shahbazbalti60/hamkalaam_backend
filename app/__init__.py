from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from flask_jwt_extended import JWTManager
from flask_bcrypt import Bcrypt
from flask_mail import Mail
from flask_cors import CORS
from app.config import Config

db = SQLAlchemy()
jwt = JWTManager()
bcrypt = Bcrypt()
mail = Mail()

def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    # Initialize extensions
    db.init_app(app)
    jwt.init_app(app)
    bcrypt.init_app(app)
    mail.init_app(app)
    CORS(app)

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
    # Create all tables
    with app.app_context():
        db.create_all()

    return app