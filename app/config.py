from datetime import timedelta
import os
from dotenv import load_dotenv

load_dotenv()

MIN_JWT_SECRET_LENGTH = 32


def _required_secrets():
    """Reads SECRET_KEY and JWT_SECRET_KEY from .env. Stops the server with a
    clear message if one is missing or the JWT secret is too short.
    The values themselves are never printed."""
    secret_key = (os.getenv('SECRET_KEY') or '').strip()
    jwt_secret = (os.getenv('JWT_SECRET_KEY') or '').strip()
    problems = []
    if not secret_key:
        problems.append('SECRET_KEY is missing in .env')
    if not jwt_secret:
        problems.append('JWT_SECRET_KEY is missing in .env')
    elif len(jwt_secret) < MIN_JWT_SECRET_LENGTH:
        problems.append(f'JWT_SECRET_KEY in .env must be at least {MIN_JWT_SECRET_LENGTH} characters long')
    if problems:
        raise SystemExit('HamKalaam server cannot start: ' + '; '.join(problems) + '.')
    return secret_key, jwt_secret


_SECRET_KEY, _JWT_SECRET_KEY = _required_secrets()


class Config:
    SECRET_KEY = _SECRET_KEY
    JWT_SECRET_KEY = _JWT_SECRET_KEY
    SQLALCHEMY_DATABASE_URI = os.getenv('DATABASE_URL')
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=8)
    # 30 days, sliding: every /api/auth/refresh hands out a new refresh token,
    # so a user who opens the app at least once a month stays logged in.
    JWT_REFRESH_TOKEN_EXPIRES = timedelta(days=30)
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB per request (bigger -> 413)
    MAIL_SERVER = 'smtp.gmail.com'
    MAIL_PORT = 587
    MAIL_USE_TLS = True
    MAIL_USERNAME = os.getenv('MAIL_USERNAME')
    MAIL_PASSWORD = os.getenv('MAIL_PASSWORD')
    MAIL_DEFAULT_SENDER = os.getenv('MAIL_DEFAULT_SENDER')
