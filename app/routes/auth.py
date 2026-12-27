from flask import Blueprint, request, jsonify
from flask_jwt_extended import (
    create_access_token, create_refresh_token,
    jwt_required, get_jwt_identity, get_jwt
)
from app import db, bcrypt
from app.models.user import User, UserProfile, TokenBlacklist
from app.routes.account import (
    verification_required, is_unverified, issue_verification_code,
    DEACTIVATED, TokenRevocation,
)
from app.rate_limit import limiter, client_ip, email_key, too_many
from datetime import datetime, timezone
import hmac
import os

auth_bp = Blueprint('auth', __name__)

NAME_MAX_LENGTH = 100  # same as the users.name column
WRONG_ADMIN_CODE = 'Wrong admin access code. No account was created.'


def _clean_name(value):
    """Returns (name, error message). The name must be text, 1-100 characters."""
    if not isinstance(value, str) or not value.strip():
        return None, 'Name is required'
    name = value.strip()
    if len(name) > NAME_MAX_LENGTH:
        return None, f'Name must be at most {NAME_MAX_LENGTH} characters'
    return name, None


def signup_role(data):
    """Role for a new account -> (role, error message).

    The 'role' sent by the client is never trusted. A new account is always
    'User', unless the request asks for admin AND 'admin_code' matches the
    ADMIN_SIGNUP_CODE environment variable. If that variable is missing or
    empty, admin sign-up is switched off. The code is never printed or logged.
    """
    wants_admin = str(data.get('role') or '').strip().lower() == 'admin'
    if not wants_admin:
        return 'User', None
    expected = (os.environ.get('ADMIN_SIGNUP_CODE') or '').strip()
    if not expected:
        return None, 'Admin sign-up is turned off on this server.'
    given = data.get('admin_code')
    if not isinstance(given, str) or not given.strip():
        return None, 'Admin access code is required to create an admin account.'
    if not hmac.compare_digest(given.strip().encode('utf-8'), expected.encode('utf-8')):
        return None, WRONG_ADMIN_CODE
    return 'Admin', None


# ── Register ──────────────────────────────────────────────
@auth_bp.route('/register', methods=['POST'])
def register():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}

    # Batch 2: sign-up tries per IP (every try counts)
    ip = client_ip()
    wait = limiter().hit([('register_ip', ip)])
    if wait:
        return too_many(wait)

    name = data.get('name')
    email = data.get('email')
    password = data.get('password')

    if not name or not email or not password:
        return jsonify({'message': 'All fields are required'}), 400
    if not isinstance(email, str) or not isinstance(password, str):
        return jsonify({'message': 'Email and password must be text'}), 400
    name, name_error = _clean_name(name)
    if name_error:
        return jsonify({'message': name_error}), 400

    # Batch 2: wrong admin codes per IP, so the code cannot be guessed
    if str(data.get('role') or '').strip().lower() == 'admin':
        wait = limiter().check([('admin_code_ip', ip)])
        if wait:
            return too_many(wait)

    role, role_error = signup_role(data)
    if role_error:
        if role_error == WRONG_ADMIN_CODE:
            limiter().record([('admin_code_ip', ip)])
        return jsonify({'message': role_error}), 403

    if User.query.filter_by(email=email).first():
        return jsonify({'message': 'Email already in use'}), 400

    if len(password) < 8:
        return jsonify({'message': 'Password must be at least 8 characters'}), 400

    password_hash = bcrypt.generate_password_hash(password).decode('utf-8')
    user = User(name=name, email=email, password_hash=password_hash,
                role=role, is_active=True)
    db.session.add(user)
    db.session.flush()

    profile = UserProfile(user_id=user.id, display_name=name)
    db.session.add(profile)
    db.session.commit()

    # FR-02: when REQUIRE_EMAIL_VERIFICATION=true the account stays
    # unverified until the e-mailed 6-digit code is entered.
    if verification_required():
        email_sent = issue_verification_code(user)
        return jsonify({
            'message': 'Account created. Enter the 6-digit code we sent to verify your e-mail.',
            'verification_required': True,
            'email': user.email,
            'email_sent': email_sent,
        }), 201

    return jsonify({'message': 'Account created successfully'}), 201

# ── Login ──────────────────────────────────────────────────
@auth_bp.route('/login', methods=['POST'])
def login():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    email = data.get('email')
    password = data.get('password')

    if not email or not password:
        return jsonify({'message': 'Email and password are required'}), 400
    if not isinstance(email, str) or not isinstance(password, str):
        return jsonify({'message': 'Email and password must be text'}), 400

    # Batch 2: only FAILED logins are counted (per e-mail and per IP);
    # a successful login clears that e-mail's count.
    tries = [('login_email', email_key(email)), ('login_ip', client_ip())]
    wait = limiter().check(tries)
    if wait:
        return too_many(wait)

    user = User.query.filter_by(email=email).first()

    if not user or not bcrypt.check_password_hash(user.password_hash, password):
        limiter().record(tries)
        return jsonify({'message': 'Invalid email or password'}), 401

    limiter().clear('login_email', email_key(email))

    if not user.is_active:
        return jsonify({'message': DEACTIVATED}), 403

    # Checked AFTER the password, so this cannot be used to find out
    # which e-mails exist.
    if is_unverified(user):
        return jsonify({
            'message': 'Please verify your email first',
            'verification_required': True,
            'email': user.email,
        }), 403

    access_token = create_access_token(
        identity=str(user.id),
        additional_claims={
            'role': user.role,
            'name': user.name,
            'email': user.email
        }
    )
    refresh_token = create_refresh_token(identity=str(user.id))

    return jsonify({
        'access_token': access_token,
        'refresh_token': refresh_token,
        'user': user.to_dict()
    }), 200

# ── Refresh Token ──────────────────────────────────────────
@auth_bp.route('/refresh', methods=['POST'])
@jwt_required(refresh=True)
def refresh():
    identity = get_jwt_identity()
    user = db.session.get(User, int(identity))
    if user is None:
        return jsonify({'message': 'User not found'}), 401
    if not user.is_active:
        return jsonify({'message': 'Account is deactivated'}), 403
    # A password reset cancels every token issued before it (SRDS FR-06).
    # The general check in account.py only looks at access tokens, so the
    # refresh token is checked here.
    issued_at = get_jwt().get('iat')
    record = db.session.get(TokenRevocation, user.id)
    if record is not None and issued_at is not None:
        cutoff = record.revoked_before.replace(tzinfo=timezone.utc).timestamp()
        if issued_at < cutoff:
            return jsonify({'message': 'Token has been revoked. Please log in again.'}), 401
    access_token = create_access_token(
        identity=identity,
        additional_claims={
            'role': user.role,
            'name': user.name,
            'email': user.email
        }
    )
    # Sliding 30 days: a new refresh token with each refresh.
    refresh_token = create_refresh_token(identity=identity)
    return jsonify({'access_token': access_token, 'refresh_token': refresh_token}), 200

# ── Logout ─────────────────────────────────────────────────
# Accepts an access token or a refresh token, so the app can cancel both.
@auth_bp.route('/logout', methods=['POST'])
@jwt_required(verify_type=False)
def logout():
    jti = get_jwt()['jti']
    blacklisted = TokenBlacklist(jti=jti)
    db.session.add(blacklisted)
    db.session.commit()
    return jsonify({'message': 'Logged out successfully'}), 200

# ── Get Profile ────────────────────────────────────────────
@auth_bp.route('/profile', methods=['GET'])
@jwt_required()
def get_profile():
    identity = get_jwt_identity()
    user = User.query.get(int(identity))
    if not user:
        return jsonify({'message': 'User not found'}), 404
    return jsonify(user.to_dict()), 200

# ── Update Profile ─────────────────────────────────────────
@auth_bp.route('/profile', methods=['PUT'])
@jwt_required()
def update_profile():
    identity = get_jwt_identity()
    user = User.query.get(int(identity))
    if not user:
        return jsonify({'message': 'User not found'}), 404

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    if 'name' in data:
        name, name_error = _clean_name(data['name'])
        if name_error:
            return jsonify({'message': name_error}), 400
        user.name = name
        if user.profile:
            user.profile.display_name = name
            user.profile.updated_at = datetime.utcnow()

    db.session.commit()
    return jsonify({'message': 'Profile updated', 'user': user.to_dict()}), 200

# ── Get All Users (Admin) ──────────────────────────────────
@auth_bp.route('/users', methods=['GET'])
@jwt_required()
def get_users():
    # The role is read from the database, not from the token, so a user
    # whose admin role was removed loses access at once.
    user = db.session.get(User, int(get_jwt_identity()))
    if user is None or (user.role or '').lower() != 'admin':
        return jsonify({'message': 'Admin access required'}), 403

    users = User.query.all()
    return jsonify([u.to_dict() for u in users]), 200
