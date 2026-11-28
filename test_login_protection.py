"""test_login_protection.py - Hardening Batch 2: "too many tries" limits and
deactivated users.

Run from the backend folder with the venv:   python test_login_protection.py
Uses a temporary in-memory database only. No e-mail is ever sent (the mail
function is replaced), and the app's handler for the live log file is removed,
so the real database and logs/hamkalaam.log are never touched.
"""
import logging
import os
import threading
import unittest
from datetime import datetime, timedelta

# must be set BEFORE the app is imported (load_dotenv does not override these)
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["REQUIRE_EMAIL_VERIFICATION"] = "false"
os.environ["DEBUG"] = "false"
os.environ["MAIL_USERNAME"] = ""          # second guard: never a real e-mail
TEST_ADMIN_CODE = "test-only-code-456"

from flask_jwt_extended import create_access_token   # noqa: E402

from app import create_app, db, bcrypt               # noqa: E402
from app.models.user import User                     # noqa: E402
import app.routes.account as account                 # noqa: E402
from app.rate_limit import RateLimiter, LIMITS, limiter   # noqa: E402

PASSWORD = "Right12345"
FIXED_CODE = "123456"


def detach_live_log(app):
    """Tests must never write to the real logs/hamkalaam.log."""
    for lg in (logging.getLogger("hamkalaam"), app.logger, logging.getLogger("waitress")):
        for h in [h for h in lg.handlers if getattr(h, "_hamkalaam", False)]:
            lg.removeHandler(h)
            h.close()


class LoginProtectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._saved_send = account._send_mail_code
        cls._saved_code = account._new_code
        account._send_mail_code = lambda *a, **k: True   # no e-mail, no printing
        account._new_code = lambda: FIXED_CODE
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        detach_live_log(cls.app)
        bcrypt._log_rounds = 4                            # fast hashes for tests
        cls.client = cls.app.test_client()
        cls._n = 0

    @classmethod
    def tearDownClass(cls):
        account._send_mail_code = cls._saved_send
        account._new_code = cls._saved_code
        os.environ.pop("ADMIN_SIGNUP_CODE", None)

    def setUp(self):
        with self.app.app_context():
            limiter().reset()

    # ---------- helpers ----------
    def _user(self, role="User", active=True):
        LoginProtectionTests._n += 1
        email = f"person{self._n}@test.local"
        with self.app.app_context():
            u = User(name="Test", email=email, role=role, is_active=active,
                     password_hash=bcrypt.generate_password_hash(PASSWORD).decode())
            db.session.add(u)
            db.session.commit()
            return email, u.id

    def _token(self, user_id, role="User"):
        with self.app.app_context():
            return create_access_token(identity=str(user_id), additional_claims={"role": role})

    def _post(self, path, body, ip="10.0.0.1", token=None):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return self.client.post(path, json=body, headers=headers,
                                environ_base={"REMOTE_ADDR": ip})

    def _get(self, path, token=None, ip="10.0.0.1"):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return self.client.get(path, headers=headers, environ_base={"REMOTE_ADDR": ip})

    def _login(self, email, password, ip="10.0.0.1"):
        return self._post("/api/auth/login", {"email": email, "password": password}, ip)

    def _set_active(self, user_id, value):
        with self.app.app_context():
            db.session.get(User, user_id).is_active = value
            db.session.commit()

    def _assert_429(self, r):
        self.assertEqual(r.status_code, 429, r.get_json())
        body = r.get_json()
        self.assertIn("Too many", body["error"])
        self.assertEqual(body["error"], body["message"])
        self.assertGreater(body["retry_after"], 0)
        self.assertEqual(r.headers.get("Retry-After"), str(body["retry_after"]))

    # ---------- 1 ----------
    def test_01_login_per_email(self):
        a, _ = self._user()
        b, _ = self._user()
        for _ in range(10):
            self.assertEqual(self._login(a, "wrong-pass").status_code, 401)
        r = self._login(a, "wrong-pass")
        self._assert_429(r)
        self.assertIn("minute", r.get_json()["error"])
        # even the right password waits now for that e-mail
        self.assertEqual(self._login(a, PASSWORD).status_code, 429)
        # another e-mail from the same phone still works
        self.assertEqual(self._login(b, PASSWORD).status_code, 200)

        # a success clears the count of that e-mail
        c, _ = self._user()
        for _ in range(9):
            self._login(c, "wrong-pass", ip="10.0.0.9")
        self.assertEqual(self._login(c, PASSWORD, ip="10.0.0.9").status_code, 200)
        for _ in range(10):
            self.assertEqual(self._login(c, "wrong-pass", ip="10.0.0.9").status_code, 401)
        self.assertEqual(self._login(c, "wrong-pass", ip="10.0.0.9").status_code, 429)

    # ---------- 2 ----------
    def test_02_login_per_ip(self):
        for i in range(30):
            self.assertEqual(self._login(f"nobody{i}@test.local", "wrong-pass", ip="10.0.0.2").status_code, 401)
        self._assert_429(self._login("nobody-new@test.local", "wrong-pass", ip="10.0.0.2"))
        # another phone is not affected
        self.assertEqual(self._login("nobody-new@test.local", "wrong-pass", ip="10.0.0.3").status_code, 401)

    # ---------- 3 ----------
    def test_03_many_good_logins_never_blocked(self):
        user, _ = self._user()
        admin, _ = self._user(role="Admin")
        for i in range(50):
            email = admin if i % 2 else user
            self.assertEqual(self._login(email, PASSWORD).status_code, 200, i)

    # ---------- 4 ----------
    def test_04_forgot_password(self):
        email, _ = self._user()
        for _ in range(5):
            self.assertEqual(self._post("/api/auth/password/forgot", {"email": email}).status_code, 200)
        self._assert_429(self._post("/api/auth/password/forgot", {"email": email}))
        # an unknown e-mail gets the same answers (nothing is revealed)
        for _ in range(5):
            self.assertEqual(self._post("/api/auth/password/forgot", {"email": "ghost@test.local"}).status_code, 200)
        self._assert_429(self._post("/api/auth/password/forgot", {"email": "ghost@test.local"}))
        # per IP: 20 in total from one phone (10 already used above)
        for i in range(10):
            self.assertEqual(self._post("/api/auth/password/forgot", {"email": f"g{i}@test.local"}).status_code, 200)
        self._assert_429(self._post("/api/auth/password/forgot", {"email": "g-new@test.local"}))

    # ---------- 5 ----------
    def test_05_reset_code_used_up(self):
        email, _ = self._user()
        self.assertEqual(self._post("/api/auth/password/forgot", {"email": email}).status_code, 200)
        body = {"email": email, "code": "000000", "new_password": "NewPass123"}
        for _ in range(4):
            self.assertEqual(self._post("/api/auth/password/reset", body).status_code, 400)
        r = self._post("/api/auth/password/reset", body)            # 5th wrong
        self.assertEqual(r.status_code, 429)
        self.assertIn("ask for a new code", r.get_json()["error"])
        with self.app.app_context():
            rec = account.PasswordResetCode.query.filter_by(
                user_id=User.query.filter_by(email=email).first().id).first()
            self.assertTrue(rec.used)
        # even the right code is refused now
        good = dict(body, code=FIXED_CODE)
        self.assertEqual(self._post("/api/auth/password/reset", good).status_code, 429)
        self.assertEqual(self._login(email, "NewPass123").status_code, 401)
        # a new code works
        self.assertEqual(self._post("/api/auth/password/forgot", {"email": email}).status_code, 200)
        self.assertEqual(self._post("/api/auth/password/reset", good).status_code, 200)
        self.assertEqual(self._login(email, "NewPass123").status_code, 200)

    def test_05b_wrong_codes_per_ip(self):
        for i in range(30):
            r = self._post("/api/auth/password/reset",
                           {"email": f"x{i}@test.local", "code": "000000", "new_password": "NewPass123"},
                           ip="10.0.0.5")
            self.assertEqual(r.status_code, 400)
        self._assert_429(self._post("/api/auth/verify-email",
                                    {"email": "y@test.local", "code": "000000"}, ip="10.0.0.5"))

    # ---------- 6 ----------
    def test_06_verify_code_used_up(self):
        email, uid = self._user()
        with self.app.app_context():
            account.issue_verification_code(db.session.get(User, uid))
        self.assertEqual(self._login(email, PASSWORD).status_code, 403)   # not verified yet
        body = {"email": email, "code": "000000"}
        for _ in range(4):
            self.assertEqual(self._post("/api/auth/verify-email", body).status_code, 400)
        r = self._post("/api/auth/verify-email", body)
        self.assertEqual(r.status_code, 429)
        self.assertIn("ask for a new code", r.get_json()["error"])
        good = {"email": email, "code": FIXED_CODE}
        self.assertEqual(self._post("/api/auth/verify-email", good).status_code, 429)
        # a new code (after the 60 s wait) works
        with self.app.app_context():
            account.EmailVerificationCode.query.filter_by(user_id=uid).update(
                {"created_at": datetime.utcnow() - timedelta(minutes=2)})
            db.session.commit()
        self.assertEqual(self._post("/api/auth/verify-email/resend", {"email": email}).status_code, 200)
        self.assertEqual(self._post("/api/auth/verify-email", good).status_code, 200)
        self.assertEqual(self._login(email, PASSWORD).status_code, 200)

    # ---------- 7 ----------
    def test_07_resend(self):
        def unverified():
            email, uid = self._user()
            with self.app.app_context():
                account.issue_verification_code(db.session.get(User, uid))
            return email, uid

        def age_codes(uid):
            with self.app.app_context():
                account.EmailVerificationCode.query.filter_by(user_id=uid).update(
                    {"created_at": datetime.utcnow() - timedelta(minutes=2)})
                db.session.commit()

        # the 60-second wait still works
        a, _ = unverified()
        r = self._post("/api/auth/verify-email/resend", {"email": a}, ip="10.0.0.7")
        self.assertEqual(r.status_code, 429)
        self.assertLessEqual(r.get_json()["retry_after"], 60)
        self.assertIn("seconds", r.get_json()["error"])

        # 5 per hour per e-mail
        with self.app.app_context():
            limiter().reset()
        b, uid = unverified()
        for _ in range(5):
            age_codes(uid)
            self.assertEqual(self._post("/api/auth/verify-email/resend", {"email": b}, ip="10.0.0.7").status_code, 200)
        age_codes(uid)
        r = self._post("/api/auth/verify-email/resend", {"email": b}, ip="10.0.0.7")
        self._assert_429(r)
        self.assertGreater(r.get_json()["retry_after"], 60)

        # 20 per hour per IP (5 counted above; a refused try is not counted)
        for i in range(15):
            self.assertEqual(self._post("/api/auth/verify-email/resend", {"email": f"r{i}@test.local"},
                                        ip="10.0.0.7").status_code, 200)
        self._assert_429(self._post("/api/auth/verify-email/resend", {"email": "r-new@test.local"}, ip="10.0.0.7"))

    # ---------- 8 ----------
    def test_08_signup(self):
        def signup(email, ip, **extra):
            body = {"name": "New Person", "email": email, "password": "Test12345"}
            body.update(extra)
            return self._post("/api/auth/register", body, ip)

        for i in range(20):
            self.assertEqual(signup(f"new{i}@test.local", "10.0.0.8").status_code, 201)
        self._assert_429(signup("new-last@test.local", "10.0.0.8"))

        os.environ["ADMIN_SIGNUP_CODE"] = TEST_ADMIN_CODE
        try:
            for i in range(5):
                r = signup(f"adm{i}@test.local", "10.0.0.18", role="Admin", admin_code="wrong")
                self.assertEqual(r.status_code, 403)
            self._assert_429(signup("adm-x@test.local", "10.0.0.18", role="Admin", admin_code="wrong"))
            # even the right code waits now on that phone; nothing was created
            self._assert_429(signup("adm-y@test.local", "10.0.0.18", role="Admin", admin_code=TEST_ADMIN_CODE))
            # a normal sign-up from the same phone still works
            self.assertEqual(signup("normal@test.local", "10.0.0.18").status_code, 201)
            # the right code from another phone works
            self.assertEqual(signup("adm-ok@test.local", "10.0.0.19", role="Admin",
                                    admin_code=TEST_ADMIN_CODE).status_code, 201)
        finally:
            os.environ.pop("ADMIN_SIGNUP_CODE", None)
        with self.app.app_context():
            self.assertIsNone(User.query.filter_by(email="adm-y@test.local").first())

    # ---------- 9 ----------
    def test_09_deactivated_user(self):
        email, uid = self._user()
        token = self._token(uid)
        self.assertEqual(self._get("/api/session/history", token).status_code, 200)

        self._set_active(uid, False)
        r = self._login(email, PASSWORD)
        self.assertEqual(r.status_code, 403)
        self.assertIn("turned off", r.get_json()["message"])
        self.assertNotIn("verification_required", r.get_json())
        # wrong password still says only "invalid" (nothing revealed)
        self.assertEqual(self._login(email, "wrong-pass").status_code, 401)

        r = self._get("/api/session/history", token)
        self.assertEqual(r.status_code, 401)
        self.assertIn("turned off", r.get_json()["msg"])
        self.assertEqual(self._post("/api/auth/renew", {}, token=token).status_code, 401)

        self._set_active(uid, True)
        self.assertEqual(self._get("/api/session/history", token).status_code, 200)
        self.assertEqual(self._login(email, PASSWORD).status_code, 200)

    # ---------- 10 ----------
    def test_10_token_errors_unchanged(self):
        _, uid = self._user()
        with self.app.app_context():
            expired = create_access_token(identity=str(uid), expires_delta=timedelta(seconds=-10))
        r = self._get("/api/session/history", expired)
        self.assertEqual((r.status_code, r.get_json()), (401, {"msg": "Token has expired"}))
        r = self._get("/api/session/history", "garbage")
        self.assertEqual((r.status_code, r.get_json()), (422, {"msg": "Not enough segments"}))
        r = self._get("/api/session/history")
        self.assertEqual((r.status_code, r.get_json()), (401, {"msg": "Missing Authorization Header"}))
        # logged-out token
        token = self._token(uid)
        self.assertEqual(self._post("/api/auth/logout", {}, token=token).status_code, 200)
        r = self._get("/api/session/history", token)
        self.assertEqual((r.status_code, r.get_json()), (401, {"msg": "Token has been revoked"}))

    # ---------- 11 ----------
    def test_11_admin_role_checked(self):
        _, user_id = self._user()
        _, admin_id = self._user(role="Admin")
        user_tok = self._token(user_id)
        admin_tok = self._token(admin_id, role="Admin")
        for path in ("/api/auth/users", "/api/admin/users"):
            self.assertEqual(self._get(path, user_tok).status_code, 403, path)
            self.assertEqual(self._get(path, admin_tok).status_code, 200, path)
        # a token that SAYS admin, for a user who is not admin any more
        fake = self._token(user_id, role="Admin")
        for path in ("/api/auth/users", "/api/admin/users"):
            self.assertEqual(self._get(path, fake).status_code, 403, path)

    # ---------- 12 ----------
    def test_12_counter_is_thread_safe(self):
        lim = RateLimiter()
        name, (limit, _) = "login_ip", LIMITS["login_ip"]

        def many_records():
            for _ in range(1000):
                lim.record([(name, "k1")])
        threads = [threading.Thread(target=many_records) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(lim.count(name, "k1"), 8000)

        allowed = []

        def many_hits():
            n = 0
            for _ in range(200):
                if lim.hit([(name, "k2")]) is None:
                    n += 1
            allowed.append(n)
        threads = [threading.Thread(target=many_hits) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(sum(allowed), limit)

        # the window slides: after the window the key is free again (fake clock)
        now = [1000.0]
        lim2 = RateLimiter(clock=lambda: now[0])
        for _ in range(limit):
            lim2.record([(name, "k3")])
        self.assertEqual(lim2.check([(name, "k3")]), LIMITS[name][1])
        now[0] += LIMITS[name][1] - 1
        self.assertEqual(lim2.check([(name, "k3")]), 1)
        now[0] += 1
        self.assertIsNone(lim2.check([(name, "k3")]))
        self.assertEqual(lim2.count(name, "k3"), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
