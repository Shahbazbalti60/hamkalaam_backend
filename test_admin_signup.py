"""test_admin_signup.py - admin sign-up needs the ADMIN_SIGNUP_CODE.

Run from the backend folder with the venv:   python test_admin_signup.py
Uses a temporary in-memory database and a made-up test code, so your real
database and your real code in .env are never touched or read.
"""
import os
import unittest

# must be set BEFORE the app is imported (load_dotenv does not override these)
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["REQUIRE_EMAIL_VERIFICATION"] = "false"
TEST_CODE = "test-only-code-123"

from app import create_app, db          # noqa: E402
from app.models.user import User        # noqa: E402


class AdminSignupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def setUp(self):
        os.environ["ADMIN_SIGNUP_CODE"] = TEST_CODE

    def tearDown(self):
        os.environ.pop("ADMIN_SIGNUP_CODE", None)

    def _signup(self, email, **extra):
        body = {"name": "Test Person", "email": email, "password": "Test12345"}
        body.update(extra)
        return self.client.post("/api/auth/register", json=body)

    def _role(self, email):
        with self.app.app_context():
            u = User.query.filter_by(email=email).first()
            return None if u is None else u.role

    def test_1_deaf_user_is_user(self):
        r = self._signup("deaf1@test.local", role="User")
        self.assertEqual(r.status_code, 201)
        self.assertEqual(self._role("deaf1@test.local"), "User")

    def test_2_admin_wrong_code_rejected(self):
        r = self._signup("admin_wrong@test.local", role="Admin", admin_code="wrong")
        self.assertEqual(r.status_code, 403)
        self.assertIsNone(self._role("admin_wrong@test.local"))

    def test_3_admin_right_code_is_admin(self):
        r = self._signup("admin_ok@test.local", role="Admin", admin_code=TEST_CODE)
        self.assertEqual(r.status_code, 201)
        self.assertEqual(self._role("admin_ok@test.local"), "Admin")

    def test_4_admin_without_code_rejected(self):
        r = self._signup("admin_nocode@test.local", role="Admin")
        self.assertEqual(r.status_code, 403)
        self.assertIsNone(self._role("admin_nocode@test.local"))

    def test_5_admin_disabled_when_variable_missing(self):
        os.environ.pop("ADMIN_SIGNUP_CODE", None)
        r = self._signup("admin_off@test.local", role="Admin", admin_code=TEST_CODE)
        self.assertEqual(r.status_code, 403)
        self.assertIsNone(self._role("admin_off@test.local"))

    def test_6_admin_disabled_when_variable_empty(self):
        os.environ["ADMIN_SIGNUP_CODE"] = "  "
        r = self._signup("admin_empty@test.local", role="Admin", admin_code="  ")
        self.assertEqual(r.status_code, 403)
        self.assertIsNone(self._role("admin_empty@test.local"))

    def test_7_other_roles_become_user(self):
        r = self._signup("weird@test.local", role="SuperUser")
        self.assertEqual(r.status_code, 201)
        self.assertEqual(self._role("weird@test.local"), "User")

    def test_8_code_not_in_response(self):
        r = self._signup("admin_wrong2@test.local", role="Admin", admin_code="nope")
        self.assertNotIn(TEST_CODE, r.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main(verbosity=1)
