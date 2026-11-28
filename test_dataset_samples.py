"""test_dataset_samples.py - Stage 2: landmark uploads, flags, delete, list,
the column migration and the export script.

Run from the backend folder with the venv:   python test_dataset_samples.py
Uses a temporary in-memory database, a temporary upload folder and temporary
files only. The real database, uploads and psl_sequences.npz are never touched.
"""
import io
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest

# must be set BEFORE the app is imported (load_dotenv does not override these)
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["REQUIRE_EMAIL_VERIFICATION"] = "false"
os.environ["DEBUG"] = "false"

import numpy as np                                        # noqa: E402
from flask_jwt_extended import create_access_token        # noqa: E402

from app import create_app, db, bcrypt                    # noqa: E402
from app.models.user import User, DatasetWord, DatasetSample  # noqa: E402
import app.routes.dataset as ds                           # noqa: E402
import add_sample_columns                                 # noqa: E402
import export_dataset_samples                             # noqa: E402

FFMPEG = shutil.which("ffmpeg")


def detach_live_log(app):
    """Tests must never write to the real logs/hamkalaam.log: remove the app's file handler."""
    for lg in (logging.getLogger("hamkalaam"), app.logger, logging.getLogger("waitress")):
        for h in [h for h in lg.handlers if getattr(h, "_hamkalaam", False)]:
            lg.removeHandler(h)
            h.close()


def hand_block(x=0.5, y=0.5):
    """21 points around (x, y): 63 numbers."""
    out = []
    for p in range(21):
        out += [x + 0.01 * (p % 5), y + 0.01 * (p // 5), -0.01]
    return out


def make_payload(n=99, fps=30.0, hand=(10, 80), kx=0.444, edge=False, dropped=0,
                 light=140.0, limits=(80, 200), best=True, segments=1, cut=False,
                 two_hands=False, rate=0.25):
    """A landmark JSON like the app sends (analysis = mp.analyseVideo() result)."""
    frames = []
    for i in range(n):
        t = round(i * 1000.0 / fps, 1)
        on = hand[0] <= i < hand[1]
        if on:
            f = hand_block(0.5, 0.99 if edge else 0.5) + (hand_block(0.3, 0.5) if two_hands else [0.0] * 63)
        else:
            f = [0.0] * 126
        frames.append({"t": t, "h": (2 if two_hands else 1) if on else 0, "f": f})
    hand_frames = [fr for fr in frames if fr["h"]]
    b = None
    if best and hand_frames:
        start, end = hand_frames[0]["t"], hand_frames[-1]["t"]
        b = {"frames": [hand_frames[0]["f"]] * 60, "handFrames": 60, "rawCount": len(hand_frames),
             "rawHandFrames": len(hand_frames), "durationMs": round(end - start),
             "startT": start, "endT": end, "cutAtLimit": cut}
    segs = [{"startT": 0, "endT": 1, "durationMs": 1, "rawCount": 1, "rawHandFrames": 1}] * segments if b else []
    return {
        "schema": 1,
        "app": {"device": "test phone", "camera": "front", "detector": "tasks-vision 0.10.20 test",
                "limits": {"min": limits[0], "max": limits[1]}, "keep_video": False},
        "analysis": {"ok": True, "rate": rate, "videoWidth": 480, "videoHeight": 720, "aspectRef": 1.5,
                     "kx": kx, "durationMs": round(n * 1000.0 / fps), "frameCount": n, "dropped": dropped,
                     "errors": 0, "fps": fps, "light": {"avg": light, "min": light - 5, "max": light + 5},
                     "handFrames": len(hand_frames), "twoHandFrames": 0, "segments": segs,
                     "discarded": 0, "best": b, "frames": frames},
    }


class SampleUploadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        detach_live_log(cls.app)
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()
        cls.tmp = tempfile.mkdtemp(prefix="hk_test_samples_")
        cls.old_root = ds.UPLOAD_ROOT
        ds.UPLOAD_ROOT = os.path.join(cls.tmp, "uploads", "dataset_samples")
        with cls.app.app_context():
            admin = User(name="A", email="admin@example.com", role="Admin", is_active=True,
                         password_hash=bcrypt.generate_password_hash("password123").decode())
            plain = User(name="U", email="user@example.com", role="User", is_active=True,
                         password_hash=bcrypt.generate_password_hash("password123").decode())
            you = DatasetWord(urdu_word="آپ", english_gloss="you", sample_count=0)
            other = DatasetWord(urdu_word="غیر", english_gloss="notaword", sample_count=0)
            db.session.add_all([admin, plain, you, other])
            db.session.commit()
            cls.H = {"Authorization": "Bearer " + create_access_token(identity=str(admin.id))}
            cls.HU = {"Authorization": "Bearer " + create_access_token(identity=str(plain.id))}
            cls.you, cls.other, cls.admin_id = you.id, other.id, admin.id

    @classmethod
    def tearDownClass(cls):
        ds.UPLOAD_ROOT = cls.old_root
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---- helpers -------------------------------------------------------------
    def post(self, word_id=None, payload=None, raw=None, video=None, headers=None, **form):
        data = dict(form)
        if payload is not None:
            raw = json.dumps(payload).encode()
        if raw is not None:
            data["landmarks"] = (io.BytesIO(raw), "take.json")
        if video is not None:
            data["video"] = video
        return self.client.post(f"/api/dataset/word/{word_id or self.you}/sample", headers=headers or self.H,
                                data=data, content_type="multipart/form-data")

    def files(self):
        out = []
        for d, _, fs in os.walk(ds.UPLOAD_ROOT):
            out += [os.path.join(d, f) for f in fs]
        return sorted(out)

    def rows(self):
        with self.app.app_context():
            return DatasetSample.query.count()

    def abs_path(self, rel):
        return os.path.join(ds.UPLOAD_ROOT, rel.split("uploads/dataset_samples/", 1)[1])

    # ---- uploads ---------------------------------------------------------------
    def test_landmarks_only(self):
        r = self.post(payload=make_payload())
        self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
        d = r.get_json()
        self.assertTrue(d["has_landmarks"])
        self.assertFalse(d["has_video"])
        self.assertEqual(d["frame_count"], 99)
        self.assertEqual(d["hand_frames"], 70)
        self.assertEqual(d["sign_frames"], 70)
        self.assertEqual(d["flags"], [])
        self.assertEqual(d["duration_source"], "landmarks")
        self.assertAlmostEqual(d["duration_seconds"], 3.3, places=2)
        self.assertEqual(d["light_source"], "landmarks")
        with self.app.app_context():
            s = db.session.get(DatasetSample, d["sample_id"])
            self.assertIsNone(s.file_path)
            self.assertEqual(s.frame_count, 99)
            self.assertEqual(s.dropped_frames, 0)
            self.assertEqual(s.analysis_rate, 0.25)
            self.assertEqual(s.flags, "")
            self.assertTrue(s.detector.startswith("tasks-vision"))
            path = self.abs_path(s.landmarks_path)
        with open(path, encoding="utf-8") as f:
            stored = json.load(f)
        self.assertEqual(len(stored["analysis"]["frames"]), 99)      # EVERY frame kept
        self.assertEqual(stored["server"]["label"], "you")
        self.assertEqual(stored["server"]["signer_id"], self.admin_id)

    @unittest.skipUnless(FFMPEG, "ffmpeg not installed")
    def test_landmarks_and_video(self):
        vid = os.path.join(self.tmp, "grey.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x808080:s=720x480:r=30:d=2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", vid], check=True)
        with open(vid, "rb") as f:
            r = self.post(payload=make_payload(), video=(io.BytesIO(f.read()), "take.mp4"))
        self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
        d = r.get_json()
        self.assertTrue(d["has_video"] and d["has_landmarks"])
        self.assertEqual(d["duration_source"], "video")       # the video wins over the frames
        self.assertAlmostEqual(d["duration_seconds"], 2.0, places=1)
        self.assertEqual(d["light_source"], "video")
        with self.app.app_context():
            s = db.session.get(DatasetSample, d["sample_id"])
            stem_v = os.path.splitext(s.file_path)[0]
            stem_j = os.path.splitext(s.landmarks_path)[0]
            self.assertEqual(stem_v, stem_j)                   # same name for both files
            self.assertTrue(os.path.isfile(self.abs_path(s.file_path)))

    def test_video_only_still_works(self):
        r = self.post(video=(io.BytesIO(b"\0\0\0\x18ftypmp42" + b"\0" * 64), "take.mp4"),
                      duration_seconds="3.2", lighting_level="99")
        self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
        d = r.get_json()
        self.assertFalse(d["has_landmarks"])
        self.assertEqual(d["duration_seconds"], 3.2)          # not measurable -> app value
        self.assertEqual(d["flags"], [])

    def test_nothing_sent(self):
        self.assertEqual(self.post().status_code, 400)

    def test_not_admin(self):
        self.assertEqual(self.post(payload=make_payload(), headers=self.HU).status_code, 403)

    def test_bad_files_save_nothing(self):
        before_files, before_rows = self.files(), self.rows()
        good = make_payload()
        bad = {
            "not json": b"{oops",
            "not utf-8": b"\xff\xfe\x00",
            "list": b"[1,2]",
        }
        for name, raw in bad.items():
            with self.subTest(name):
                self.assertEqual(self.post(raw=raw).status_code, 400)

        def variant(fn):
            p = json.loads(json.dumps(good))
            fn(p)
            return p
        cases = {
            "wrong schema": lambda p: p.update(schema=2),
            "no analysis": lambda p: p.pop("analysis"),
            "no frames": lambda p: p["analysis"].update(frames=[]),
            "125 numbers": lambda p: p["analysis"]["frames"][5]["f"].pop(),
            "text number": lambda p: p["analysis"]["frames"][5]["f"].__setitem__(0, "1"),
            "time not increasing": lambda p: p["analysis"]["frames"][5].update(t=0),
            "hand count 3": lambda p: p["analysis"]["frames"][5].update(h=3),
            "hand count true": lambda p: p["analysis"]["frames"][5].update(h=True),
            "sign 59 frames": lambda p: p["analysis"]["best"]["frames"].pop(),
            "sign row 127": lambda p: p["analysis"]["best"].update(frames=[[0.0] * 127] * 60),
            "light 300": lambda p: p["analysis"]["light"].update(avg=300),
            "negative dropped": lambda p: p["analysis"].update(dropped=-1),
            "long detector": lambda p: p["app"].update(detector="x" * 101),
            "too many frames": lambda p: p["analysis"].update(
                frames=[{"t": i, "h": 0, "f": [0] * 126} for i in range(2001)]),
        }
        for name, fn in cases.items():
            with self.subTest(name):
                r = self.post(payload=variant(fn))
                self.assertEqual(r.status_code, 400, name)
                self.assertIn("Landmark file is not valid", r.get_json()["error"])
        # NaN / Infinity are not valid JSON numbers for the server either
        raw = json.dumps(good).replace('"f": [0.5', '"f": [NaN', 1).encode()
        self.assertEqual(self.post(raw=raw).status_code, 400)
        big = b'{"schema": 1, "pad": "' + b"x" * (5 * 1024 * 1024) + b'"}'
        self.assertEqual(self.post(raw=big).status_code, 400)
        # a good JSON with a fake video: nothing saved either
        r = self.post(payload=good, video=(io.BytesIO(b"not a video"), "take.mp4"))
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.files(), before_files)
        self.assertEqual(self.rows(), before_rows)

    # ---- flags -----------------------------------------------------------------
    def flags_of(self, **kw):
        r = self.post(payload=make_payload(**kw))
        self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
        return set(r.get_json()["flags"])

    def test_flags(self):
        self.assertEqual(self.flags_of(), set())
        self.assertEqual(self.flags_of(light=60), {"dark"})
        self.assertEqual(self.flags_of(light=220), {"bright"})
        self.assertEqual(self.flags_of(best=False), {"no_sign"})
        self.assertEqual(self.flags_of(hand=(10, 25)), {"few_hand_frames"})
        self.assertEqual(self.flags_of(edge=True), {"hand_at_edge"})
        self.assertEqual(self.flags_of(cut=True), {"cut_at_limit"})
        self.assertEqual(self.flags_of(segments=2), {"multiple_signs"})
        self.assertEqual(self.flags_of(fps=20.0, n=70, hand=(5, 60)), {"low_fps"})
        self.assertEqual(self.flags_of(dropped=18), {"dropped_frames"})   # 18 / 117 = 15.4 %
        self.assertEqual(self.flags_of(dropped=17), set())                # 17 / 116 = 14.7 %
        self.assertEqual(self.flags_of(two_hands=True), set())

    def test_many_no_hand_flag(self):
        p = make_payload()
        p["analysis"]["best"]["rawHandFrames"] = 30          # 30 of 70 sign frames with a hand
        r = self.post(payload=p)
        self.assertEqual(set(r.get_json()["flags"]), {"many_no_hand"})

    def test_edge_uses_picture_coordinates(self):
        # x = 0.72 after the aspect fix is x = 0.995 in the picture (kx 0.444): at the edge
        p = make_payload()
        for fr in p["analysis"]["frames"]:
            if fr["h"]:
                for k in range(0, 63, 3):
                    fr["f"][k] = 0.72
        self.assertIn("hand_at_edge", self.post(payload=p).get_json()["flags"])
        # without the aspect fix (kx 1) the same x is not at the edge
        p["analysis"]["kx"] = 1.0
        self.assertNotIn("hand_at_edge", self.post(payload=p).get_json()["flags"])

    # ---- list and delete -------------------------------------------------------
    def test_list_and_delete(self):
        r = self.post(payload=make_payload(light=60))
        sid = r.get_json()["sample_id"]
        lst = self.client.get(f"/api/dataset/word/{self.you}/samples", headers=self.H).get_json()["samples"]
        item = next(s for s in lst if s["id"] == sid)
        self.assertEqual(item["flags"], ["dark"])
        self.assertTrue(item["has_landmarks"])
        self.assertFalse(item["has_video"])
        self.assertEqual(item["frame_count"], 99)
        with self.app.app_context():
            path = self.abs_path(db.session.get(DatasetSample, sid).landmarks_path)
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(self.client.delete(f"/api/dataset/sample/{sid}", headers=self.H).status_code, 200)
        self.assertFalse(os.path.exists(path))

    @unittest.skipUnless(FFMPEG, "ffmpeg not installed")
    def test_delete_removes_video_and_json(self):
        vid = os.path.join(self.tmp, "grey2.mp4")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x808080:s=720x480:r=30:d=1",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", vid], check=True)
        with open(vid, "rb") as f:
            sid = self.post(payload=make_payload(), video=(io.BytesIO(f.read()), "t.mp4")).get_json()["sample_id"]
        with self.app.app_context():
            s = db.session.get(DatasetSample, sid)
            paths = [self.abs_path(s.file_path), self.abs_path(s.landmarks_path)]
        self.assertTrue(all(os.path.isfile(p) for p in paths))
        self.client.delete(f"/api/dataset/sample/{sid}", headers=self.H)
        self.assertFalse(any(os.path.exists(p) for p in paths))

    # ---- export ----------------------------------------------------------------
    def test_export(self):
        self.post(payload=make_payload())                                  # you, ok
        self.post(payload=make_payload(light=60))                          # you, dark
        self.post(payload=make_payload(hand=(10, 25)))                     # you, few hands
        self.post(payload=make_payload(best=False))                        # no sign
        self.post(word_id=self.other, payload=make_payload())              # not a model word
        out = os.path.join(self.tmp, "export", "app_samples.npz")
        os.makedirs(os.path.dirname(out), exist_ok=True)

        def run(*extra):
            return export_dataset_samples.main(["--root", ds.UPLOAD_ROOT, "--out", out, "--overwrite", *extra])

        n_all = run()
        z = np.load(out)
        for key, dtype in (("X", np.float32), ("y", np.int16), ("device", np.int8)):
            self.assertEqual(z[key].dtype, dtype, key)
        self.assertEqual(z["X"].shape[1:], (60, 126))
        self.assertEqual(len(z["words"]), 71)
        words = list(z["words"])
        self.assertTrue(all(words[i] == "you" for i in z["y"]))
        self.assertTrue(os.path.isfile(out.replace(".npz", "_report.txt")))
        n_dark_out = run("--exclude-flag", "dark")
        n_min = run("--min-hand-frames", "20")
        n_words = run("--words", "thankyou")
        self.assertGreater(n_all, n_dark_out)
        self.assertGreater(n_all, n_min)
        self.assertEqual(n_words, 0)
        # refuses the real training file and the model folders
        for bad in (r"E:\Projects\psl_sequences.npz", os.path.join(self.tmp, "psl_sequences.npz"),
                    os.path.join(os.path.dirname(export_dataset_samples.__file__), "app", "ai", "x.npz")):
            with self.assertRaises(SystemExit):
                export_dataset_samples.main(["--root", ds.UPLOAD_ROOT, "--out", bad])


class MigrationTests(unittest.TestCase):
    """add_sample_columns.py on a temporary SQLite file with the OLD table."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="hk_test_migration_")
        self.db = os.path.join(self.tmp, "old.db")
        con = sqlite3.connect(self.db)
        con.executescript("""
            CREATE TABLE dataset_samples (id INTEGER PRIMARY KEY, word_id INTEGER NOT NULL,
              file_path VARCHAR(255), duration_seconds FLOAT, signer_id INTEGER,
              lighting_level FLOAT, captured_at DATETIME);
            INSERT INTO dataset_samples VALUES (1, 75, 'uploads/x.mp4', 3.5, 12, 130.0, '2026-11-28');
            INSERT INTO dataset_samples VALUES (2, 75, 'uploads/y.mp4', 7.2, 12, 128.0, '2026-11-28');
        """)
        con.commit()
        con.close()
        self.old_url = os.environ["DATABASE_URL"]
        os.environ["DATABASE_URL"] = "sqlite:///" + self.db.replace("\\", "/")

    def tearDown(self):
        os.environ["DATABASE_URL"] = self.old_url
        shutil.rmtree(self.tmp, ignore_errors=True)

    def cols_rows(self):
        con = sqlite3.connect(self.db)
        cols = [r[1] for r in con.execute("PRAGMA table_info(dataset_samples)")]
        rows = con.execute("SELECT id, word_id, file_path, duration_seconds, lighting_level FROM dataset_samples").fetchall()
        con.close()
        return cols, rows

    def test_add_twice_dry_run_and_rollback(self):
        cols0, rows0 = self.cols_rows()
        add_sample_columns.main(["--dry-run"])
        self.assertEqual(self.cols_rows(), (cols0, rows0))                 # dry run: no change
        add_sample_columns.main([])
        cols1, rows1 = self.cols_rows()
        self.assertEqual(cols1, cols0 + [n for n, _ in add_sample_columns.COLUMNS])
        self.assertEqual(rows1, rows0)                                     # data unchanged
        add_sample_columns.main([])                                        # second run: nothing to do
        self.assertEqual(self.cols_rows(), (cols1, rows1))
        add_sample_columns.main(["--rollback"])
        self.assertEqual(self.cols_rows(), (cols0, rows0))
        # the model's columns are exactly the script's columns
        model_cols = [c.name for c in DatasetSample.__table__.columns]
        self.assertEqual(model_cols, cols0 + [n for n, _ in add_sample_columns.COLUMNS])


if __name__ == "__main__":
    unittest.main(verbosity=2)
