"""
app/sample_landmarks.py  -  checks the landmark JSON of a dataset sample and
computes its quality flags (Stage 2 of the dataset recording screen).

The app sends one JSON per take (schema 1):
    {
      "schema": 1,
      "app": {"device", "camera", "detector", "limits": {"min", "max"},
              "keep_video", "recorded_at", ...},          # free-form, small
      "analysis": {                                          # mp.analyseVideo() result
        "rate", "videoWidth", "videoHeight", "aspectRef", "kx", "durationMs",
        "frameCount", "dropped", "errors", "fps", "light": {"avg","min","max"},
        "segments": [...], "best": {"frames": 60 x 126, "rawCount", "rawHandFrames",
        "durationMs", "startT", "endT", "cutAtLimit", ...} or null,
        "frames": [{"t": ms, "h": hands 0-2, "f": [126 numbers]}, ...]   # EVERY frame
      }
    }
The server never trusts the app's own counts: frame count, hand frames, fps and
all flags are computed here from the frames.
"""
import math

SCHEMA = 1
MAX_JSON_BYTES = 5 * 1024 * 1024
MAX_FRAMES = 2000          # 10 s at 120 fps would still fit
N_NUMBERS = 126
SIGN_FRAMES = 60

# quality flags (warnings only; a take is never refused because of them)
FEW_HAND_FRAMES = 20       # sign has fewer real frames with a hand
MANY_NO_HAND = 0.5         # more than half of the sign's frames without a hand
EDGE_MARGIN = 0.02         # a hand point this close to the picture edge
EDGE_SHARE = 0.2           # ... in more than 20 % of the sign's hand frames
LOW_FPS = 24.0
DROPPED_SHARE = 0.15       # more than 15 % of the frames lost in the analysis

ALL_FLAGS = ("dark", "bright", "no_sign", "few_hand_frames", "many_no_hand",
             "hand_at_edge", "cut_at_limit", "multiple_signs", "low_fps", "dropped_frames")


class LandmarkError(ValueError):
    """The JSON is not a valid landmark file (the message is safe to show)."""


def _num(v, name, lo=None, hi=None, allow_none=False):
    if v is None and allow_none:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise LandmarkError(f"{name} must be a number")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise LandmarkError(f"{name} is out of range")
    return float(v)


def _numbers(row, n, name):
    if not isinstance(row, list) or len(row) != n:
        raise LandmarkError(f"{name} must have {n} numbers")
    for x in row:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise LandmarkError(f"{name} contains an invalid number")
    return row


def validate(data):
    """Checks the JSON (already parsed). Returns the cleaned facts used by the
    database and the flags:
        {frame_count, hand_frames, fps, dropped, rate, sign_ms, sign_frames,
         light_avg, duration_ms, detector}
    Raises LandmarkError with a short message."""
    if not isinstance(data, dict):
        raise LandmarkError("landmarks must be a JSON object")
    if data.get("schema") != SCHEMA:
        raise LandmarkError(f"unknown landmark schema (expected {SCHEMA})")
    app_part = data.get("app") or {}
    if not isinstance(app_part, dict):
        raise LandmarkError("app must be an object")
    an = data.get("analysis")
    if not isinstance(an, dict):
        raise LandmarkError("analysis is missing")

    frames = an.get("frames")
    if not isinstance(frames, list) or not frames:
        raise LandmarkError("frames are missing")
    if len(frames) > MAX_FRAMES:
        raise LandmarkError("too many frames")
    last_t = None
    hand = 0
    for i, fr in enumerate(frames):
        if not isinstance(fr, dict):
            raise LandmarkError(f"frame {i} is not an object")
        t = _num(fr.get("t"), f"frame {i} time", lo=0, hi=600000)
        if last_t is not None and t <= last_t:
            raise LandmarkError("frame times must increase")
        last_t = t
        h = fr.get("h")
        if isinstance(h, bool) or not isinstance(h, int) or not 0 <= h <= 2:
            raise LandmarkError(f"frame {i} hand count must be 0, 1 or 2")
        _numbers(fr.get("f"), N_NUMBERS, f"frame {i}")
        if h > 0:
            hand += 1

    best = an.get("best")
    sign_ms = sign_frames = None
    if best is not None:
        if not isinstance(best, dict):
            raise LandmarkError("best must be an object or null")
        bf = best.get("frames")
        if not isinstance(bf, list) or len(bf) != SIGN_FRAMES:
            raise LandmarkError(f"the sign must have {SIGN_FRAMES} frames")
        for i, row in enumerate(bf):
            _numbers(row, N_NUMBERS, f"sign frame {i}")
        sign_ms = int(round(_num(best.get("durationMs"), "sign length", lo=0, hi=600000)))
        sign_frames = int(_num(best.get("rawCount"), "sign frames", lo=1, hi=MAX_FRAMES))
        _num(best.get("rawHandFrames"), "sign hand frames", lo=0, hi=MAX_FRAMES)
        _num(best.get("startT"), "sign start", lo=0, hi=600000)
        _num(best.get("endT"), "sign end", lo=0, hi=600000)

    segs = an.get("segments", [])
    if not isinstance(segs, list) or len(segs) > 200:
        raise LandmarkError("segments must be a list")

    light = an.get("light")
    light_avg = None
    if light is not None:
        if not isinstance(light, dict):
            raise LandmarkError("light must be an object")
        light_avg = _num(light.get("avg"), "light", lo=0, hi=255, allow_none=True)

    span = frames[-1]["t"] - frames[0]["t"]
    fps = (len(frames) - 1) * 1000.0 / span if span > 0 and len(frames) > 1 else None
    dropped = int(_num(an.get("dropped", 0) or 0, "dropped frames", lo=0, hi=100000))
    rate = _num(an.get("rate"), "analysis speed", lo=0.01, hi=16, allow_none=True)
    _num(an.get("kx", 1), "aspect factor", lo=0.01, hi=100)
    duration_ms = _num(an.get("durationMs"), "duration", lo=0, hi=600000, allow_none=True)
    detector = app_part.get("detector")
    if detector is not None and (not isinstance(detector, str) or len(detector) > 100):
        raise LandmarkError("detector must be a short text")
    return {
        "frame_count": len(frames), "hand_frames": hand, "fps": fps, "dropped": dropped,
        "rate": rate, "sign_ms": sign_ms, "sign_frames": sign_frames,
        "light_avg": light_avg, "duration_ms": duration_ms, "detector": detector,
    }


def _hand_at_edge(frame_numbers, kx):
    """True if any present hand point is within EDGE_MARGIN of the picture edge.
    x is first turned back to picture coordinates (undo the aspect fix)."""
    kx = kx if kx and kx > 0 else 1.0
    for h in range(2):
        block = frame_numbers[h * 63:(h + 1) * 63]
        if not any(block):
            continue
        for p in range(21):
            x, y = block[p * 3], block[p * 3 + 1]
            raw_x = 0.5 + (x - 0.5) / kx
            if (raw_x < EDGE_MARGIN or raw_x > 1 - EDGE_MARGIN
                    or y < EDGE_MARGIN or y > 1 - EDGE_MARGIN):
                return True
    return False


def compute_flags(data, facts):
    """Quality flags of a valid landmark JSON (see ALL_FLAGS). Warnings only."""
    an = data["analysis"]
    app_part = data.get("app") or {}
    flags = []
    limits = app_part.get("limits") if isinstance(app_part.get("limits"), dict) else {}
    avg = facts["light_avg"]
    lo, hi = limits.get("min"), limits.get("max")
    if avg is not None and isinstance(lo, (int, float)) and avg < lo:
        flags.append("dark")
    if avg is not None and isinstance(hi, (int, float)) and avg > hi:
        flags.append("bright")

    best = an.get("best")
    if best is None:
        flags.append("no_sign")
    else:
        raw = best.get("rawCount") or 0
        raw_hand = best.get("rawHandFrames") or 0
        if raw_hand < FEW_HAND_FRAMES:
            flags.append("few_hand_frames")
        if raw and (raw - raw_hand) / raw > MANY_NO_HAND:
            flags.append("many_no_hand")
        start, end = best.get("startT"), best.get("endT")
        kx = an.get("kx") or 1.0
        # frame times are rounded to 0.1 ms in the JSON: 1 ms tolerance
        in_sign = [f for f in an["frames"] if f["h"] > 0 and start - 1 <= f["t"] <= end + 1]
        if in_sign:
            edge = sum(1 for f in in_sign if _hand_at_edge(f["f"], kx))
            if edge / len(in_sign) > EDGE_SHARE:
                flags.append("hand_at_edge")
        if best.get("cutAtLimit"):
            flags.append("cut_at_limit")
    if len(an.get("segments") or []) > 1:
        flags.append("multiple_signs")
    if facts["fps"] is not None and facts["fps"] < LOW_FPS:
        flags.append("low_fps")
    total = facts["frame_count"] + facts["dropped"]
    if total and facts["dropped"] / total > DROPPED_SHARE:
        flags.append("dropped_frames")
    return flags
