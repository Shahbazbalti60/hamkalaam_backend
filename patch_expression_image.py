r"""Adds the picture-based face expression endpoint to app/routes/recognition.py:
    POST /api/recognition/expression-image     {faces: ["base64 of 64x64 grey bytes", ...]}

Run ONCE from E:\Projects\hamkalaam_backend:   python patch_expression_image.py
It only APPENDS to the end of the file (backup: recognition.py.bak2). The old landmark
endpoint stays as a fallback."""
import shutil
import sys

P = "app/routes/recognition.py"
MARK = "# ---- face expression from pictures (FER+ CNN) ----"

ADD = '''

''' + MARK + '''
from app.ai.face_ferplus import FerPlusClassifier, FerPlusUnavailable

_ferplus = FerPlusClassifier()


@recognition_bp.route("/expression-image", methods=["POST"])
@jwt_required()
def classify_expression_image():
    json_data = request.get_json(silent=True) or {}
    try:
        results = _ferplus.predict(json_data.get("faces"))
    except FerPlusUnavailable as exc:
        return jsonify({"error": str(exc), "model_ready": False}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"results": results, "model_ready": True, "model": "ferplus"}), 200
'''

with open(P, "r", encoding="utf-8", newline="") as f:
    raw = f.read()
if MARK in raw:
    sys.exit("Already patched.")
if "recognition_bp" not in raw or "jwt_required" not in raw:
    sys.exit("This does not look like recognition.py - nothing changed.")
crlf = "\r\n" in raw
add = ADD.replace("\n", "\r\n") if crlf else ADD
shutil.copy(P, P + ".bak2")
with open(P, "w", encoding="utf-8", newline="") as f:
    f.write(raw.rstrip("\r\n") + "\r\n" + add if crlf else raw.rstrip("\n") + "\n" + add)
print("OK: picture-based expression endpoint added. Backup:", P + ".bak2")
