"""
app/routes/audio.py

Text-to-speech endpoint for HamKalaam. Proxies requests to ElevenLabs
so the API key stays server-side (in .env) and is never exposed to
the Flutter web client.

Endpoint:
    POST /api/audio/speak
        Input:  {text: str, expression?: str}
        Output: raw audio/mpeg bytes (the generated MP3)

Tone test:
    The model comes from ELEVENLABS_MODEL_ID in .env (default
    eleven_multilingual_v2). Only when it is in TAG_MODELS (eleven_v3,
    eleven_v4, eleven_v4_turbo) is a tone tag (for example [happily])
    added to the sentence, based on the face expression. If that call fails, the old plain call
    (plain text, eleven_multilingual_v2) is tried once as a fallback.
"""

import logging
import os

import requests
from flask import Blueprint, request, jsonify, Response
from flask_jwt_extended import jwt_required
from marshmallow import Schema, fields, ValidationError, validate

audio_bp = Blueprint("audio", __name__, url_prefix="/api/audio")
log = logging.getLogger("hamkalaam.audio")

ELEVENLABS_API_URL = "https://api.elevenlabs.io/v1/text-to-speech"
# Default model chosen for broad multilingual support. Urdu is not
# officially listed as a supported language for eleven_multilingual_v2,
# but the model still produces intelligible speech for Urdu script in
# practice — verified by ear during development, not by an official
# ElevenLabs language guarantee. If quality is ever an issue, consider
# testing eleven_v3 as an alternative.
DEFAULT_MODEL_ID = "eleven_multilingual_v2"
# Models that understand tone tags (ElevenLabs lists the same tags for all).
TAG_MODELS = {"eleven_v3", "eleven_v4", "eleven_v4_turbo"}

FIRST_TIMEOUT_S = 5      # first call (the app waits 8 s in total)
FALLBACK_TIMEOUT_S = 3   # fallback call

# Face expression -> tone tag. Other expressions get no tag.
EXPRESSION_TAGS = {
    "Happy": "[happily]",
    "Sad": "[sad]",
    "Negation": "[angry]",
}


class SpeakSchema(Schema):
    text = fields.Str(required=True, validate=validate.Length(min=1, max=2000))
    # Optional; unknown values are ignored, never rejected.
    expression = fields.Str(required=False, allow_none=True,
                            validate=validate.Length(max=50))


speak_schema = SpeakSchema()

# Where the tone tag goes (experiment). Unknown values behave as "start".
TAG_POSITIONS = ("start", "middle", "end", "both", "all")


def _place_tag(sentence, tag, position):
    """Put the tag at the start, middle and/or end of the sentence."""
    if position not in TAG_POSITIONS:
        position = "start"
    words = sentence.split()
    middle = None
    if position in ("middle", "all") and len(words) >= 2:
        half = len(words) // 2
        middle = " ".join(words[:half] + [tag] + words[half:])
    if position == "middle":
        return middle if middle else f"{tag} {sentence}"
    if position == "end":
        return f"{sentence} {tag}"
    if position == "both":
        return f"{tag} {sentence} {tag}"
    if position == "all":
        return f"{tag} {middle or sentence} {tag}"
    return f"{tag} {sentence}"


def _tts(api_key, voice_id, text, model_id, timeout):
    """One ElevenLabs call. Returns the MP3 bytes, or None on any failure."""
    try:
        response = requests.post(
            f"{ELEVENLABS_API_URL}/{voice_id}",
            params={"output_format": "mp3_44100_128"},
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
            },
            json={
                "text": text,
                "model_id": model_id,
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        log.warning("TTS call failed: model=%s error=%s", model_id, type(exc).__name__)
        return None
    if response.status_code != 200:
        log.warning("TTS call failed: model=%s status=%s", model_id, response.status_code)
        return None
    return response.content


@audio_bp.route("/speak", methods=["POST"])
@jwt_required()
def speak():
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    voice_id = os.environ.get("ELEVENLABS_VOICE_ID")

    if not api_key or not voice_id:
        return jsonify({
            "error": "TTS is not configured on the server "
                     "(missing ELEVENLABS_API_KEY or ELEVENLABS_VOICE_ID in .env)"
        }), 500

    json_data = request.get_json(silent=True) or {}
    try:
        data = speak_schema.load(json_data)
    except ValidationError as e:
        return jsonify({"error": "Validation failed", "details": e.messages}), 400

    model_id = (os.environ.get("ELEVENLABS_MODEL_ID") or "").strip() or DEFAULT_MODEL_ID
    expression = data.get("expression")
    tag = EXPRESSION_TAGS.get(expression) if model_id.lower() in TAG_MODELS else None
    position = (os.environ.get("ELEVENLABS_TAG_POSITION") or "").strip().lower() or "start"
    if position not in TAG_POSITIONS:
        position = "start"
    text = _place_tag(data["text"], tag, position) if tag else data["text"]

    audio = _tts(api_key, voice_id, text, model_id, FIRST_TIMEOUT_S)
    fallback = False
    # Fallback: the old plain call, only if the first call was different.
    if audio is None and (tag or model_id != DEFAULT_MODEL_ID):
        fallback = True
        audio = _tts(api_key, voice_id, data["text"], DEFAULT_MODEL_ID, FALLBACK_TIMEOUT_S)

    log.info("TTS model_tried=%s model_used=%s expression=%s tag=%s position=%s fallback=%s ok=%s",
             model_id, DEFAULT_MODEL_ID if fallback else model_id,
             expression or "-", tag or "none", position if tag else "-",
             fallback, audio is not None)

    if audio is None:
        return jsonify({"error": "Text-to-speech generation failed"}), 502

    return Response(audio, mimetype="audio/mpeg")
