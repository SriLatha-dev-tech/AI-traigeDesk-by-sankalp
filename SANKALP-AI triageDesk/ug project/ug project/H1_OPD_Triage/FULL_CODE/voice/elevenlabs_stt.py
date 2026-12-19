
import os
import json
import uuid
import urllib.request
import urllib.error


def transcribe_audio(audio_data, content_type="audio/webm"):
    """
    Send demo audio to ElevenLabs and return the transcript.
    """

    api_key = os.getenv("ELEVENLABS_API_KEY")

    if not api_key:
        raise RuntimeError("ElevenLabs API key is not configured.")

    boundary = "----ElevenLabs" + uuid.uuid4().hex

    filename = "recording.webm"

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="model_id"\r\n\r\n'
        f"scribe_v3\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8")

    body += audio_data
    body += f"\r\n--{boundary}--\r\n".encode("utf-8")

    request = urllib.request.Request(
        "https://api.elevenlabs.io/v1/speech-to-text",
        data=body,
        headers={
            "xi-api-key": api_key,
            "Content-Type": f"multipart/form-data; boundary={boundary}"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))

        return result.get("text", "")

    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ElevenLabs error: {details}") from error

    except urllib.error.URLError as error:
        raise RuntimeError(f"Connection failed: {error}") from error
