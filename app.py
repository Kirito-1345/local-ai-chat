import base64
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import gradio as gr
from openai import OpenAI

DEFAULT_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
DEFAULT_MODEL = os.getenv("LMSTUDIO_MODEL", "gemma-4-e4b")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

# Only reachable from this computer unless explicitly opened up. Anyone who can
# reach the port can use the model and upload files, so other hosts need a login.
SERVER_NAME = os.getenv("CHAT_HOST", "127.0.0.1")
SERVER_PORT = int(os.getenv("CHAT_PORT", "7860"))
AUTH_USER = os.getenv("CHAT_USER", "")
AUTH_PASSWORD = os.getenv("CHAT_PASSWORD", "")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

client = OpenAI(
    base_url=DEFAULT_BASE_URL,
    api_key="not-needed"
)

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".gif", ".bmp"}
MIME_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024

# Gradio stores uploads here. Files are only read from this folder, so a client
# cannot make the server send arbitrary files (e.g. ~/.ssh/id_rsa) to the model
# by putting their path into the chat history.
try:
    UPLOAD_DIR = Path(gr.utils.get_upload_folder()).resolve()
except AttributeError:  # older Gradio
    UPLOAD_DIR = Path(os.getenv("GRADIO_TEMP_DIR") or Path(tempfile.gettempdir()) / "gradio").resolve()


@lru_cache(maxsize=1)
def whisper_model():
    """Loads Whisper on first use, so the app starts fast and runs without ffmpeg
    as long as nobody sends audio."""
    import whisper

    return whisper.load_model(WHISPER_MODEL)


def uploaded_file(file_path):
    """The resolved path if it is a file Gradio received as an upload, else None."""
    try:
        path = Path(file_path).resolve()
    except (OSError, RuntimeError, TypeError):
        return None
    if not path.is_file() or not path.is_relative_to(UPLOAD_DIR):
        return None
    return path


def file_to_data_url(file_path):
    path = uploaded_file(file_path)
    if path is None:
        raise ValueError("Datei nicht gefunden oder nicht hochgeladen.")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(f"Das Format '{ext}' wird nicht unterstützt.")
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ValueError("Das Bild ist größer als 20 MB.")
    image_data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{MIME_MAP[ext]};base64,{image_data}"


def build_content(text, files):
    if not files:
        return text or ""

    content = []
    for file_path in files:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".webp":
            raise ValueError("WebP-Bilder werden von LM Studio nicht unterstützt. Bitte konvertiere das Bild zu JPG oder PNG.")
        if ext not in SUPPORTED_FORMATS:
            raise ValueError(f"Das Format '{ext}' wird nicht unterstützt. Bitte verwende JPG, PNG, GIF oder BMP.")
        content.append({
            "type": "image_url",
            "image_url": {"url": file_to_data_url(file_path)}
        })

    if text:
        content.append({"type": "text", "text": text})

    return content


def prepare_message(text, files):
    """Verarbeitet Text, Bilder und Audio — gibt (text, image_files, error) zurück."""
    image_files = []
    error = None

    for file_path in files:
        if isinstance(file_path, dict):
            file_path = file_path.get("path", "")
        ext = os.path.splitext(file_path)[1].lower()
        if ext in AUDIO_EXTENSIONS:
            if uploaded_file(file_path) is None:
                error = "⚠️ Audiodatei nicht gefunden."
                continue
            try:
                result = whisper_model().transcribe(file_path)
                transcribed = result["text"].strip()
                if transcribed:
                    text = f"{text} {transcribed}".strip() if text else transcribed
                else:
                    error = "⚠️ Keine Sprache erkannt. Bitte erneut versuchen."
            except Exception as e:
                print(f"Transkription fehlgeschlagen: {e!r}")
                error = "⚠️ Fehler beim Transkribieren. Ist ffmpeg installiert?"
        else:
            image_files.append(file_path)

    return text, image_files, error


def _file_path(item):
    """Path of a file part in any of the shapes Gradio uses in the history."""
    if isinstance(item, dict):
        if isinstance(item.get("file"), dict):
            return item["file"].get("path", "")
        return item.get("path", "")
    if isinstance(item, (tuple, list)) and item and isinstance(item[0], str):
        return item[0]
    return ""


def history_content(raw):
    """Converts one history message into OpenAI message content.

    Images are sent again so the model keeps seeing them. Audio was already
    transcribed into the text of its turn, so it is skipped here.
    """
    if isinstance(raw, str):
        return raw
    parts = raw if isinstance(raw, list) else [raw]
    content = []
    for item in parts:
        if isinstance(item, str):
            content.append({"type": "text", "text": item})
        elif isinstance(item, dict) and item.get("type") == "text":
            content.append({"type": "text", "text": item.get("text", "")})
        else:
            path = _file_path(item)
            if os.path.splitext(path)[1].lower() not in SUPPORTED_FORMATS:
                continue
            try:
                url = file_to_data_url(path)
            except (ValueError, OSError):
                continue  # deleted from the temp folder in the meantime, or not an upload
            content.append({"type": "image_url", "image_url": {"url": url}})
    return content


def chat(message, history):
    messages = []

    for msg in history:
        if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant"):
            continue
        content = history_content(msg.get("content", ""))
        if content:
            messages.append({"role": msg["role"], "content": content})

    text = message.get("text", "") or ""
    files = message.get("files", []) or []

    text, image_files, error = prepare_message(text, files)

    if error:
        yield error
        return

    if not text and not image_files:
        yield "⚠️ Bitte gib eine Nachricht ein oder lade eine Datei hoch."
        return

    try:
        user_content = build_content(text, image_files)
    except ValueError as e:
        yield f"⚠️ {str(e)}"
        return

    messages.append({"role": "user", "content": user_content})

    try:
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages,
            stream=True
        )

        partial_message = ""
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content is not None:
                partial_message += delta.content
                yield partial_message

    except Exception as e:
        print(f"Anfrage an LM Studio fehlgeschlagen: {e!r}")
        yield "Fehler bei der Verbindung zu LM Studio. Läuft der lokale Server?"


demo = gr.ChatInterface(
    chat,
    title="Lokaler AI Chat",
    description="Verbunden mit LM Studio via OpenAI-kompatibler API",
    multimodal=True,
    textbox=gr.MultimodalTextbox(
        file_count="multiple",
        file_types=["image", "audio"],
        sources=["upload", "microphone"],
        placeholder="Nachricht eingeben, Bild hochladen (kein WebP) oder Mikrofon nutzen...",
        show_label=False,
    ),
    examples=[
        {"text": "Hallo, wer bist du?", "files": []},
        {"text": "Erkläre mir Quantenphysik einfach.", "files": []},
        {"text": "Schreibe ein Python-Skript, das eine Liste sortiert.", "files": []},
    ],
)


def launch_options():
    options = {"server_name": SERVER_NAME, "server_port": SERVER_PORT}
    if SERVER_NAME not in LOCAL_HOSTS:
        if not (AUTH_USER and AUTH_PASSWORD):
            raise SystemExit(
                f"CHAT_HOST={SERVER_NAME} macht den Chat im Netzwerk erreichbar. "
                "Setze dafür CHAT_USER und CHAT_PASSWORD."
            )
        options["auth"] = (AUTH_USER, AUTH_PASSWORD)
    return options


if __name__ == "__main__":
    demo.launch(**launch_options())
