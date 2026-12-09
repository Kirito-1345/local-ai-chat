# Local AI Chat – LM Studio + Gradio

Gradio-based chat frontend with multimodal support, communicating via LM Studio's OpenAI-compatible REST API. Supports streaming, full conversation history, Base64-encoded image uploads, and local speech-to-text via Whisper.

---

## Stack

- **Frontend/Backend:** [Gradio](https://gradio.app/) `ChatInterface` with `MultimodalTextbox`
- **API Client:** `openai` Python SDK against LM Studio's local OpenAI-compatible endpoint
- **Image handling:** Base64 encoding in-process, no external service
- **Audio handling:** [OpenAI Whisper](https://github.com/openai/whisper) for local speech-to-text transcription

---

## Requirements

- Python 3.10+
- [LM Studio](https://lmstudio.ai/) with Local Server running on `localhost:1234`
- For image analysis: a model with vision support (e.g. LLaVA, Gemma Multimodal)
- For audio/microphone input: `openai-whisper` + `ffmpeg` installed on your system

---

## Setup

```bash
pip install -r requirements.txt
python app.py
```

Gradio listens on `127.0.0.1:7860` (this computer only), LM Studio is expected at `http://localhost:1234/v1`.

Whisper is loaded on the first audio message and then downloads the `base` model (~140MB).

---

## Configuration

Overridable via environment variables at runtime:

| Variable | Default | Description |
|---|---|---|
| `LMSTUDIO_BASE_URL` | `http://localhost:1234/v1` | OpenAI-compatible endpoint |
| `LMSTUDIO_MODEL` | `gemma-4-e4b` | Model ID as shown in LM Studio |
| `WHISPER_MODEL` | `base` | Whisper model for speech-to-text |
| `CHAT_HOST` | `127.0.0.1` | Address Gradio listens on |
| `CHAT_PORT` | `7860` | Port Gradio listens on |
| `CHAT_USER` / `CHAT_PASSWORD` | – | Login, required when `CHAT_HOST` is not local |

```bash
LMSTUDIO_BASE_URL=http://192.168.1.10:1234/v1 LMSTUDIO_MODEL=llava-1.6 python app.py
```

`api_key` is set to `"not-needed"` – LM Studio requires no authentication.

To use the chat from other devices in your network, set a login. Without one the app refuses to start on a non-local address, because anyone who can reach the port could use your model and upload files:

```bash
CHAT_HOST=0.0.0.0 CHAT_USER=ich CHAT_PASSWORD='ein-langes-passwort' python app.py
```

Uploaded files are only read from Gradio's upload folder, so paths sent by a client cannot make the app read other files on your computer.

---

## Image Formats

Uploads are Base64-encoded and passed to the API as `image_url` content blocks.

Supported: `jpg`, `jpeg`, `png`, `gif`, `bmp`

WebP is explicitly rejected – LM Studio's vision backend has known issues with the format.

---

## Audio / Microphone

Audio input is transcribed locally via Whisper (`base` model by default) and sent as text to LM Studio. No audio data leaves your machine.

Supported formats: `mp3`, `wav`, `m4a`, `ogg`, `flac`, `webm`

> **Note:** ffmpeg must be installed and available in your PATH for Whisper to work.
> - Windows: `winget install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org/)
> - Linux: `sudo apt install ffmpeg`
> - macOS: `brew install ffmpeg`

---

# made during my intern at:

![ScaDS.AI Logo](https://scads.ai/wp-content/themes/scads2023/assets/images/logo.png)

[Center For Scalable Data Analytics And AI](https://scads.ai)
