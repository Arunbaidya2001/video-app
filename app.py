import base64
import concurrent.futures
import io
import json
import os
import re
import subprocess
import tempfile
import time
import wave
from urllib.parse import parse_qs, quote, urlparse

import requests
import streamlit as st
import yt_dlp
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
from youtube_transcript_api import YouTubeTranscriptApi

# --- Page Config ---
st.set_page_config(
    page_title="Video Structure Analyzer & Script Studio",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Video Structure Analyzer & Script Studio")
st.caption(
    "Analyze any reference video's structure, hooks, pacing, and style — then generate a matching script, AI voiceover, and rendered MP4 video for free inside this app."
)

# --- Model Configuration ---
MODEL_CHAIN = [
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]

TTS_MODEL_CHAIN = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
]

TTS_VOICES = [
    "Kore",
    "Puck",
    "Charon",
    "Fenrir",
    "Aoede",
    "Despina",
    "Zephyr",
]

VIDEO_ENGINES = [
    "Free AI Video (AI Images + Motion + Voiceover — $0)",
    "Gemini Omni 1.2 Flash (Paid API — 3–15s clips + native audio)",
    "Veo 3.1 Fast (Paid API — 5–8s clips)",
]

MIME_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".aac": "audio/aac",
}


# --- API Key & Client ---
def get_api_key() -> str:
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return secret_key
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


with st.sidebar:
    st.header("⚙️ Settings")
    stored_key = get_api_key()
    if stored_key:
        api_key = stored_key
        st.success("GEMINI_API_KEY loaded from secrets/environment.")
    else:
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="AIza...",
            help="Add GEMINI_API_KEY to Streamlit Secrets for automatic login.",
        )

    selected_model = st.selectbox(
        "Preferred Gemini Model",
        options=MODEL_CHAIN,
        index=0,
        help="If the selected model is temporarily busy (503/429), the app automatically falls back to the next model.",
    )

    st.divider()
    st.markdown(
        "**3-Step Workflow:**\n"
        "1. **Analyze** a reference video (link, file, or transcript).\n"
        "2. **Generate** a matching script on your own topic.\n"
        "3. **Produce** free AI voiceover + rendered MP4 video."
    )

if not api_key:
    st.warning("Please enter your Gemini API Key in the sidebar (or add `GEMINI_API_KEY` to Streamlit Secrets) to continue.")
    st.stop()

client = genai.Client(api_key=api_key)

# --- Session State ---
for key, default in {
    "analysis_result": "",
    "reference_label": "",
    "generated_script": "",
    "voiceover_text": "",
    "voiceover_wav": None,
    "video_prompts": "",
    "rendered_clips": [],
    "final_video_bytes": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# --- Helpers ---
def extract_youtube_id(url: str) -> str | None:
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if "youtu.be" in host:
        vid = parsed.path.lstrip("/").split("/")[0]
        return vid or None
    if "youtube.com" in host or "youtube-nocookie.com" in host:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        match = re.match(r"^/(shorts|embed|live|v)/([^/?]+)", parsed.path)
        if match:
            return match.group(2)
    return None


def normalize_youtube_url(url: str) -> str | None:
    vid = extract_youtube_id(url)
    if vid:
        return f"https://www.youtube.com/watch?v={vid}"
    return None


def fetch_youtube_transcript_text(video_id: str) -> str:
    ytt_api = YouTubeTranscriptApi()
    transcript = ytt_api.fetch(video_id)
    snippets = transcript.to_raw_data()
    lines = []
    for s in snippets:
        start = int(s.get("start", 0))
        mins, secs = divmod(start, 60)
        text = s.get("text", "").replace("\n", " ").strip()
        if text:
            lines.append(f"[{mins:02d}:{secs:02d}] {text}")
    return "\n".join(lines)


def _call_model_with_timeout(model_name: str, contents, timeout_sec: int = 45, config=None) -> str:
    def _run():
        kwargs = {"model": model_name, "contents": contents}
        if config is not None:
            kwargs["config"] = config
        resp = client.models.generate_content(**kwargs)
        if not resp.text:
            raise RuntimeError("Empty response returned by model.")
        return resp.text

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_run)
        try:
            return future.result(timeout=timeout_sec)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"Request to `{model_name}` timed out after {timeout_sec}s.")


def generate_with_fallback(
    contents,
    primary_model: str,
    status_box=None,
    timeout_sec: int = 45,
    max_models: int = 4,
    config=None,
) -> str:
    ordered_models = ([primary_model] + [m for m in MODEL_CHAIN if m != primary_model])[:max_models]
    last_error = None

    for model_name in ordered_models:
        for attempt in range(2):
            try:
                return _call_model_with_timeout(
                    model_name=model_name,
                    contents=contents,
                    timeout_sec=timeout_sec,
                    config=config,
                )
            except TimeoutError as tex:
                last_error = tex
                if status_box and model_name != ordered_models[-1]:
                    status_box.warning(f"`{model_name}` timed out ({timeout_sec}s). Trying next model...")
                break
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                is_transient = any(
                    code in err_str
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "overloaded")
                )
                if is_transient and attempt == 0:
                    if status_box:
                        status_box.warning(f"`{model_name}` is busy, retrying in 3s...")
                    time.sleep(3)
                    continue
                if status_box and model_name != ordered_models[-1]:
                    status_box.info(f"Switching from `{model_name}` to fallback model...")
                break

    raise RuntimeError(f"All models failed. Last error: {last_error}")


def ensure_wav_bytes(raw_audio: bytes) -> bytes:
    if raw_audio[:4] == b"RIFF":
        return raw_audio
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(raw_audio)
    return buf.getvalue()


def get_wav_duration_seconds(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate else 0.0


def generate_tts_audio(
    text: str,
    voice_name: str,
    style_note: str,
    primary_tts_model: str,
    status_box=None,
) -> bytes:
    tts_client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    ordered_models = [primary_tts_model] + [m for m in TTS_MODEL_CHAIN if m != primary_tts_model]
    last_error = None

    clean_text = text.strip()
    if style_note.strip():
        tts_contents_options = [
            [{"role": "user", "parts": [{"text": clean_text, "speech_metadata": {"style": style_note.strip()}}]}],
            clean_text,
        ]
    else:
        tts_contents_options = [clean_text]

    for model_name in ordered_models:
        for attempt in range(2):
            try:
                configs_to_try = [
                    {
                        "response_modalities": ["AUDIO"],
                        "speech_config": {"voice_config": {"voice": voice_name}},
                    },
                    types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                    voice_name=voice_name
                                )
                            )
                        ),
                    ),
                ]
                response = None
                cfg_err = None
                for tts_contents in tts_contents_options:
                    for cfg in configs_to_try:
                        try:
                            response = tts_client.models.generate_content(
                                model=model_name,
                                contents=tts_contents,
                                config=cfg,
                            )
                            break
                        except Exception as inner_exc:
                            cfg_err = inner_exc
                            if "503" in str(inner_exc) or "429" in str(inner_exc):
                                raise inner_exc
                    if response is not None:
                        break

                if response is None:
                    raise cfg_err or RuntimeError("TTS request failed.")

                for part in getattr(response, "parts", []) or []:
                    if getattr(part, "inline_data", None) and part.inline_data.data:
                        return ensure_wav_bytes(part.inline_data.data)

                for cand in getattr(response, "candidates", []) or []:
                    for part in getattr(cand.content, "parts", []) or []:
                        if getattr(part, "inline_data", None) and part.inline_data.data:
                            return ensure_wav_bytes(part.inline_data.data)

                raise RuntimeError("No audio data returned by TTS model.")
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                is_transient = any(
                    code in err_str
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "overloaded")
                )
                if is_transient and attempt == 0:
                    if status_box:
                        status_box.warning(f"`{model_name}` is busy, retrying in 3s...")
                    time.sleep(3)
                    continue
                if status_box and model_name != ordered_models[-1]:
                    status_box.info(f"Switching from `{model_name}` to fallback TTS model...")
                break

    raise RuntimeError(f"Voiceover generation failed. Last error: {last_error}")


def _make_fallback_card(width: int, height: int, title: str) -> Image.Image:
    img = Image.new("RGB", (width, height), (18, 22, 36))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        r = int(16 + 24 * (y / height))
        g = int(20 + 28 * (y / height))
        b = int(38 + 52 * (y / height))
        draw.line([(0, y), (width, y)], fill=(r, g, b))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size=42)
    except Exception:
        font = ImageFont.load_default()
    words = title.split()
    lines, cur = [], ""
    for w in words:
        test = f"{cur} {w}".strip()
        if len(test) > 22 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = test
    if cur:
        lines.append(cur)
    y_start = height // 2 - (len(lines) * 56) // 2
    for idx, line in enumerate(lines):
        draw.text((60, y_start + idx * 56), line, fill=(240, 244, 255), font=font)
    return img


def _crop_to_aspect(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src_ratio = img.width / img.height
    tgt_ratio = target_w / target_h
    if src_ratio > tgt_ratio:
        new_w = int(img.height * tgt_ratio)
        left = (img.width - new_w) // 2
        img = img.crop((left, 0, left + new_w, img.height))
    elif src_ratio < tgt_ratio:
        new_h = int(img.width / tgt_ratio)
        top = (img.height - new_h) // 2
        img = img.crop((0, top, img.width, top + new_h))
    return img.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _fetch_wikimedia_image(keywords: str, width: int, height: int) -> Image.Image | None:
    if not keywords.strip():
        return None
    try:
        api_url = "https://commons.wikimedia.org/w/api.php"
        params = {
            "action": "query",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": keywords.strip(),
            "gsrlimit": 6,
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": 1080,
            "format": "json",
        }
        headers = {"User-Agent": "VideoStructureStudio/1.0 (https://streamlit.app)"}
        resp = requests.get(api_url, params=params, headers=headers, timeout=15)
        if resp.status_code != 200:
            return None
        pages = resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            info_list = page.get("imageinfo", [])
            if not info_list:
                continue
            info = info_list[0]
            if info.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
                continue
            img_url = info.get("thumburl") or info.get("url")
            if not img_url:
                continue
            img_resp = requests.get(img_url, headers=headers, timeout=15)
            if img_resp.status_code == 200:
                img = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
                return _crop_to_aspect(img, width, height)
    except Exception:
        pass
    return None


def _fetch_free_scene_image(
    prompt_text: str,
    width: int,
    height: int,
    seed: int,
    title: str,
    keywords: str = "",
) -> Image.Image:
    encoded = quote(f"{prompt_text}, high quality, cinematic, no text, no watermark")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width={width}&height={height}&model=flux&nologo=true&private=true&seed={seed}"
    )
    headers = {"User-Agent": "Mozilla/5.0"}
    for attempt in range(2):
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image"):
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                if img.height > 200:
                    img = img.crop((0, 0, img.width, int(img.height * 0.94)))
                return _crop_to_aspect(img, width, height)
        except Exception:
            pass
        time.sleep(3 * (attempt + 1))

    # Fallback: Free Wikimedia Commons image search (never rate-limits Streamlit Cloud)
    wiki_img = _fetch_wikimedia_image(keywords or title, width, height)
    if wiki_img is not None:
        return wiki_img

    return _make_fallback_card(width, height, title)


def _animate_image_to_mp4(img: Image.Image, duration_sec: float, width: int, height: int, idx: int) -> bytes:
    fps = 24
    total_frames = max(24, int(round(duration_sec * fps)))
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, f"scene_{idx}.png")
        out_path = os.path.join(tmpdir, f"scene_{idx}.mp4")
        img.save(img_path, format="PNG")

        # Smooth Ken Burns zoom-in using FFmpeg
        vf_filter = (
            f"scale={width * 2}:{height * 2},"
            f"zoompan=z='min(zoom+0.0012,1.18)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            f":d={total_frames}:s={width}x{height}:fps={fps}"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loop", "1", "-i", img_path,
                "-vf", vf_filter, "-t", f"{duration_sec:.2f}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", out_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with open(out_path, "rb") as f:
            return f.read()


def render_single_video_clip(
    prompt_text: str,
    engine_choice: str,
    aspect_code: str,
    clip_seconds: float,
    seed: int = 42,
    title: str = "Scene",
    keywords: str = "",
    custom_image: Image.Image | None = None,
    status_box=None,
) -> bytes:
    """Render an MP4 clip via Free AI Storyboard (Custom/Pollinations/Wikimedia + FFmpeg), Gemini Omni, or Veo 3.1."""
    if engine_choice.startswith("Free"):
        w, h = (720, 1280) if aspect_code == "9:16" else (1280, 720)
        if custom_image is not None:
            img = _crop_to_aspect(custom_image.convert("RGB"), w, h)
        else:
            img = _fetch_free_scene_image(prompt_text, w, h, seed, title, keywords=keywords)
        return _animate_image_to_mp4(img, clip_seconds, w, h, seed)

    if "Omni" in engine_choice:
        omni_client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        full_prompt = (
            f"{prompt_text.strip()} "
            f"[Aspect ratio: {aspect_code}, duration: {int(clip_seconds)} seconds, smooth cinematic motion, no watermarks]"
        )
        interaction = omni_client.interactions.create(
            model="gemini-omni-1.2-flash",
            input=full_prompt,
        )
        out_vid = getattr(interaction, "output_video", None)
        if out_vid and getattr(out_vid, "data", None):
            data = out_vid.data
            if isinstance(data, str):
                return base64.b64decode(data)
            return data
        raise RuntimeError("Gemini Omni did not return video data.")

    veo_duration = max(5, min(8, int(clip_seconds)))
    operation = client.models.generate_videos(
        model="veo-3.1-fast-generate-001",
        prompt=prompt_text.strip(),
        config=types.GenerateVideosConfig(
            aspect_ratio=aspect_code,
            number_of_videos=1,
            duration_seconds=veo_duration,
            resolution="720p",
        ),
    )
    while not operation.done:
        if status_box:
            status_box.info("Rendering video clip with Veo 3.1...")
        time.sleep(8)
        operation = client.operations.get(operation)

    if not operation.response or not operation.response.generated_videos:
        raise RuntimeError("Veo did not return a video.")

    vid_obj = operation.response.generated_videos[0]
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "clip.mp4")
        client.files.download(file=vid_obj.video, destination=out_path)
        with open(out_path, "rb") as f:
            return f.read()


def stitch_clips_ffmpeg(clips_bytes: list[bytes], voiceover_wav: bytes | None = None) -> bytes:
    """Concatenate MP4 clips and optionally overlay a voiceover WAV track using ffmpeg."""
    with tempfile.TemporaryDirectory() as tmpdir:
        list_path = os.path.join(tmpdir, "concat.txt")
        with open(list_path, "w", encoding="utf-8") as lf:
            for idx, clip_data in enumerate(clips_bytes):
                clip_path = os.path.join(tmpdir, f"clip_{idx}.mp4")
                with open(clip_path, "wb") as cf:
                    cf.write(clip_data)
                lf.write(f"file '{clip_path}'\n")

        merged_video = os.path.join(tmpdir, "merged.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", merged_video,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        final_path = merged_video
        if voiceover_wav:
            vo_path = os.path.join(tmpdir, "voiceover.wav")
            with open(vo_path, "wb") as vf:
                vf.write(voiceover_wav)
            final_with_vo = os.path.join(tmpdir, "final_with_vo.mp4")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", merged_video, "-i", vo_path,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-shortest", final_with_vo,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            final_path = final_with_vo

        with open(final_path, "rb") as f:
            return f.read()


def extract_scene_prompts_json(
    script_text: str,
    visual_style: str,
    aspect_code: str,
    num_clips: int,
    primary_model: str,
) -> list[dict]:
    prompt = f"""Convert the script below into exactly {num_clips} sequential video scenes for AI visual generation.
Return ONLY a valid JSON array of objects, with no markdown fences or extra text.
Each object must have:
- "title": short scene label (e.g., "Scene 1: Hook")
- "keywords": 2 to 3 simple English search keywords for stock image fallback (e.g., "red ant leaf", "baby elephant jungle", "indian wedding flowers")
- "prompt": detailed literal English visual prompt for {visual_style} style in {aspect_code} framing. Be 100% explicit about the exact species/subject (e.g., "3D Pixar-style cute tiny red ant insect wearing a bridal veil, macro wildlife" — never vague metaphors that look human), action, setting, lighting, clean composition, no text or watermarks

Script:
{script_text}"""
    raw = generate_with_fallback(prompt, primary_model)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE).strip()
    data = json.loads(cleaned)
    if not isinstance(data, list) or not data:
        raise ValueError("Model did not return a valid scene list.")
    return data[:num_clips]


def upload_and_wait(file_path: str, mime_type: str, status_box=None):
    if status_box:
        status_box.info("Uploading media to Gemini for multimodal analysis...")
    uploaded = client.files.upload(file=file_path, config={"mime_type": mime_type})
    deadline = time.time() + 90
    while not uploaded.state or uploaded.state.name == "PROCESSING":
        if time.time() > deadline:
            raise TimeoutError("Media processing on Gemini timed out after 90s.")
        time.sleep(3)
        uploaded = client.files.get(name=uploaded.name)
    if uploaded.state.name == "FAILED":
        raise RuntimeError("Gemini failed to process this media file.")
    return uploaded


def download_non_youtube_media(url: str, tmpdir: str) -> tuple[str, str]:
    out_template = os.path.join(tmpdir, "media.%(ext)s")
    ydl_opts = {
        "format": "best[filesize<200M][ext=mp4]/bestaudio/best",
        "outtmpl": out_template,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 20,
        "http_headers": {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            )
        },
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_path = ydl.prepare_filename(info)

    if not os.path.exists(downloaded_path):
        candidates = [os.path.join(tmpdir, f) for f in os.listdir(tmpdir)]
        if not candidates:
            raise RuntimeError("No media file was downloaded.")
        downloaded_path = candidates[0]

    ext = os.path.splitext(downloaded_path)[1].lower()
    mime_type = MIME_TYPES.get(ext, "video/mp4")
    return downloaded_path, mime_type


# --- Prompts ---
ANALYSIS_PROMPT = """You are an expert video strategist, scriptwriter, and retention analyst.
Analyze the provided video (visuals, audio, pacing, delivery, and/or transcript) and extract a complete structural and stylistic blueprint so a creator can make a similar video on a different topic.

Output language: Match the primary language of the video.

Provide a clear, structured breakdown with these exact sections:
1. **Hook Analysis (0:00–0:05)**: What grabs attention in the first 5 seconds (spoken line, visual action, on-screen text, curiosity gap)?
2. **Section-by-Section Beat Map**: Break down the video chronologically with timestamps (or sequence order), showing each beat's purpose, duration/pacing, and transition into the next beat.
3. **Tone, Delivery & Visual Style**: Describe the narrator's voice/energy, sentence length, storytelling device (e.g., listicle, problem-agitate-solve, myth-busting, story arc), B-roll/editing rhythm, and on-screen text style.
4. **Retention & Turning Points**: Where does the video reset attention, escalate stakes, or deliver the payoff?
5. **Ending & Call-to-Action (CTA)**: How does it wrap up and transition into the CTA?
6. **Reusable Script Formula**: Give a concise fill-in-the-blank template capturing this exact video's winning formula."""


def build_script_prompt(
    analysis: str,
    user_input: str,
    duration: str,
    platform: str,
    language: str,
    extra_notes: str,
) -> str:
    return f"""You are an elite video scriptwriter. Your job is to write a complete, ready-to-record script for the user that **mirrors the exact structure, hook style, pacing, tone, and retention mechanics** of the analyzed reference video.

### Reference Video Blueprint
{analysis}

### User's Topic / Rough Script
{user_input}

### Production Constraints
- **Target Platform**: {platform}
- **Target Duration**: {duration}
- **Output Language**: {language}
- **Extra Instructions**: {extra_notes.strip() if extra_notes.strip() else "None"}

### Required Output Format
1. **3 Title & Thumbnail / Cover Hook Ideas** tailored to the user's topic.
2. **Full Production Script** broken into timestamped beats matching the reference video's structure:
   - For each beat, include:
     - **[Timestamp | Beat Name]**
     - **Visual / B-Roll / On-Screen Text:** (specific, actionable visual & editing direction)
     - **Spoken Script:** (exact word-for-word narration written to be spoken aloud naturally—no robotic filler)
3. **Delivery & Pacing Notes**: 3 quick tips on voice, cuts, and energy to match the reference style."""


def build_video_prompts_prompt(
    script_text: str,
    target_tool: str,
    aspect_ratio: str,
    visual_style: str,
) -> str:
    return f"""You are an AI video director and prompt engineer.
Convert the production script below into a **scene-by-scene list of ready-to-paste prompts** for **{target_tool}**.

### Parameters
- **Target Tool / Format**: {target_tool}
- **Aspect Ratio**: {aspect_ratio}
- **Visual Style**: {visual_style}

### Script
{script_text}

### Output Format
For each beat/scene in the script, output:
- **Scene # — [Timestamp] (Duration)**
  - **Spoken Line:** (brief quote of the matching narration)
  - **Video Prompt (copy-paste):** (detailed visual prompt specifying subject, action, camera angle/movement, lighting, mood, {visual_style} aesthetic, {aspect_ratio} framing, clean composition, no watermarks)
  - **On-Screen Text / Caption Overlay:** (short punchy text if applicable)"""


# --- STEP 1: ANALYZE REFERENCE VIDEO ---
st.header("Step 1: Analyze a Reference Video")

tab_link, tab_upload, tab_text = st.tabs(
    ["🔗 Video Link (YouTube / Facebook / etc.)", "📁 Upload Video or Audio File", "📝 Paste Transcript / Script"]
)

with tab_link:
    url_input = st.text_input(
        "Paste Video URL",
        placeholder="https://www.youtube.com/watch?v=... or https://www.youtube.com/shorts/...",
    )
    if st.button("Analyze Link", type="primary", key="btn_link"):
        if not url_input.strip():
            st.warning("Please paste a video URL first.")
        else:
            status = st.empty()
            with st.spinner("Analyzing video (max 30s per step)..."):
                try:
                    yt_url = normalize_youtube_url(url_input)
                    if yt_url:
                        status.info("Analyzing YouTube video with Gemini (25s timeout, auto-fallback to captions)...")
                        try:
                            contents = [
                                types.Part.from_uri(file_uri=yt_url, mime_type="video/mp4"),
                                ANALYSIS_PROMPT,
                            ]
                            fast_cfg = types.GenerateContentConfig(media_resolution="MEDIA_RESOLUTION_LOW")
                            analysis = generate_with_fallback(
                                contents,
                                selected_model,
                                status_box=status,
                                timeout_sec=25,
                                max_models=2,
                                config=fast_cfg,
                            )
                        except Exception as yt_err:
                            status.warning(f"Direct YouTube video timed out or unavailable ({yt_err}). Fetching captions...")
                            vid = extract_youtube_id(url_input)
                            transcript_text = fetch_youtube_transcript_text(vid)
                            if len(transcript_text) < 40:
                                raise RuntimeError("Transcript too short or unavailable.")
                            contents = f"{ANALYSIS_PROMPT}\n\nTranscript:\n{transcript_text}"
                            analysis = generate_with_fallback(contents, selected_model, status_box=status, timeout_sec=35)
                    else:
                        status.info("Downloading media from link...")
                        with tempfile.TemporaryDirectory() as tmpdir:
                            media_path, mime_type = download_non_youtube_media(url_input.strip(), tmpdir)
                            gemini_file = upload_and_wait(media_path, mime_type, status)
                            try:
                                status.info("Analyzing video structure & style...")
                                analysis = generate_with_fallback(
                                    [gemini_file, ANALYSIS_PROMPT],
                                    selected_model,
                                    status_box=status,
                                    timeout_sec=45,
                                )
                            finally:
                                try:
                                    client.files.delete(name=gemini_file.name)
                                except Exception:
                                    pass

                    status.empty()
                    st.session_state.analysis_result = analysis
                    st.session_state.reference_label = url_input.strip()
                    st.session_state.generated_script = ""
                    st.session_state.voiceover_wav = None
                    st.session_state.video_prompts = ""
                    st.session_state.rendered_clips = []
                    st.session_state.final_video_bytes = None
                except Exception as exc:
                    status.empty()
                    st.error(
                        f"Could not analyze this link: {exc}\n\n"
                        "Tip: If the video has no captions or is blocked, download it and use the **Upload** tab, or paste its transcript in the **Paste Transcript** tab."
                    )

with tab_upload:
    uploaded_file = st.file_uploader(
        "Upload a reference video or audio file",
        type=["mp4", "mov", "webm", "mkv", "avi", "mp3", "wav", "m4a", "ogg", "aac"],
    )
    if uploaded_file is not None:
        if st.button("Analyze Uploaded File", type="primary", key="btn_upload"):
            status = st.empty()
            with st.spinner("Uploading and analyzing media..."):
                try:
                    ext = os.path.splitext(uploaded_file.name)[1].lower()
                    mime_type = MIME_TYPES.get(ext, "video/mp4")
                    with tempfile.TemporaryDirectory() as tmpdir:
                        file_path = os.path.join(tmpdir, uploaded_file.name)
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())

                        gemini_file = upload_and_wait(file_path, mime_type, status)
                        try:
                            status.info("Analyzing video structure & style...")
                            analysis = generate_with_fallback(
                                [gemini_file, ANALYSIS_PROMPT],
                                selected_model,
                                status_box=status,
                                timeout_sec=45,
                            )
                        finally:
                            try:
                                client.files.delete(name=gemini_file.name)
                            except Exception:
                                pass

                    status.empty()
                    st.session_state.analysis_result = analysis
                    st.session_state.reference_label = uploaded_file.name
                    st.session_state.generated_script = ""
                    st.session_state.voiceover_wav = None
                    st.session_state.video_prompts = ""
                    st.session_state.rendered_clips = []
                    st.session_state.final_video_bytes = None
                except Exception as exc:
                    status.empty()
                    st.error(f"File analysis failed: {exc}")

with tab_text:
    pasted_transcript = st.text_area(
        "Paste the reference video's transcript or script",
        height=180,
        placeholder="Paste spoken text or captions from the video you want to model...",
    )
    if st.button("Analyze Transcript", type="primary", key="btn_text"):
        if len(pasted_transcript.strip()) < 40:
            st.warning("Please paste at least a few sentences (40+ characters) for an accurate structural analysis.")
        else:
            status = st.empty()
            with st.spinner("Analyzing transcript structure..."):
                try:
                    contents = f"{ANALYSIS_PROMPT}\n\nTranscript:\n{pasted_transcript.strip()}"
                    analysis = generate_with_fallback(contents, selected_model, status_box=status, timeout_sec=35)
                    status.empty()
                    st.session_state.analysis_result = analysis
                    st.session_state.reference_label = "Pasted Transcript"
                    st.session_state.generated_script = ""
                    st.session_state.voiceover_wav = None
                    st.session_state.video_prompts = ""
                    st.session_state.rendered_clips = []
                    st.session_state.final_video_bytes = None
                except Exception as exc:
                    status.empty()
                    st.error(f"Analysis failed: {exc}")

# --- Display Step 1 Output & Step 2 ---
if st.session_state.analysis_result:
    st.success(f"Blueprint ready for: **{st.session_state.reference_label}**")
    with st.expander("📊 Reference Video Structure & Style Blueprint", expanded=True):
        st.markdown(st.session_state.analysis_result)
        st.download_button(
            label="⬇️ Download Blueprint (.md)",
            data=st.session_state.analysis_result,
            file_name="video_blueprint.md",
            mime="text/markdown",
        )

    # --- STEP 2: GENERATE SIMILAR SCRIPT ---
    st.divider()
    st.header("Step 2: Create a Similar Video in Your Script")
    st.caption(
        "Paste your own topic, idea, or rough draft below. The AI will build a full script matching the reference video's exact structure and style."
    )

    user_topic_or_script = st.text_area(
        "Your Topic, Idea, or Rough Draft Script",
        height=160,
        placeholder="Example: '3 AI tools that save students 5 hours a week' — OR paste your rough script here to transform it into the reference video's style...",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        platform = st.selectbox(
            "Target Platform",
            ["YouTube Shorts / Reels / TikTok", "YouTube Long-Form", "Facebook Video", "LinkedIn Video"],
        )
    with col2:
        duration = st.selectbox(
            "Target Duration",
            ["Match Reference Video", "30–60 seconds (Short)", "2–4 minutes", "5–10 minutes", "10–15 minutes"],
        )
    with col3:
        language = st.selectbox(
            "Output Language",
            ["Match my input language", "English", "Hindi", "Bengali", "Spanish", "French", "Chinese", "Japanese", "Korean"],
        )

    extra_notes = st.text_input(
        "Optional Style Tweaks",
        placeholder="e.g., Make the hook punchier, add a subtle product mention before the CTA, keep sentences short...",
    )

    if st.button("✨ Generate My Similar Script", type="primary", key="btn_generate_script"):
        if len(user_topic_or_script.strip()) < 5:
            st.warning("Please enter your topic or rough script first.")
        else:
            status2 = st.empty()
            with st.spinner("Writing your script in the reference video's style..."):
                try:
                    script_prompt = build_script_prompt(
                        analysis=st.session_state.analysis_result,
                        user_input=user_topic_or_script.strip(),
                        duration=duration,
                        platform=platform,
                        language=language,
                        extra_notes=extra_notes,
                    )
                    generated = generate_with_fallback(script_prompt, selected_model, status_box=status2, timeout_sec=45)
                    status2.empty()
                    st.session_state.generated_script = generated
                    st.session_state.voiceover_text = ""
                    st.session_state.voiceover_wav = None
                    st.session_state.video_prompts = ""
                    st.session_state.rendered_clips = []
                    st.session_state.final_video_bytes = None
                except Exception as exc:
                    status2.empty()
                    st.error(f"Script generation failed: {exc}")

    if st.session_state.generated_script:
        st.subheader("📝 Your Ready-to-Record Script")
        st.markdown(st.session_state.generated_script)
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="⬇️ Download Script (.md)",
                data=st.session_state.generated_script,
                file_name="generated_video_script.md",
                mime="text/markdown",
            )
        with dl_col2:
            st.download_button(
                label="⬇️ Download Script (.txt)",
                data=st.session_state.generated_script,
                file_name="generated_video_script.txt",
                mime="text/plain",
            )

# --- STEP 3: PRODUCTION STUDIO (VOICEOVER + FREE IN-APP VIDEO + PROMPTS) ---
st.divider()
st.header("Step 3: Production Studio (Voiceover & In-App Video Generator)")
st.caption("Generate your free AI voiceover and render a ready-to-post MP4 video directly inside this app.")

tab_vo, tab_render, tab_vp = st.tabs(
    ["🎙️ AI Voiceover Generator", "🎬 Render Video in App (MP4)", "📋 Export Video Prompts"]
)

with tab_vo:
    if st.session_state.generated_script and not st.session_state.voiceover_text:
        if st.button("🪄 Extract Spoken Lines from My Script", key="btn_extract_spoken"):
            with st.spinner("Extracting clean spoken narration..."):
                try:
                    extract_prompt = (
                        "Extract ONLY the spoken narration lines from the video script below, in exact order, "
                        "removing all timestamps, headings, and visual/B-roll directions. Output plain spoken paragraphs only.\n\n"
                        f"{st.session_state.generated_script}"
                    )
                    st.session_state.voiceover_text = generate_with_fallback(extract_prompt, selected_model, timeout_sec=30)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not extract spoken lines: {exc}")

    vo_input = st.text_area(
        "Voiceover Text (spoken words only)",
        value=st.session_state.voiceover_text,
        height=160,
        placeholder="Click 'Extract Spoken Lines from My Script' above, or paste any narration text here...",
    )
    st.session_state.voiceover_text = vo_input

    vo_col1, vo_col2, vo_col3 = st.columns(3)
    with vo_col1:
        selected_voice = st.selectbox("Voice", TTS_VOICES, index=0)
    with vo_col2:
        selected_tts_model = st.selectbox("TTS Quality", TTS_MODEL_CHAIN, index=0)
    with vo_col3:
        voice_style = st.text_input(
            "Delivery Style",
            value="energetic, natural, conversational creator",
            placeholder="e.g., calm documentary, excited, dramatic",
        )

    if st.button("🎙️ Generate AI Voiceover", type="primary", key="btn_gen_vo"):
        if len(vo_input.strip()) < 5:
            st.warning("Please enter or extract voiceover text first.")
        else:
            vo_status = st.empty()
            with st.spinner("Generating studio voiceover audio..."):
                try:
                    wav_data = generate_tts_audio(
                        text=vo_input,
                        voice_name=selected_voice,
                        style_note=voice_style,
                        primary_tts_model=selected_tts_model,
                        status_box=vo_status,
                    )
                    vo_status.empty()
                    st.session_state.voiceover_wav = wav_data
                except Exception as exc:
                    vo_status.empty()
                    st.error(str(exc))

    if st.session_state.voiceover_wav:
        st.audio(st.session_state.voiceover_wav, format="audio/wav")
        st.download_button(
            label="⬇️ Download Voiceover (.wav)",
            data=st.session_state.voiceover_wav,
            file_name="ai_voiceover.wav",
            mime="audio/wav",
        )

with tab_render:
    st.success(
        "**Free AI Video Mode** is selected by default: it generates custom AI scene images, animates them with smooth Ken Burns zoom motion via FFmpeg, and syncs them with your AI Voiceover—**$0 cost**."
    )

    vr_col1, vr_col2, vr_col3 = st.columns(3)
    with vr_col1:
        video_engine = st.selectbox("Video Engine", VIDEO_ENGINES, index=0)
    with vr_col2:
        render_ar = st.selectbox("Aspect Ratio", ["9:16", "16:9"], index=0)
    with vr_col3:
        render_style = st.selectbox(
            "Visual Style",
            ["Cinematic Realistic", "Fast-Paced Creator / Vlog", "3D Motion Graphics / Explainer", "Minimalist Aesthetic"],
            key="render_style_select",
        )

    vr_col4, vr_col5 = st.columns(2)
    with vr_col4:
        num_scenes = st.slider("Number of Scenes to Render & Stitch", min_value=2, max_value=8, value=5)
    with vr_col5:
        clip_sec = st.slider(
            "Seconds per Scene (auto-matches voiceover length if enabled)",
            min_value=4,
            max_value=15,
            value=6,
        )

    use_vo_overlay = st.checkbox(
        "Sync & overlay my generated AI Voiceover (.wav) onto the video",
        value=bool(st.session_state.voiceover_wav),
        disabled=not bool(st.session_state.voiceover_wav),
    )

    custom_scene_uploads = st.file_uploader(
        "Optional: Upload Your Own Scene Images (used in order instead of auto-fetched images)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="custom_scene_imgs",
    )

    render_source_text = st.text_area(
        "Script or Custom Video Idea to Render",
        value=st.session_state.generated_script,
        height=130,
        placeholder="Generate a script in Step 2 (auto-filled here), or type a visual description to render directly...",
    )

    if st.button("🎬 Render & Stitch Video Now", type="primary", key="btn_render_video"):
        if len(render_source_text.strip()) < 10:
            st.warning("Please generate a script in Step 2 or enter a description first.")
        else:
            r_status = st.empty()
            try:
                with st.spinner("Planning scenes from your script..."):
                    scenes = extract_scene_prompts_json(
                        script_text=render_source_text.strip(),
                        visual_style=render_style,
                        aspect_code=render_ar,
                        num_clips=num_scenes,
                        primary_model=selected_model,
                    )

                per_scene_sec = float(clip_sec)
                if video_engine.startswith("Free") and use_vo_overlay and st.session_state.voiceover_wav:
                    vo_len = get_wav_duration_seconds(st.session_state.voiceover_wav)
                    if vo_len > 1.0:
                        per_scene_sec = max(3.0, vo_len / len(scenes))

                rendered = []
                progress = st.progress(0)
                custom_imgs = []
                if custom_scene_uploads:
                    for up in custom_scene_uploads:
                        try:
                            custom_imgs.append(Image.open(up))
                        except Exception:
                            pass

                for idx, scene in enumerate(scenes):
                    r_status.info(f"Rendering {scene['title']} ({idx + 1}/{len(scenes)})...")
                    if video_engine.startswith("Free") and idx > 0 and not custom_imgs:
                        time.sleep(3)
                    c_img = custom_imgs[idx] if idx < len(custom_imgs) else None
                    clip_bytes = render_single_video_clip(
                        prompt_text=scene["prompt"],
                        engine_choice=video_engine,
                        aspect_code=render_ar,
                        clip_seconds=per_scene_sec,
                        seed=100 + idx,
                        title=scene["title"],
                        keywords=scene.get("keywords", ""),
                        custom_image=c_img,
                        status_box=r_status,
                    )
                    rendered.append({"title": scene["title"], "prompt": scene["prompt"], "bytes": clip_bytes})
                    progress.progress((idx + 1) / len(scenes))

                st.session_state.rendered_clips = rendered

                r_status.info("Stitching scenes together with FFmpeg...")
                st.session_state.final_video_bytes = stitch_clips_ffmpeg(
                    [c["bytes"] for c in rendered],
                    voiceover_wav=st.session_state.voiceover_wav if use_vo_overlay else None,
                )

                r_status.empty()
                st.success("Your video is ready!")
            except Exception as exc:
                r_status.empty()
                err_msg = str(exc)
                if any(k in err_msg.lower() for k in ("billing", "permission", "403", "404", "not found", "quota")):
                    st.error(
                        f"Paid API error: {err_msg}\n\n"
                        "Switch **Video Engine** to **Free AI Video (AI Images + Motion + Voiceover — $0)** to render for free!"
                    )
                else:
                    st.error(f"Video rendering failed: {err_msg}")

    if st.session_state.final_video_bytes:
        st.subheader("🎞️ Final Stitched Video")
        st.video(st.session_state.final_video_bytes)
        st.download_button(
            label="⬇️ Download Final Video (.mp4)",
            data=st.session_state.final_video_bytes,
            file_name="final_ai_video.mp4",
            mime="video/mp4",
        )

    if len(st.session_state.rendered_clips) > 1:
        with st.expander("Individual Scene Clips"):
            for i, clip in enumerate(st.session_state.rendered_clips):
                st.markdown(f"**{clip['title']}** — _{clip['prompt']}_")
                st.video(clip["bytes"])
                st.download_button(
                    label=f"⬇️ Download Clip {i + 1} (.mp4)",
                    data=clip["bytes"],
                    file_name=f"scene_{i + 1}.mp4",
                    mime="video/mp4",
                    key=f"dl_clip_{i}",
                )

with tab_vp:
    vp_source = st.text_area(
        "Script to Convert into Video Prompts",
        value=st.session_state.generated_script,
        height=160,
        placeholder="Generate a script in Step 2 (it auto-fills here), or paste any script...",
    )

    vp_col1, vp_col2, vp_col3 = st.columns(3)
    with vp_col1:
        target_tool = st.selectbox(
            "Target Video Generator",
            ["Veo / Gemini Omni", "Sora / Runway / Kling", "Stock B-Roll Search & Shot List"],
        )
    with vp_col2:
        aspect_ratio = st.selectbox(
            "Aspect Ratio",
            ["9:16 (Shorts / Reels / TikTok)", "16:9 (YouTube Landscape)", "1:1 (Square)"],
        )
    with vp_col3:
        visual_style = st.selectbox(
            "Visual Style",
            ["Cinematic Realistic", "Fast-Paced Creator / Vlog", "3D Motion Graphics / Explainer", "Minimalist Aesthetic"],
            key="vp_style_select",
        )

    if st.button("📋 Generate Scene-by-Scene Video Prompts", type="primary", key="btn_gen_vp"):
        if len(vp_source.strip()) < 20:
            st.warning("Please generate or paste a script first.")
        else:
            vp_status = st.empty()
            with st.spinner("Generating scene-by-scene AI video prompts..."):
                try:
                    vp_prompt = build_video_prompts_prompt(
                        script_text=vp_source.strip(),
                        target_tool=target_tool,
                        aspect_ratio=aspect_ratio,
                        visual_style=visual_style,
                    )
                    prompts_md = generate_with_fallback(vp_prompt, selected_model, status_box=vp_status, timeout_sec=35)
                    vp_status.empty()
                    st.session_state.video_prompts = prompts_md
                except Exception as exc:
                    vp_status.empty()
                    st.error(f"Video prompt generation failed: {exc}")

    if st.session_state.video_prompts:
        st.markdown(st.session_state.video_prompts)
        st.download_button(
            label="⬇️ Download Video Prompts (.md)",
            data=st.session_state.video_prompts,
            file_name="ai_video_prompts.md",
            mime="text/markdown",
        )
