import os
import re
import tempfile
import time
from urllib.parse import parse_qs, urlparse

import streamlit as st
import yt_dlp
from google import genai
from google.genai import types
from youtube_transcript_api import YouTubeTranscriptApi

# --- Page Config ---
st.set_page_config(
    page_title="Video Structure Analyzer & Script Studio",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Video Structure Analyzer & Script Studio")
st.caption(
    "Analyze any reference video's structure, hooks, pacing, and style — then turn your own topic or rough draft into a ready-to-record script in that exact style."
)

# --- Model Configuration ---
MODEL_CHAIN = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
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
        "**How it works:**\n"
        "1. **Analyze** a reference video (YouTube link, other video link, uploaded file, or pasted transcript).\n"
        "2. **Generate** a matching script from your own topic or rough draft."
    )

if not api_key:
    st.warning("Please enter your Gemini API Key in the sidebar (or add `GEMINI_API_KEY` to Streamlit Secrets) to continue.")
    st.stop()

client = genai.Client(api_key=api_key)

# --- Session State ---
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = ""
if "reference_label" not in st.session_state:
    st.session_state.reference_label = ""
if "generated_script" not in st.session_state:
    st.session_state.generated_script = ""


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


def generate_with_fallback(contents, primary_model: str, status_box=None) -> str:
    ordered_models = [primary_model] + [m for m in MODEL_CHAIN if m != primary_model]
    last_error = None

    for model_name in ordered_models:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                )
                if response.text:
                    return response.text
                raise RuntimeError("Empty response returned by model.")
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                is_transient = any(code in err_str for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "overloaded"))
                if is_transient and attempt == 0:
                    if status_box:
                        status_box.warning(f"`{model_name}` is busy, retrying in 3s...")
                    time.sleep(3)
                    continue
                if status_box and model_name != ordered_models[-1]:
                    status_box.info(f"Switching from `{model_name}` to fallback model...")
                break

    raise RuntimeError(f"All models failed. Last error: {last_error}")


def upload_and_wait(file_path: str, mime_type: str, status_box=None):
    if status_box:
        status_box.info("Uploading media to Gemini for multimodal analysis...")
    uploaded = client.files.upload(file=file_path, config={"mime_type": mime_type})
    while not uploaded.state or uploaded.state.name == "PROCESSING":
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
            with st.spinner("Analyzing video..."):
                try:
                    yt_url = normalize_youtube_url(url_input)
                    if yt_url:
                        status.info("Sending YouTube video directly to Gemini (bypasses server download blocks)...")
                        try:
                            contents = [
                                types.Part.from_uri(file_uri=yt_url, mime_type="video/mp4"),
                                ANALYSIS_PROMPT,
                            ]
                            analysis = generate_with_fallback(contents, selected_model, status)
                        except Exception as yt_err:
                            status.warning(f"Direct YouTube video mode failed ({yt_err}). Trying transcript fallback...")
                            vid = extract_youtube_id(url_input)
                            transcript_text = fetch_youtube_transcript_text(vid)
                            if len(transcript_text) < 40:
                                raise RuntimeError("Transcript too short or unavailable.")
                            contents = f"{ANALYSIS_PROMPT}\n\nTranscript:\n{transcript_text}"
                            analysis = generate_with_fallback(contents, selected_model, status)
                    else:
                        status.info("Downloading media from link...")
                        with tempfile.TemporaryDirectory() as tmpdir:
                            media_path, mime_type = download_non_youtube_media(url_input.strip(), tmpdir)
                            gemini_file = upload_and_wait(media_path, mime_type, status)
                            try:
                                status.info("Analyzing video structure & style...")
                                analysis = generate_with_fallback([gemini_file, ANALYSIS_PROMPT], selected_model, status)
                            finally:
                                try:
                                    client.files.delete(name=gemini_file.name)
                                except Exception:
                                    pass

                    status.empty()
                    st.session_state.analysis_result = analysis
                    st.session_state.reference_label = url_input.strip()
                    st.session_state.generated_script = ""
                except Exception as exc:
                    status.empty()
                    st.error(
                        f"Could not analyze this link: {exc}\n\n"
                        "Tip: If the video is private or blocked by the platform, download it and use the **Upload** tab, or paste its transcript in the **Paste Transcript** tab."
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
                            analysis = generate_with_fallback([gemini_file, ANALYSIS_PROMPT], selected_model, status)
                        finally:
                            try:
                                client.files.delete(name=gemini_file.name)
                            except Exception:
                                pass

                    status.empty()
                    st.session_state.analysis_result = analysis
                    st.session_state.reference_label = uploaded_file.name
                    st.session_state.generated_script = ""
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
                    analysis = generate_with_fallback(contents, selected_model, status)
                    status.empty()
                    st.session_state.analysis_result = analysis
                    st.session_state.reference_label = "Pasted Transcript"
                    st.session_state.generated_script = ""
                except Exception as exc:
                    status.empty()
                    st.error(f"Analysis failed: {exc}")

# --- Display Step 1 Output ---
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
    st.caption("Paste your own topic, idea, or rough draft below. The AI will rewrite or build it into a full script matching the reference video's exact structure and style.")

    user_topic_or_script = st.text_area(
        "Your Topic, Idea, or Rough Draft Script",
        height=180,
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
                    generated = generate_with_fallback(script_prompt, selected_model, status2)
                    status2.empty()
                    st.session_state.generated_script = generated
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
