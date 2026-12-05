"""Voice input and text-to-speech helpers for Phase 7."""
from __future__ import annotations

from io import BytesIO
import os
import re

from dotenv import load_dotenv
from groq import Groq
from gtts import gTTS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))


def transcribe_audio(audio_bytes: bytes, filename: str = "recording.wav") -> str:
    """Transcribe recorded audio with Groq Whisper (language auto-detection)."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to the project's .env file.")
    if not audio_bytes:
        raise ValueError("No audio was received. Please record your question again.")

    client = Groq(api_key=api_key)
    result = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model=os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo"),
        response_format="text",
    )
    text = result if isinstance(result, str) else getattr(result, "text", "")
    text = str(text or "").strip()
    if not text:
        raise ValueError("No speech was detected. Please try recording again.")
    return text


def text_to_speech(text: str, language_code: str = "en") -> bytes:
    """Convert an answer into MP3 audio using gTTS."""
    cleaned = re.sub(r"```.*?```", " ", str(text or ""), flags=re.DOTALL)
    cleaned = re.sub(r"[#*_>`|]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise ValueError("There is no answer text to read aloud.")
    # Keep generated speech within practical request limits.
    cleaned = cleaned[:4500]
    audio_buffer = BytesIO()
    gTTS(text=cleaned, lang=language_code, slow=False).write_to_fp(audio_buffer)
    return audio_buffer.getvalue()


def translate_question_to_english(question: str) -> str:
    """Translate a non-English question for better retrieval against English chunks."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to the project's .env file.")
    from langchain_groq import ChatGroq
    from langchain_core.messages import SystemMessage, HumanMessage

    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        max_tokens=250,
        api_key=api_key,
    )
    response = llm.invoke([
        SystemMessage(content="Translate the user's academic question into concise English for document search. Return only the translation. Preserve technical terms and names."),
        HumanMessage(content=question),
    ])
    content = response.content
    if isinstance(content, list):
        content = " ".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return str(content).strip() or question
