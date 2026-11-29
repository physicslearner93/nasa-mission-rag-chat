"""Shared OpenAI connection settings.

The course provides Vocareum keys ("voc-..."), which must be sent to the Vocareum
OpenAI proxy. Any other key goes to api.openai.com. OPENAI_BASE_URL overrides both.
"""
import os
from pathlib import Path
from typing import Optional

try:  # read OPENAI_API_KEY from a .env file next to the code, if present
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

VOCAREUM_BASE_URL = "https://openai.vocareum.com/v1"
EMBEDDING_MODEL = "text-embedding-3-small"


def get_api_key(explicit_key: Optional[str] = None) -> str:
    key = (explicit_key or os.getenv("OPENAI_API_KEY") or os.getenv("CHROMA_OPENAI_API_KEY") or "").strip()
    if not key:
        raise ValueError("No OpenAI API key: set OPENAI_API_KEY or pass the key explicitly.")
    return key


def get_base_url(api_key: str) -> Optional[str]:
    if os.getenv("OPENAI_BASE_URL"):
        return os.getenv("OPENAI_BASE_URL")
    return VOCAREUM_BASE_URL if api_key.startswith("voc-") else None


def make_client(explicit_key: Optional[str] = None):
    from openai import OpenAI

    key = get_api_key(explicit_key)
    base_url = get_base_url(key)
    return OpenAI(api_key=key, base_url=base_url) if base_url else OpenAI(api_key=key)
