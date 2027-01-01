"""Central configuration and path constants (no secrets hardcoded)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

STATE_DIR = ROOT_DIR / "state"
OUTPUTS_DIR = ROOT_DIR / "outputs"
DATA_DIR = ROOT_DIR / "data"
NEWS_CACHE_DIR = DATA_DIR / "news_cache"
ROUNDS_DIR = OUTPUTS_DIR / "rounds"
LOGS_DIR = OUTPUTS_DIR / "logs"

GRID_SIZE = 9
NUM_WORDS = 8
MIN_ANSWER_LEN = 3

VALID_TOPICS = ("sports", "entertainment", "current_affairs", "other")

PERSONA_CONFIG = {
    "sports_fan": {
        "full_article_topics": ("sports",),
        "max_consecutive_misses": 3,
        "description": "Reads full articles on cricket, football, and other sports; headlines only for everything else.",
    },
    "entertainment_fan": {
        "full_article_topics": ("entertainment",),
        "max_consecutive_misses": 4,
        "description": "Reads full articles on films, music, and celebrities; headlines only for everything else.",
    },
    "current_affairs_fan": {
        "full_article_topics": ("current_affairs",),
        "max_consecutive_misses": 6,
        "description": "Reads full articles on politics, business, and tech; headlines only for everything else.",
    },
}

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MODELS_BY_ROLE = {
    "creator": "gemini-3.5-flash-lite",
    "player": "gemini-3.5-flash-lite",
    "reflector": "gemini-3.5-flash-lite",
}


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY from environment/.env, failing loudly if missing."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your environment or .env file."
        )
    return key


def get_model_name(role: str) -> str:
    """Resolve Gemini model ID per agent role ('creator', 'player', 'reflector')."""
    env_map = {
        "creator": "GEMINI_CREATOR_MODEL",
        "player": "GEMINI_PLAYER_MODEL",
        "reflector": "GEMINI_REFLECTOR_MODEL",
    }
    env_key = env_map.get(role, "")
    if env_key:
        val = os.getenv(env_key, "").strip()
        if val:
            return val
    return DEFAULT_MODELS_BY_ROLE.get(role, DEFAULT_MODEL)


def get_guardian_api_key() -> str:
    """Return The Guardian Open Platform key (defaults to public 'test' key)."""
    return os.getenv("GUARDIAN_API_KEY", "test").strip() or "test"


def ensure_dirs() -> None:
    """Create runtime directories if they do not exist."""
    for d in (STATE_DIR, OUTPUTS_DIR, NEWS_CACHE_DIR, ROUNDS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
