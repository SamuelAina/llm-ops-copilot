from __future__ import annotations
from pathlib import Path
import os
from dataclasses import dataclass
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

HF_MODEL_NAME = os.getenv("HF_MODEL_NAME", "google/flan-t5-base")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "512"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
TOP_P = float(os.getenv("TOP_P", "0.95"))


# -------------------------------------------------
# Load .env once, globally
# -------------------------------------------------
load_dotenv()


# -------------------------------------------------
# Config dataclass
# -------------------------------------------------

@dataclass
class LLMConfig:
    """
    Central configuration for all LLM backends.

    Values are loaded from environment variables (.env).
    """

    # ---------- Default backend ----------
    default_backend: str

    # ---------- Ollama ----------
    ollama_url: str
    ollama_model: str

    # ---------- HuggingFace ----------
    hf_model_name: str
    max_new_tokens: int

    # ---------- OpenAI ----------
    openai_api_key: str | None
    openai_model: str

    # ---------- Logging ----------
    log_level: str

    # -------------------------------------
    # Factory
    # -------------------------------------
    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            # Default backend
            default_backend=os.getenv("DEFAULT_LLM_BACKEND", "ollama"),

            # Ollama
            ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct"),

            # HuggingFace
            hf_model_name=os.getenv("HF_MODEL_NAME", "microsoft/phi-2"),
            max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "512")),

            # OpenAI
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),

            # Logging
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )
