from dataclasses import dataclass
from pathlib import Path
import os


SPARSEGPT_CHAT_MODEL = "qwen3-sparsegpt:4b"


@dataclass(frozen=True)
class Config:
    data_dir: Path
    chat_model: str = "qwen3:4b"
    embedding_model: str = "qwen3-embedding:4b"
    dimensions: int = 1024
    context_length: int = 4096
    embedding_batch_size: int = 1
    embedding_context_length: int = 2048
    max_searches: int = 2
    max_file_bytes: int = 100 * 1024 * 1024

    @classmethod
    def from_environment(cls):
        root = Path(__file__).resolve().parent.parent
        data_dir = Path(os.environ.get("LOCAL_RAG_DATA_DIR", root / "data-4b")).resolve()
        if os.environ.get("LOCAL_RAG_USE_SPARSEGPT") == "1":
            # Only the chat model changes. Existing document vectors use the
            # same embedder and can be used to compare both chat models.
            return cls(data_dir=data_dir, chat_model=SPARSEGPT_CHAT_MODEL)
        return cls(data_dir=data_dir)


class AppError(Exception):
    """A concise, user-facing error, never a raw prompt or API response."""


class RunCancelled(AppError):
    pass

