"""Shared fixtures. Nothing here needs the law CSVs, a model download or an API key."""
import sys
import types
from pathlib import Path

import dotenv
import pytest
from chromadb.api.shared_system_client import SharedSystemClient

ROOT = Path(__file__).resolve().parent.parent


class FakeEmbeddings:
    """Small deterministic stand-in for the jina embedding model."""

    def __init__(self, **kwargs):
        pass

    def embed_query(self, text):
        return [float(len(text)), float(sum(map(ord, text)) % 97), 1.0]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Empty working directory, with the heavy packages replaced by stubs."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    # A developer's own .env must not change the results.
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: False)
    for name in ("API_HOST", "API_ALLOWED_ORIGINS"):
        monkeypatch.delenv(name, raising=False)

    huggingface = types.ModuleType("langchain_huggingface")
    huggingface.HuggingFaceEmbeddings = FakeEmbeddings
    monkeypatch.setitem(sys.modules, "langchain_huggingface", huggingface)

    # Chroma caches clients by path, and "./chroma_db" is a new folder in each test.
    SharedSystemClient.clear_system_cache()
    return tmp_path
