"""Import backend_api without the law CSVs, model downloads or an API key.

The heavy retrieval libraries are replaced with stubs, so only the packages in
requirements-dev.txt are needed to run the tests.
"""
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ARTICLES = pd.DataFrame(
    [
        {
            "article_id": "98",
            "title": "ساعات العمل",
            "text": "لا يجوز تشغيل العامل تشغيلاً فعلياً أكثر من ثماني ساعات في اليوم الواحد.",
            "part": "الباب السادس",
            "chapter": "الفصل الثاني",
        }
    ],
    dtype=str,
)


def _stub_module(name, **attributes):
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


@pytest.fixture
def backend(monkeypatch):
    """A freshly imported backend_api whose Gemini client is a mock."""
    monkeypatch.setitem(
        sys.modules, "langchain_chroma", _stub_module("langchain_chroma", Chroma=MagicMock())
    )
    monkeypatch.setitem(
        sys.modules,
        "langchain_huggingface",
        _stub_module("langchain_huggingface", HuggingFaceEmbeddings=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        _stub_module("sentence_transformers", CrossEncoder=MagicMock()),
    )
    monkeypatch.delitem(sys.modules, "backend_api", raising=False)
    with (
        patch("pandas.read_csv", return_value=ARTICLES),
        patch("dotenv.load_dotenv"),
        patch("google.genai.Client"),
    ):
        import backend_api

    backend_api.gemini_client.aio.models.generate_content = AsyncMock()

    row = ARTICLES.iloc[0]
    backend_api.vectorstore.similarity_search.return_value = [
        SimpleNamespace(
            page_content=row["text"],
            metadata={k: row[k] for k in ("title", "article_id", "part", "chapter")},
        )
    ]
    backend_api.reranker.predict.return_value = [0.9]
    yield backend_api
    sys.modules.pop("backend_api", None)


@pytest.fixture
def gemini_replies(backend):
    """Queue the texts Gemini returns, in call order. Dicts are sent as JSON."""

    def queue(*replies):
        mock = backend.gemini_client.aio.models.generate_content
        mock.side_effect = [
            SimpleNamespace(
                text=json.dumps(r, ensure_ascii=False) if isinstance(r, dict) else r
            )
            for r in replies
        ]
        return mock

    return queue


@pytest.fixture
def api(backend):
    return TestClient(backend.app)
