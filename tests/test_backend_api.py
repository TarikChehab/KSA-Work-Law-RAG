import runpy
import sys
import types

import pytest
import uvicorn
from fastapi.testclient import TestClient

from conftest import ROOT

CSV = """article_id,title,text,part,chapter
7,المادة السابعة,نص المادة السابعة,الباب الأول,الفصل الأول
٧٧,المادة السابعة والسبعون,نص المادة السابعة والسبعين,الباب الخامس,الفصل الثالث
"""


class FakeGemini:
    """Returns `rewritten` for the rewriter model and a fixed answer otherwise."""

    rewritten = ""
    error = None

    def __init__(self, model_name):
        self.is_rewriter = "lite" in model_name

    def generate_content(self, prompt):
        if FakeGemini.error:
            raise FakeGemini.error
        text = FakeGemini.rewritten if self.is_rewriter else "Simplified Answer:\nشرح"
        return types.SimpleNamespace(text=text)


@pytest.fixture
def start_api(workdir, monkeypatch):
    """Run backend_api.py as `python backend_api.py` would, without the server loop."""
    (workdir / "data").mkdir()
    (workdir / "data" / "nzam-3ml-combined-text-final.csv").write_text(CSV, encoding="utf-8")

    genai = types.ModuleType("google.generativeai")
    genai.configure = lambda **kwargs: None
    genai.GenerativeModel = FakeGemini
    google = types.ModuleType("google")
    google.generativeai = genai
    transformers = types.ModuleType("sentence_transformers")
    transformers.CrossEncoder = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.generativeai", genai)
    monkeypatch.setitem(sys.modules, "sentence_transformers", transformers)
    monkeypatch.setattr(FakeGemini, "error", None)

    def start():
        served = {}
        monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: served.update(kwargs, app=app))
        runpy.run_path(str(ROOT / "backend_api.py"), run_name="__main__")
        return served

    return start


def search(app, rewritten):
    FakeGemini.rewritten = rewritten
    return TestClient(app).post("/api/search", json={"query": "سؤال"})


@pytest.mark.parametrize("number", ["7", "٧", "۷", " ٧ ", "77", "٧٧", "۷۷", "7٧"])
def test_article_number_is_found_in_any_digit_script(start_api, number):
    # The CSV spells article 7 in Western digits and 77 in Arabic-Indic digits.
    response = search(start_api()["app"], number)

    assert response.status_code == 200
    assert response.json()["search_type"] == "direct"
    expected = "نص المادة السابعة" if len(number.strip()) == 1 else "نص المادة السابعة والسبعين"
    assert [a["content"].split("\n")[1] for a in response.json()["articles"]] == [expected]


def test_unknown_article_is_still_a_404(start_api):
    response = search(start_api()["app"], "٩٩٩")

    assert response.status_code == 404
    assert "999" in response.json()["detail"]


def test_internal_error_is_logged_but_not_returned(start_api, monkeypatch, caplog):
    app = start_api()["app"]
    monkeypatch.setattr(FakeGemini, "error", RuntimeError("secret-key-123"))

    response = search(app, "7")

    assert response.status_code == 500
    assert "secret-key-123" not in response.text
    assert response.json()["detail"]
    assert "secret-key-123" in caplog.text


def test_binds_to_localhost_by_default(start_api):
    assert start_api()["host"] == "127.0.0.1"


def test_host_is_configurable(start_api, monkeypatch):
    monkeypatch.setenv("API_HOST", "0.0.0.0")
    assert start_api()["host"] == "0.0.0.0"


def preflight(app, origin):
    response = TestClient(app).options(
        "/api/search",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    return response.headers.get("access-control-allow-origin")


def test_default_cors_allows_the_local_file_page_only(start_api):
    app = start_api()["app"]

    assert preflight(app, "null") == "null"  # what browsers send for file:// pages
    assert preflight(app, "https://evil.example") is None


def test_cors_origins_are_configurable(start_api, monkeypatch):
    monkeypatch.setenv("API_ALLOWED_ORIGINS", "https://a.example, https://b.example")
    app = start_api()["app"]

    assert preflight(app, "https://a.example") == "https://a.example"
    assert preflight(app, "https://b.example") == "https://b.example"
    assert preflight(app, "null") is None
