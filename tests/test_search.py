import json

import pytest

QUESTION = "كم ساعات العمل"
REWRITTEN = "ما هو الحد الأقصى لساعات العمل اليومية؟"
GOOD_ANSWER = {
    "question": "ما هو الحد الأقصى لساعات العمل اليومية؟",
    "direct_article_found": True,
    "legal_answer": "لا يجوز تشغيل العامل أكثر من **ثماني ساعات** يومياً.\nوذلك وفق المادة 98.",
    "referenced_article": "المادة 98",
    "simplified": "أقصى حد هو ثماني ساعات في اليوم.",
}


def search(api, query=QUESTION):
    return api.post("/api/search", json={"query": query})


def test_normal_reply_fills_every_answer_field(api, gemini_replies):
    gemini_replies(REWRITTEN, GOOD_ANSWER)

    response = search(api)

    assert response.status_code == 200
    assert response.json() == {
        "rewritten_query": REWRITTEN,
        "articles": [
            {
                "title": "ساعات العمل",
                "article_id": "98",
                "content": "(المادة 98)\nلا يجوز تشغيل العامل تشغيلاً فعلياً أكثر من ثماني ساعات في اليوم الواحد.",
                "part": "الباب السادس",
                "chapter": "الفصل الثاني",
            }
        ],
        "answer": {
            "question": GOOD_ANSWER["question"],
            "legal_answer": GOOD_ANSWER["legal_answer"],
            "referenced_article": GOOD_ANSWER["referenced_article"],
            "simplified": GOOD_ANSWER["simplified"],
        },
        "search_type": "semantic",
    }


def test_answer_request_asks_gemini_for_the_structured_fields(api, gemini_replies):
    mock = gemini_replies(REWRITTEN, GOOD_ANSWER)

    search(api)

    config = mock.await_args_list[1].kwargs["config"]
    assert config["response_mime_type"] == "application/json"
    assert set(config["response_json_schema"]["required"]) == set(GOOD_ANSWER)


def test_article_number_uses_direct_lookup(api, gemini_replies):
    gemini_replies("98", GOOD_ANSWER)

    body = search(api, "المادة 98").json()

    assert body["search_type"] == "direct"
    assert body["answer"]["legal_answer"] == GOOD_ANSWER["legal_answer"]


def test_no_matching_article_returns_the_arabic_notice(api, backend, gemini_replies):
    # Anything the model adds here has no legal text behind it, so it is dropped.
    gemini_replies(
        REWRITTEN,
        {
            **GOOD_ANSWER,
            "direct_article_found": False,
            "legal_answer": "إجابة بلا سند",
            "referenced_article": "المادة 500",
            "simplified": "",
        },
    )

    response = search(api)

    assert response.status_code == 200
    assert response.json()["answer"] == {
        "question": GOOD_ANSWER["question"],
        "legal_answer": backend.NO_ARTICLE_ANSWER,
        "referenced_article": backend.NO_ARTICLE_REFERENCE,
        "simplified": backend.NO_ARTICLE_ANSWER,
    }


MALFORMED = {
    "plain text": "Question: ...\nSimplified Answer: ...",
    "truncated json": json.dumps(GOOD_ANSWER)[:60],
    "missing field": {k: v for k, v in GOOD_ANSWER.items() if k != "legal_answer"},
    "blank legal answer": {**GOOD_ANSWER, "legal_answer": "  "},
    "blocked reply": None,
}


@pytest.mark.parametrize("bad", MALFORMED.values(), ids=MALFORMED.keys())
def test_malformed_reply_is_retried(api, gemini_replies, bad):
    gemini_replies(REWRITTEN, bad, GOOD_ANSWER)

    response = search(api)

    assert response.status_code == 200
    assert response.json()["answer"]["legal_answer"] == GOOD_ANSWER["legal_answer"]


def test_repeated_malformed_reply_is_an_error_not_an_empty_answer(api, backend, gemini_replies):
    gemini_replies(REWRITTEN, "not json", "still not json")

    response = search(api)

    assert response.status_code == 502
    assert response.json()["detail"] == backend.ANSWER_FAILED


def test_blank_question_falls_back_to_the_users_question(api, gemini_replies):
    gemini_replies(REWRITTEN, {**GOOD_ANSWER, "question": ""})

    assert search(api).json()["answer"]["question"] == QUESTION


def test_empty_rewrite_falls_back_to_the_users_question(api, gemini_replies):
    gemini_replies(None, GOOD_ANSWER)

    response = search(api)

    assert response.status_code == 200
    assert response.json()["rewritten_query"] == QUESTION


def test_models_come_from_environment(monkeypatch, request):
    monkeypatch.setenv("GEMINI_REWRITE_MODEL", "rewrite-model")
    monkeypatch.setenv("GEMINI_ANSWER_MODEL", "answer-model")
    mock = request.getfixturevalue("gemini_replies")(REWRITTEN, GOOD_ANSWER)

    search(request.getfixturevalue("api"))

    assert [c.kwargs["model"] for c in mock.await_args_list] == ["rewrite-model", "answer-model"]
