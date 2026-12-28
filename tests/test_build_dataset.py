"""Tests for scripts/build_dataset.py, on a small page shaped like the ministry's."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_dataset as bd

C = '<p class="text-align-center">'
PAGE = f"""<html><body>
<div class="field--name-body"><p>كتلة أخرى قصيرة</p></div>
<div class="field--name-body"><div>
{C}<strong>الباب الأول</strong></p>{C}<strong>التعريفات</strong></p><p>&nbsp;</p>
{C}الفصل الأول</p><p><strong>أحكام</strong></p><p>أولاً: قسم أول</p>
<p>المادة الأولى:&nbsp;</p><p>نص  <strong>أول</strong>&nbsp;.</p>
{C}ثانياً: قسم ثان</p>
<p>المادة الثانية :</p><p>يلتزم بما يأتي:</p>
<ol><li><p>بند أ</p><ol><li><p>بند ب</p></li><li><p>وفق الفقرتين (1) و(2)<br/>المادة الثالثة:</p></li></ol></li></ol>
<p>المادة الثالثة مشار إليها هنا.</p>
<ol start="4"><li>بند رابع</li></ol>
{C}الباب الثاني</p>{C}أحكام ختامية</p>
<p>المادة الثالثة مكرر:</p><p>(ملغـــــاة)</p>
{C}والله الموفق ,,,</p>
</div></div></body></html>"""


@pytest.fixture
def rows():
    return bd.parse_articles(PAGE)


def by_id(rows, article_id):
    return next(r for r in rows if r["article_id"] == article_id)


def good_rows():
    ids = [str(n) for n in range(1, bd.LAST_ARTICLE + 1)] + sorted(bd.BIS_ARTICLES)
    return [dict(article_id=i, title=f"المادة {i}", text="نص", part="باب", chapter="-") for i in ids]


@pytest.mark.parametrize("words,article_id", [
    ("الأولى", "1"), ("العاشرة", "10"), ("الحادية عشرة", "11"), ("الحادية عشرة مكرر", "11 مكرر"),
    ("العشرون", "20"), ("الحادية والعشرون", "21"), ("المائة", "100"),
    ("الأولى بعد المائة", "101"), ("الثالثة والثلاثين بعد المائة", "133"),
    ("الحادية والثلاثون بعد المائة مكرر", "131 مكرر"), ("المئتان", "200"),
    ("الخامسة والأربعون بعد المائتين", "245"),
])
def test_heading_words_become_article_ids(words, article_id):
    assert bd.article_id_from_heading(f"المادة {words} :") == article_id


def test_sentence_starting_with_article_reference_is_not_a_heading():
    assert bd.article_id_from_heading("المادة الثالثة مشار إليها هنا.") is None


def test_unreadable_article_heading_is_an_error():
    with pytest.raises(bd.SourceFormatError):
        bd.article_id_from_heading("المادة الثالتة:")


def test_every_article_found_in_order_even_when_heading_is_inside_a_list(rows):
    assert [r["article_id"] for r in rows] == ["1", "2", "3", "3 مكرر"]


def test_text_keeps_wording_and_only_collapses_whitespace(rows):
    assert by_id(rows, "1")["text"] == "نص أول ."


def test_misnested_list_numbering_continues(rows):
    assert by_id(rows, "2")["text"].split("\n") == [
        "يلتزم بما يأتي:", "1. بند أ", "2. بند ب", "3. وفق الفقرتين (1) و(2)"]


def test_list_start_attribute_is_respected(rows):
    assert by_id(rows, "3")["text"].endswith("\n4. بند رابع")


def test_numbering_restarts_when_an_article_heading_is_inside_a_list():
    page = PAGE.replace("<br/>المادة الثالثة:</p></li>",
                        "<br/>المادة الثالثة:</p></li><li><p>أول بنود الثالثة</p></li>")
    assert by_id(bd.parse_articles(page), "3")["text"].startswith("1. أول بنود الثالثة\n")


def test_list_markers_can_be_corrected_from_the_ministry_pdf(monkeypatch):
    monkeypatch.setitem(bd.PDF_LIST_MARKERS, "2", ["1", "أ", "ب"])
    assert by_id(bd.parse_articles(PAGE), "2")["text"].split("\n")[1:] == [
        "1. بند أ", "أ. بند ب", "ب. وفق الفقرتين (1) و(2)"]


def test_marker_correction_that_no_longer_fits_is_an_error(monkeypatch):
    monkeypatch.setitem(bd.PDF_LIST_MARKERS, "2", ["1", "أ"])
    with pytest.raises(bd.SourceFormatError):
        bd.parse_articles(PAGE)


def test_part_chapter_and_section_are_attached_not_mixed_into_text(rows):
    first, second, last = by_id(rows, "1"), by_id(rows, "2"), by_id(rows, "3 مكرر")
    assert first["part"] == "الباب الأول: التعريفات"
    assert first["chapter"] == "الفصل الأول: أحكام - أولاً: قسم أول"
    assert second["chapter"] == "الفصل الأول: أحكام - ثانياً: قسم ثان"
    assert (last["part"], last["chapter"]) == ("الباب الثاني: أحكام ختامية", "-")


def test_closing_formula_is_not_article_text(rows):
    assert by_id(rows, "3 مكرر")["text"] == "(ملغـــــاة)"


def test_page_without_the_law_is_an_error():
    with pytest.raises(bd.SourceFormatError):
        bd.parse_articles("<html><body>Access denied</body></html>")


def test_unknown_centred_line_is_an_error():
    with pytest.raises(bd.SourceFormatError):
        bd.parse_articles(PAGE.replace("ثانياً: قسم ثان", "عنوان غير معروف"))


def test_complete_rows_validate():
    assert bd.find_problems(good_rows()) == []


@pytest.mark.parametrize("break_it,expected", [
    (lambda r: r.pop(4), "missing article: 5"),
    (lambda r: r.append(dict(r[4])), "duplicate article: 5"),
    (lambda r: r[4].update(text="  "), "empty text: article 5"),
    (lambda r: r[4].update(part=""), "empty part: article 5"),
    (lambda r: r[4].update(chapter=""), "empty chapter: article 5"),
    (lambda r: r.append(dict(r[4], article_id="300")), "unexpected article: 300"),
    (lambda r: [x.pop("title") for x in r], "missing column: title"),
])
def test_problems_are_reported(break_it, expected):
    rows = good_rows()
    break_it(rows)
    assert expected in bd.find_problems(rows)


def test_files_match_what_the_app_reads(rows, tmp_path):
    bd.write_datasets(rows, tmp_path)
    api = pd.read_csv(tmp_path / "data/nzam-3ml-combined-text-final.csv", dtype=str)
    chroma = pd.read_csv(tmp_path / "laws_with_QA_langchain_combined.csv")
    assert list(api.columns) == ["article_id", "title", "text", "part", "chapter"]
    assert list(chroma.columns) == ["part", "article_id", "chapter", "title", "combined_for_embedding"]
    assert api.to_dict("records") == rows
    assert not chroma.isna().any().any()
    assert rows[0]["text"] in chroma["combined_for_embedding"][0]


def test_check_rejects_embedding_file_that_differs_from_article_file(tmp_path):
    bd.write_datasets(good_rows(), tmp_path)
    assert bd.check_files(tmp_path) == []
    path = tmp_path / "laws_with_QA_langchain_combined.csv"
    pd.read_csv(path, dtype=str).iloc[1:].to_csv(path, index=False)
    assert "the two files list different articles" in bd.check_files(tmp_path)
