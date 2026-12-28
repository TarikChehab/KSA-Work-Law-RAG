#!/usr/bin/env python3
"""Build the two Saudi Labor Law CSV files that this app reads.

Source: the Arabic text of the law on the website of the Ministry of Human
Resources and Social Development (HRSD), which administers it.

    python scripts/build_dataset.py                   # download, build, check
    python scripts/build_dataset.py --html page.html  # use a saved copy of the page
    python scripts/build_dataset.py --check           # only check existing files

The wording is copied as published. Runs of whitespace become one space, and
list item numbers, which HTML leaves to the browser, are written out because
articles refer to their own paragraphs by number.
Anything the script does not recognise stops it; it never fills a gap.
"""
import argparse
import csv
import hashlib
import re
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup
from bs4.element import NavigableString

SOURCE_URL = (
    "https://www.hrsd.gov.sa/knowledge-centre/decisions-and-regulations/"
    "regulation-and-procedures/"
    "%D9%86%D8%B8%D8%A7%D9%85-%D8%A7%D9%84%D8%B9%D9%85%D9%84"
)
ROOT = Path(__file__).resolve().parents[1]
API_FILE = "data/nzam-3ml-combined-text-final.csv"
API_COLUMNS = ["article_id", "title", "text", "part", "chapter"]
CHROMA_FILE = "laws_with_QA_langchain_combined.csv"
CHROMA_COLUMNS = ["part", "article_id", "chapter", "title", "combined_for_embedding"]

# The law has articles 1-245, plus four inserted ("bis", مكرر) articles.
LAST_ARTICLE = 245
BIS_ARTICLES = {"11 مكرر", "79 مكرر", "131 مكرر", "229 مكرر"}
# Most parts have no chapters. An empty cell would be read back as NaN, which
# the API's response model rejects, so those articles get a dash.
NO_CHAPTER = "-"

# In two articles the web page runs lettered sub-items into the numbered list.
# These are the markers in the ministry's own PDF of the law:
# https://www.hrsd.gov.sa/sites/default/files/2025-11/labor-law.pdf
PDF_LIST_MARKERS = {
    "90": ["1", "أ", "ب", "ج", "د", "2"],
    "198": ["1", "2", "أ", "ب", "ج"],
}


class SourceFormatError(Exception):
    """The page is not laid out the way this script understands."""


# ---------- Arabic ordinals ----------

_UNITS = ["", "الأولى", "الثانية", "الثالثة", "الرابعة", "الخامسة",
          "السادسة", "السابعة", "الثامنة", "التاسعة"]
_TENS = ["", "", "العشر", "الثلاث", "الأربع", "الخمس", "الست", "السبع", "الثمان", "التسع"]


def _ordinals():
    """Map each spelling used in article headings to its number (1-299)."""
    below_100 = {word: n for n, word in enumerate(_UNITS) if word}
    below_100["العاشرة"] = 10
    for n, unit in enumerate(_UNITS[1:], 1):
        below_100[f"{'الحادية' if n == 1 else unit} عشرة"] = 10 + n
    for tens, stem in enumerate(_TENS):
        for ending in ("ون", "ين") if stem else ():
            below_100[stem + ending] = tens * 10
            for n, unit in enumerate(_UNITS[1:], 1):
                below_100[f"{'الحادية' if n == 1 else unit} و{stem}{ending}"] = tens * 10 + n
    table = dict(below_100)
    table.update({"المائة": 100, "المئتان": 200, "المائتان": 200})
    for word, n in below_100.items():
        table[f"{word} بعد المائة"] = 100 + n
        table[f"{word} بعد المائتين"] = 200 + n
    return table


ORDINALS = _ordinals()


def article_id_from_heading(line):
    """Return '77' or '11 مكرر' for an article heading, or None for other text."""
    match = re.fullmatch(r"المادة (.+?)( مكرر)?\s*:?", line.strip())
    if not match:
        return None
    number = ORDINALS.get(match[1])
    if number:
        return f"{number}{match[2] or ''}"
    if line.rstrip().endswith(":") and len(line.split()) <= 8:
        raise SourceFormatError(f"cannot read article heading: {line!r}")
    return None


# ---------- HTML to articles ----------

def _clean(text):
    return re.sub(r"\s+", " ", text).strip()


def _lines(node, counter=None):
    """Yield (text, is_centred) for each displayed line under node.

    The page nests some lists by mistake (item 2 of a paragraph inside item 1),
    so a nested list carries on its parent's numbering. It also has an article
    heading inside a list item, so numbering restarts after a heading.
    """
    for child in node.children:
        if isinstance(child, NavigableString):
            if child.strip():
                yield _clean(child), False
        elif child.name == "ol":
            yield from _lines(child, counter or [int(child.get("start", 1))])
        elif child.name == "li":
            if counter is None:
                raise SourceFormatError("list item outside a numbered list")
            marker = f"{counter[0]}. "
            counter[0] += 1
            for text, centred in _lines(child, counter):
                yield marker + text, centred
                marker = ""
                if article_id_from_heading(text):
                    counter[0] = 1
        elif child.name in ("p", "div", "h2", "h3", "h4"):
            if child.find(["p", "ol", "div"]):
                yield from _lines(child, counter)
                continue
            for br in child.find_all("br"):
                br.replace_with("\0")
            centred = "text-align-center" in (child.get("class") or [])
            for part in child.get_text().split("\0"):
                if _clean(part):
                    yield _clean(part), centred
        elif child.name == "br":
            continue
        elif child.name in ("strong", "span", "em", "b", "a", "sup"):
            if _clean(child.get_text()):
                yield _clean(child.get_text()), False
        else:
            raise SourceFormatError(f"unexpected <{child.name}> in the law's text")


def _law_body(html):
    soup = BeautifulSoup(html, "html.parser")
    bodies = [b for b in soup.select("div.field--name-body") if "المادة الأولى" in b.get_text()]
    if not bodies:
        raise SourceFormatError("the law's text is not on this page")
    return max(bodies, key=lambda b: len(b.get_text()))


def _use_pdf_markers(article_id, lines):
    markers = iter(PDF_LIST_MARKERS[article_id])
    try:
        lines = [re.sub(r"^\d+\. ", lambda _: f"{next(markers)}. ", line) for line in lines]
        complete = next(markers, None) is None
    except StopIteration:
        complete = False
    if not complete:
        raise SourceFormatError(f"the list in article {article_id} has changed")
    return lines


def parse_articles(html):
    """Return one dict per article, in page order, with the API_COLUMNS keys."""
    rows = []
    part = chapter = section = ""
    heading = None       # which heading ("part"/"chapter") is still collecting its name
    article_lines = None  # text lines of the current article; None between articles

    for line, centred in _lines(_law_body(html)):
        article_id = article_id_from_heading(line)
        if article_id:
            article_lines = []
            chapter_label = " - ".join(x for x in (chapter, section) if x)
            rows.append({"article_id": article_id, "title": line.rstrip(" :"),
                         "text": article_lines, "part": part,
                         "chapter": chapter_label or NO_CHAPTER})
            heading = None
        elif re.fullmatch(r"الباب ال\S+( عشر)?", line):
            part, chapter, section = line, "", ""
            heading, article_lines = "part", None
        elif re.fullmatch(r"الفصل ال\S+( عشر)?", line):
            chapter, section = line, ""
            heading, article_lines = "chapter", None
        elif re.match(r"(أولاً|ثانياً|ثالثاً|رابعاً):", line) and (centred or article_lines is None):
            section = line
            heading, article_lines = None, None
        elif heading == "part":
            part += (" " if ":" in part else ": ") + line
        elif heading == "chapter":
            chapter += (" " if ":" in chapter else ": ") + line
        elif centred and line.startswith("والله الموفق"):
            break
        elif centred or article_lines is None:
            raise SourceFormatError(f"unexpected heading: {line!r}")
        else:
            article_lines.append(line)

    for row in rows:
        if row["article_id"] in PDF_LIST_MARKERS:
            row["text"] = _use_pdf_markers(row["article_id"], row["text"])
        row["text"] = "\n".join(row["text"])
    return rows


# ---------- Checks ----------

def find_problems(rows):
    """Return a list of problems; an empty list means the articles are complete."""
    missing = [c for c in API_COLUMNS if any(c not in r for r in rows)]
    if missing:
        return [f"missing column: {c}" for c in missing]
    expected = [str(n) for n in range(1, LAST_ARTICLE + 1)] + sorted(BIS_ARTICLES)
    counts = Counter(r["article_id"] for r in rows)
    problems = [f"missing article: {i}" for i in expected if not counts[i]]
    problems += [f"duplicate article: {i}" for i, n in counts.items() if n > 1]
    problems += [f"unexpected article: {i}" for i in counts if i not in set(expected)]
    for row in rows:
        problems += [f"empty {c}: article {row['article_id']}"
                     for c in API_COLUMNS[1:] if not row[c].strip()]
    return problems


def _embedding_text(row):
    headings = [h for h in (row["part"], row["chapter"]) if h != NO_CHAPTER]
    return "\n".join([" | ".join(headings), row["title"], row["text"]])


def check_files(root):
    """Check both files on disk. Return a list of problems."""
    tables = {}
    for name, columns in ((API_FILE, API_COLUMNS), (CHROMA_FILE, CHROMA_COLUMNS)):
        path = Path(root) / name
        if not path.exists():
            return [f"missing file: {name}"]
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            tables[name] = list(reader)
            if reader.fieldnames != columns:
                return [f"{name}: columns are {reader.fieldnames}, expected {columns}"]
    api, chroma = tables[API_FILE], tables[CHROMA_FILE]
    problems = find_problems(api)
    if [r["article_id"] for r in api] != [r["article_id"] for r in chroma]:
        problems.append("the two files list different articles")
    else:
        problems += [f"{CHROMA_FILE}: article {a['article_id']} does not match {API_FILE}"
                     for a, c in zip(api, chroma)
                     if c["combined_for_embedding"] != _embedding_text(a)]
    return problems


# ---------- Files ----------

def write_datasets(rows, root):
    root = Path(root)
    (root / "data").mkdir(parents=True, exist_ok=True)
    chroma_rows = [dict(r, combined_for_embedding=_embedding_text(r)) for r in rows]
    for name, columns, data in ((API_FILE, API_COLUMNS, rows),
                                (CHROMA_FILE, CHROMA_COLUMNS, chroma_rows)):
        with (root / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8")


def main():
    parser = argparse.ArgumentParser(description="Build the Saudi Labor Law CSV files.")
    parser.add_argument("--html", type=Path, help="use a saved copy of the page")
    parser.add_argument("--check", action="store_true", help="only check existing files")
    args = parser.parse_args()

    if not args.check:
        try:
            html = args.html.read_text(encoding="utf-8") if args.html else fetch(SOURCE_URL)
            rows = parse_articles(html)
        except (OSError, SourceFormatError) as error:
            sys.exit(f"FAILED, nothing written: {error}")
        problems = find_problems(rows)
        if problems:
            sys.exit("FAILED, nothing written:\n  " + "\n  ".join(problems))
        write_datasets(rows, ROOT)
        digest = hashlib.sha256("\n".join(r["title"] + "\n" + r["text"] for r in rows).encode())
        repealed = [r["article_id"] for r in rows
                    if re.fullmatch(r"\(ملغاة\)", r["text"].replace("ـ", ""))]
        print(f"Source:    {args.html or SOURCE_URL}")
        print(f"Built:     {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
        print(f"Articles:  {len(rows)}")
        print(f"Repealed:  {len(repealed)} ({', '.join(repealed)})")
        print(f"Text hash: {digest.hexdigest()}")

    problems = check_files(ROOT)
    if problems:
        sys.exit("CHECK FAILED:\n  " + "\n  ".join(problems))
    print(f"Checks passed: {API_FILE}, {CHROMA_FILE}")


if __name__ == "__main__":
    main()
