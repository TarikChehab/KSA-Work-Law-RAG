import json
import shutil
import subprocess
from html.parser import HTMLParser

import pytest

from conftest import ROOT

# Runs the page's own script against a minimal DOM and prints what displayResults rendered.
RUNNER = """
const fs = require('fs');
const vm = require('vm');
const [page, data] = process.argv.slice(1);
const script = fs.readFileSync(page, 'utf8').match(/<script>([\\s\\S]*?)<\\/script>/)[1];
const elements = {};
const element = () => ({
    innerHTML: '', style: {}, addEventListener() {},
    classList: { add() {}, remove() {} },
});
const context = vm.createContext({
    console,
    document: { getElementById: id => (elements[id] ??= element()) },
});
vm.runInContext(script, context);
context.displayResults(JSON.parse(data));
process.stdout.write(elements.resultsBox.innerHTML);
"""


class Rendered(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.tags, self.attributes, self.text = [], [], ""
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes += [name for name, _ in attrs]

    def handle_data(self, data):
        self.text += data


def render(value):
    data = {
        "search_type": "direct",
        "rewritten_query": value("rewritten_query"),
        "answer": {k: value(k) for k in ("question", "legal_answer", "referenced_article", "simplified")},
        "articles": [{k: value(k) for k in ("title", "article_id", "content", "part", "chapter")}],
    }
    result = subprocess.run(
        ["node", "-e", RUNNER, str(ROOT / "frontend" / "index.html"), json.dumps(data)],
        capture_output=True, check=True, encoding="utf-8",
    )
    return Rendered(result.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_results_are_shown_as_text_not_html():
    def payload(field):
        return f"<img src=x onerror=\"alert('{field}')\"><script>{field}</script> & نص"

    page = render(payload)

    assert "img" not in page.tags
    assert "script" not in page.tags
    assert "onerror" not in page.attributes
    for field in ("rewritten_query", "question", "legal_answer", "referenced_article", "simplified",
                  "title", "article_id", "content", "part", "chapter"):
        assert payload(field) in page.text
