import runpy

from langchain_chroma import Chroma

from conftest import ROOT, FakeEmbeddings

HEADER = "part,article_id,chapter,title,combined_for_embedding\n"


def build(workdir, *texts):
    rows = "".join(f"باب,{i},فصل,عنوان,{text}\n" for i, text in enumerate(texts, start=1))
    (workdir / "laws_with_QA_langchain_combined.csv").write_text(HEADER + rows, encoding="utf-8")
    runpy.run_path(str(ROOT / "build_chroma.py"), run_name="__main__")


def stored_texts():
    # Opened the way backend_api.py opens it.
    store = Chroma(persist_directory="./chroma_db", embedding_function=FakeEmbeddings())
    return sorted(store.get()["documents"])


def test_rerun_does_not_duplicate(workdir):
    build(workdir, "first", "second")
    build(workdir, "first", "second")

    assert stored_texts() == ["first", "second"]


def test_rerun_follows_edited_and_removed_rows(workdir):
    build(workdir, "first", "second", "third")
    build(workdir, "first", "changed")

    assert stored_texts() == ["changed", "first"]


def test_rerun_replaces_a_store_built_by_the_old_script(workdir):
    # The old script let Chroma pick random ids.
    Chroma.from_texts(["first", "second"], FakeEmbeddings(), persist_directory="./chroma_db")

    build(workdir, "first", "second")

    assert stored_texts() == ["first", "second"]
