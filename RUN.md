# Running this project locally

> Setup notes added during local bring-up. The repo ships **code + assets only** —
> the law dataset, the vector DB, and API keys are not included. A script builds the dataset.

## Status of blockers

| Need | Status | Notes |
|------|--------|-------|
| Python env | ✅ done | `.venv` on Python 3.12 (system 3.14 is too new for torch). |
| `requirements.txt` | ✅ added | Was missing from repo. |
| `.env` | ✅ scaffolded | Paste your **Gemini** key into `google_api_key`. |
| Launch bug | ✅ fixed | `uvicorn.run(...)` was commented out in `backend_api.py`. |
| **Law dataset CSV** | ✅ scripted | Run `scripts/build_dataset.py` — see below. |
| **`chroma_db/` vector store** | ❌ missing | Built from the dataset via `build_chroma.py`. |

## The law dataset

`python scripts/build_dataset.py` downloads the law and writes the two files the app
reads. It takes a few seconds and needs only `beautifulsoup4`.

| File | Read by | Columns |
|------|---------|---------|
| `data/nzam-3ml-combined-text-final.csv` | `backend_api.py`, at startup | `article_id`, `title`, `text`, `part`, `chapter` |
| `laws_with_QA_langchain_combined.csv` | `build_chroma.py` | `part`, `article_id`, `chapter`, `title`, `combined_for_embedding` |

### Source

- **Text:** [نظام العمل, Ministry of Human Resources and Social Development](https://www.hrsd.gov.sa/knowledge-centre/decisions-and-regulations/regulation-and-procedures/%D9%86%D8%B8%D8%A7%D9%85-%D8%A7%D9%84%D8%B9%D9%85%D9%84)
- **Retrieved:** 2026-12-28 (the page says it was last updated 2026-12-21)
- **Law:** Royal Decree M/51 of 23/8/1426H. The ministry's
  [PDF of the law](https://www.hrsd.gov.sa/sites/default/files/2025-11/labor-law.pdf), whose wording
  matches the page, lists amendments up to Royal Decree M/44 of 8/2/1446H
  ([gazette text](https://www.uqn.gov.sa/details?p=25379)). A web search on the retrieval
  date found no later amendment.
- **Articles:** 249, which is 1–245 plus 11, 79, 131 and 229 مكرر. 38 of them are repealed
  and hold only the ministry's "(ملغاة)" marker.
- **Text hash on that date:** `2ef7cc2203736bda07d94b1134a65efd71b81482616bc18e56e0ff764376a2c3`.
  The script prints the hash on every run. A different one means the ministry changed the text.

### Why the CSVs are not committed

The reuse terms conflict. Article 4 of the
[Saudi Copyright Law](https://misa.gov.sa/app/uploads/2025/08/Copyright-Law.pdf) excludes laws from
protection, but the ministry's [terms of use](https://www.hrsd.gov.sa/en/ministry/about-ministry/policies-strategies/policies/818)
do not allow its portal content to be copied or distributed to the public without written consent.
Until that is settled, everyone builds their own copy and git ignores both files.

### Checks

The script writes nothing unless every article is present once, in the expected set, with no empty
field. It also stops if the page layout changes in a way it does not recognise.

```bash
python scripts/build_dataset.py --check   # recheck the files on disk
python -m pytest tests                    # tests for the script (pip install pytest)
```

If the site is unreachable, save the page from a browser and pass `--html page.html`.

### Known differences from the original dataset

- The original file name suggests it also held questions and answers. No official source publishes
  those, so `combined_for_embedding` holds only the part, chapter, article number and official text.
- The law gives its articles no titles, so `title` is the article's heading, such as "المادة الأولى".
- Parts without chapters have `-` in `chapter`, because an empty cell makes the API fail.
- Articles 90 and 198 use the list lettering in the ministry's PDF. The web page runs those
  sub-items into the main numbering.
- Article 15's list is numbered 4–8 in both ministry copies, and is left that way.

## Run steps (once you have the key)

```bash
# 1. Put your Gemini key in .env  ->  google_api_key=...

# 2. Build the dataset files
.venv/bin/python scripts/build_dataset.py

# 3. Build the vector store (one-time, downloads embedding model)
.venv/bin/python build_chroma.py

# 4. Start the API
.venv/bin/python backend_api.py
#    -> http://localhost:8000   (docs at /docs)

# 5. Open the UI
open frontend/index.html
```
