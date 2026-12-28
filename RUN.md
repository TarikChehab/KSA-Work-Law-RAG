# Running this project locally

> Setup notes added during local bring-up. The repo ships **code + assets only** —
> the law dataset, the vector DB, and API keys are not included.

## Status of blockers

| Need | Status | Notes |
|------|--------|-------|
| Python env | ✅ done | `.venv` on Python 3.12 (system 3.14 is too new for torch). |
| `requirements.txt` | ✅ added | Was missing from repo. |
| `.env` | ✅ scaffolded | Paste your **Gemini** key into `google_api_key`. |
| Launch bug | ✅ fixed | `uvicorn.run(...)` was commented out in `backend_api.py`. |
| **Law dataset CSV** | ❌ missing | Blocks everything — see below. |
| **`chroma_db/` vector store** | ❌ missing | Built from the dataset via `build_chroma.py`. |

## The dataset gap (the real blocker)

Two different CSVs are referenced and neither is in the repo:

1. **`laws_with_QA_langchain_combined.csv`** — read by `build_chroma.py` to build the
   vector store. Needs columns: `part`, `article_id`, `chapter`, `title`,
   `combined_for_embedding`.
2. **`data/nzam-3ml-combined-text-final.csv`** — read by `backend_api.py` at startup
   for direct article lookups. Needs columns: `article_id`, `title`, `text`,
   `part`, `chapter`.

Until at least these exist, the backend **crashes on startup** (`pd.read_csv` on a
missing file) and semantic search has no index. Ask the repo author (Osama Alghamdi)
for the dataset, or supply your own Saudi Labor Law CSV matching the schema above.

## Run steps (once you have the dataset + key)

```bash
# 1. Put your Gemini key in .env  ->  google_api_key=...
#    Optional, to change models:
#    GEMINI_ANSWER_MODEL=gemini-helium            (writes the answer)
#    GEMINI_REWRITE_MODEL=gemini-3.5-flash-lite   (rewrites the question)

# 2. Place the dataset files
#    ./laws_with_QA_langchain_combined.csv
#    ./data/nzam-3ml-combined-text-final.csv

# 3. Build the vector store (one-time, downloads embedding model)
.venv/bin/python build_chroma.py

# 4. Start the API
.venv/bin/python backend_api.py
#    -> http://localhost:8000   (docs at /docs)

# 5. Open the UI
open frontend/index.html
```

`build_chroma.py` can be rerun safely: it updates the existing store and removes
entries that are no longer in the CSV.

## Network settings (optional, in `.env`)

| Variable | Default | Meaning |
|----------|---------|---------|
| `API_HOST` | `127.0.0.1` | Address the API listens on. `0.0.0.0` exposes it to your network, and the API has no login. |
| `API_ALLOWED_ORIGINS` | `null` | Comma-separated browser origins that may call the API. `null` is what browsers send for a page opened from disk. If you serve the page from a web server, set that address instead, e.g. `https://example.com`. |

Any website can make a browser send the `null` origin through a sandboxed frame, so
remove it from `API_ALLOWED_ORIGINS` if you no longer open the page from disk.

## Tests

The tests need no dataset, model download or API key. The page test also needs `node`,
and is skipped without it.

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```
