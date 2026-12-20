# SEARCH-101 semantic search

Files: `search_core.py` (embed, load, index, search), `load.py`, `api.py` (FastAPI), `evaluate.py` (checks all acceptance criteria), `eval_questions.json` (20 questions, written before running), `documents.json`, `results.json` and `run_output.txt` (my run), `manager_note.md`, `risks_and_next_steps.md`.

Run from a clean setup:
1. `pip install -r requirements.txt`
2. Copy `env.template` to `.env` and fill in `MONGODB_URI`, `GEMINI_API_KEY` and `API_KEYS` (long random keys, `key:tenant,key:tenant`). `.env` is never committed.
3. `python load.py` (safe to re-run; creates the vector index and waits for it)
4. `python evaluate.py` (add `--scale-demo` for the 5,000-vector ANN demo; it creates and drops a temporary collection)
5. `uvicorn api:app` then `curl -X POST localhost:8000/search -H "X-API-Key: <key>" -H "Content-Type: application/json" -d '{"query":"How do I take vacation?"}'`

Model: `gemini-embedding-001`, 768 dimensions, documents `RETRIEVAL_DOCUMENT`, queries `RETRIEVAL_QUERY`.

Note: the results in this folder were produced against a local `mongodb/mongodb-atlas-local` container, not the course Atlas cluster. Re-run `evaluate.py` against your cluster before quoting latency.
