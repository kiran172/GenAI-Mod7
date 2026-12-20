"""Semantic search core: embeddings (Gemini), idempotent loading and $vectorSearch (MongoDB Atlas).

Settings come from environment variables or a .env file next to this file (see env.template).
No key is ever printed or logged.
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "50"))
DB_NAME = os.getenv("DB_NAME", "enterprise_ai")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "documents")
INDEX_NAME = os.getenv("INDEX_NAME", "vector_index")
FILTER_FIELDS = ("department", "country", "tenant_id", "document_type")
DEFAULT_NUM_CANDIDATES = int(os.getenv("NUM_CANDIDATES", "100"))  # 20 x limit 5; see results.md

# Counts every request sent to the embedding API in this process (used to prove re-runs embed nothing).
EMBED_STATS = {"api_calls": 0, "texts": 0}

_gclient = None
_coll = None


def _require(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Copy env.template to .env and fill it in.")
    return value


def gemini():
    global _gclient
    if _gclient is None:
        from google import genai
        _gclient = genai.Client(api_key=_require("GEMINI_API_KEY"))
    return _gclient


def collection():
    global _coll
    if _coll is None:
        from pymongo import MongoClient
        client = MongoClient(_require("MONGODB_URI"), appname="semantic-search")
        client.admin.command("ping")
        _coll = client[DB_NAME][COLLECTION_NAME]
    return _coll


# ---------- embeddings ----------

def l2_normalise(vec):
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else list(vec)


def embed(texts, task_type, retries=6):
    """One L2-normalised EMBED_DIM vector per text. Batches requests and retries 429/5xx with back-off."""
    from google.genai import errors, types
    out = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        for attempt in range(retries):
            try:
                EMBED_STATS["api_calls"] += 1
                resp = gemini().models.embed_content(
                    model=EMBED_MODEL, contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM))
                break
            except errors.APIError as exc:
                if getattr(exc, "code", None) in (429, 500, 503) and attempt < retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise
        EMBED_STATS["texts"] += len(batch)
        out.extend(l2_normalise(e.values) for e in resp.embeddings)
    return out


# ---------- loading ----------

def load_documents(path=HERE / "documents.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def text_for_embedding(d):
    return f"{d['title']}. {d['content']}"


def content_hash(d):
    # Model and dimension are part of the hash, so changing either re-embeds everything.
    return hashlib.sha256(f"{EMBED_MODEL}|{EMBED_DIM}|{text_for_embedding(d)}".encode("utf-8")).hexdigest()


def ingest(docs):
    """Idempotent load: unique document_id + upsert; only new or changed documents are embedded."""
    from pymongo import ASCENDING, UpdateOne
    coll = collection()
    coll.create_index([("document_id", ASCENDING)], unique=True)
    stored = {d["document_id"]: d.get("content_hash") for d in coll.find({}, {"document_id": 1, "content_hash": 1})}
    todo = [d for d in docs if stored.get(d["document_id"]) != content_hash(d)]
    calls_before = EMBED_STATS["api_calls"]
    if todo:
        vectors = embed([text_for_embedding(d) for d in todo], "RETRIEVAL_DOCUMENT")
        ops = [UpdateOne({"document_id": d["document_id"]},
                         {"$set": {**d, "embedding": v, "embedding_model": EMBED_MODEL,
                                   "embedding_dim": EMBED_DIM, "content_hash": content_hash(d)}},
                         upsert=True)
               for d, v in zip(todo, vectors)]
        coll.bulk_write(ops, ordered=False)
    return {"documents_in_file": len(docs), "embedded": len(todo), "skipped_unchanged": len(docs) - len(todo),
            "embedding_api_calls": EMBED_STATS["api_calls"] - calls_before,
            "documents_in_collection": coll.count_documents({})}


def ensure_index(timeout=600):
    """Create the vector index if missing and wait until it is queryable."""
    from pymongo.operations import SearchIndexModel
    coll = collection()
    definition = {"fields": [{"type": "vector", "path": "embedding", "numDimensions": EMBED_DIM, "similarity": "cosine"}]
                  + [{"type": "filter", "path": f} for f in FILTER_FIELDS]}
    existing = next((i for i in coll.list_search_indexes() if i["name"] == INDEX_NAME), None)
    if existing is None:
        coll.create_search_index(SearchIndexModel(definition=definition, name=INDEX_NAME, type="vectorSearch"))
    t0 = time.time()
    while True:
        idx = next((i for i in coll.list_search_indexes() if i["name"] == INDEX_NAME), None)
        if idx and idx.get("queryable"):
            break
        if time.time() - t0 > timeout:
            raise TimeoutError(f"index {INDEX_NAME} not queryable after {timeout}s")
        time.sleep(3)
    # The index can be queryable before every document is in it; wait until an exact search sees them all.
    n = coll.count_documents({})
    probe = [0.0] * EMBED_DIM
    probe[0] = 1.0
    while len(list(coll.aggregate([{"$vectorSearch": {"index": INDEX_NAME, "path": "embedding", "queryVector": probe,
                                                       "exact": True, "limit": max(n, 1)}},
                                   {"$project": {"_id": 1}}]))) < n:
        if time.time() - t0 > timeout:
            raise TimeoutError("index did not catch up with the collection")
        time.sleep(3)
    return definition


# ---------- search ----------

def build_filter(filters):
    clauses = []
    for field, value in (filters or {}).items():
        if value is None:
            continue
        if field not in FILTER_FIELDS:
            raise ValueError(f"cannot filter on {field!r}")
        clauses.append({field: {"$eq": value}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def semantic_search(query, filters=None, k=5, exact=False, num_candidates=None, query_vector=None):
    """Top-k documents by meaning. Returns (results, timings in ms: embed_ms, search_ms)."""
    t0 = time.perf_counter()
    if query_vector is None:
        query_vector = embed([query], "RETRIEVAL_QUERY")[0]
    t1 = time.perf_counter()
    stage = {"index": INDEX_NAME, "path": "embedding", "queryVector": query_vector, "limit": k}
    if exact:
        stage["exact"] = True
    else:
        stage["numCandidates"] = num_candidates or DEFAULT_NUM_CANDIDATES
    flt = build_filter(filters)
    if flt:
        stage["filter"] = flt
    pipeline = [{"$vectorSearch": stage},
                {"$project": {"_id": 0, "document_id": 1, "title": 1, "department": 1, "country": 1,
                              "tenant_id": 1, "document_type": 1, "score": {"$meta": "vectorSearchScore"}}}]
    results = list(collection().aggregate(pipeline))
    t2 = time.perf_counter()
    for r in results:
        r["score"] = round(r["score"], 4)
    return results, {"embed_ms": round((t1 - t0) * 1000, 1), "search_ms": round((t2 - t1) * 1000, 1)}
