"""Load documents.json into MongoDB and make sure the vector index exists. Safe to re-run."""
import json
import search_core

if __name__ == "__main__":
    stats = search_core.ingest(search_core.load_documents())
    search_core.ensure_index()
    stats.update(embedding_model=search_core.EMBED_MODEL, embedding_dim=search_core.EMBED_DIM)
    print(json.dumps(stats))
