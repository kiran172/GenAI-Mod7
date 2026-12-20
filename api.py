"""Search API. Run with:  uvicorn api:app

The tenant comes only from the caller's API key, looked up on the server.
The request body cannot carry a tenant: unknown fields are rejected with 422.
"""
import os
import secrets
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

import search_core


def load_api_keys():
    """API_KEYS env var, format key:tenant,key:tenant. Keys never appear in code or logs."""
    keys = {}
    for pair in filter(None, (p.strip() for p in os.getenv("API_KEYS", "").split(","))):
        key, _, tenant = pair.rpartition(":")
        if key and tenant:
            keys[key] = tenant
    if not keys:
        raise RuntimeError("API_KEYS is not set. See env.template.")
    return keys


API_KEYS = load_api_keys()
app = FastAPI(title="Internal knowledge search")


def current_tenant(x_api_key: Optional[str] = Header(default=None)) -> str:
    if x_api_key:
        for key, tenant in API_KEYS.items():
            if secrets.compare_digest(x_api_key.encode(), key.encode()):
                return tenant
    raise HTTPException(status_code=401, detail="invalid or missing API key")


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a body with tenant_id (or anything else unknown) gets 422
    query: str = Field(min_length=3, max_length=500)
    department: Optional[str] = None
    country: Optional[str] = None
    k: int = Field(default=5, ge=1, le=20)


@app.post("/search")
def search(req: SearchRequest, tenant: str = Depends(current_tenant)):
    filters = {"tenant_id": tenant, "department": req.department, "country": req.country}
    results, timings = search_core.semantic_search(req.query, filters=filters, k=req.k)
    # Defence in depth: the database filter already enforces this; never return another tenant's document.
    results = [r for r in results if r["tenant_id"] == tenant]
    return {"tenant": tenant, "results": results, "timings_ms": timings}
