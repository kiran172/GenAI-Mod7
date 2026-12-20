"""Checks every acceptance criterion and measures Recall@5, latency and ANN vs exact search.

Usage:  python evaluate.py [--scale-demo]
Writes results.json and prints a summary. Needs the same .env as load.py and api.py.
"""
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import search_core as sc

HERE = Path(__file__).resolve().parent
REPS_EMBED = 3     # end-to-end runs per question (each makes a real embedding call)
REPS_DB = 20       # database-only runs per question (cached query vector)
SWEEP = [5, 10, 20, 50, 100, 200]
VACATION_A = {"HR001", "HR002", "HR003"}                      # company A annual leave / PTO documents
LEAVE_POLICIES = VACATION_A | {"HR004", "HR006"}               # any company A leave policy


def pct(values, p):
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    return round(statistics.quantiles(values, n=100, method="inclusive")[p - 1], 1)


def recall_at_k(retrieved, relevant, k=5):
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)


def filters_for(q):
    return {"tenant_id": q["tenant"], **q.get("filters", {})}


def run_load():
    out = subprocess.run([sys.executable, str(HERE / "load.py")], capture_output=True, text=True, cwd=HERE)
    if out.returncode:
        raise RuntimeError(out.stderr)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main(scale_demo=False):
    R = {"embedding_model": sc.EMBED_MODEL, "embedding_dim": sc.EMBED_DIM,
         "num_candidates_default": sc.DEFAULT_NUM_CANDIDATES}
    questions = json.loads((HERE / "eval_questions.json").read_text())["questions"]

    # AC3: load twice in separate processes; the second must embed nothing and leave 38 documents.
    R["load_run_1"] = run_load()
    R["load_run_2"] = run_load()
    R["AC3_pass"] = R["load_run_2"]["documents_in_collection"] == 38 and R["load_run_2"]["embedding_api_calls"] == 0

    # Query vectors: embed each question once and reuse for database-only measurements.
    qvec = {q["id"]: v for q, v in zip(questions, sc.embed([q["query"] for q in questions], "RETRIEVAL_QUERY"))}

    # Recall@5 (ANN at the default setting, and exact).
    rows = []
    for q in questions:
        ann, _ = sc.semantic_search(q["query"], filters_for(q), query_vector=qvec[q["id"]])
        ex, _ = sc.semantic_search(q["query"], filters_for(q), exact=True, query_vector=qvec[q["id"]])
        ids, ids_ex = [r["document_id"] for r in ann], [r["document_id"] for r in ex]
        rows.append({"id": q["id"], "tenant": q["tenant"], "query": q["query"], "filters": q.get("filters"),
                     "relevant": q["relevant_ids"], "top5": ids, "scores": [r["score"] for r in ann],
                     "recall@5": round(recall_at_k(ids, q["relevant_ids"]), 3),
                     "recall@5_exact": round(recall_at_k(ids_ex, q["relevant_ids"]), 3),
                     "first_relevant_rank": next((i + 1 for i, d in enumerate(ids) if d in q["relevant_ids"]), None)})
    R["per_question"] = rows
    R["recall@5_mean"] = round(statistics.mean(r["recall@5"] for r in rows), 3)
    R["recall@5_mean_exact"] = round(statistics.mean(r["recall@5_exact"] for r in rows), 3)
    R["hit@1_rate"] = round(sum(r["first_relevant_rank"] == 1 for r in rows) / len(rows), 3)
    R["questions_with_full_recall"] = sum(r["recall@5"] == 1 for r in rows)

    # AC1: vacation question, as company A and with no tenant filter (as in the starter notebook).
    a_res, _ = sc.semantic_search("How do I take vacation?", {"tenant_id": "company_A"})
    any_res, _ = sc.semantic_search("How do I take vacation?")
    R["AC1"] = {"top3_company_A": [r["document_id"] for r in a_res[:3]],
                "top3_no_tenant_filter": [r["document_id"] for r in any_res[:3]]}
    top3 = R["AC1"]["top3_company_A"]
    # Strict reading: at least two of the three vacation documents in the top 3, and nothing that is not a leave policy.
    R["AC1_pass"] = len(VACATION_A & set(top3)) >= 2 and all(d in LEAVE_POLICIES for d in top3)

    # Not in the Recall set: questions the documents cannot answer, to see what the search does with them.
    R["no_answer_probes"] = []
    for text in ["What is on the cafeteria menu today?", "Who won the football match last night?"]:
        res, _ = sc.semantic_search(text, {"tenant_id": "company_A"})
        R["no_answer_probes"].append({"query": text, "top": [(r["document_id"], r["score"]) for r in res[:3]]})

    # AC5: latency. End-to-end (real embedding call each time), split into embedding and database parts.
    emb, db, total = [], [], []
    for _ in range(REPS_EMBED):
        for q in questions:
            _, t = sc.semantic_search(q["query"], filters_for(q))
            emb.append(t["embed_ms"]); db.append(t["search_ms"]); total.append(t["embed_ms"] + t["search_ms"])
    db_only = []
    for _ in range(REPS_DB):
        for q in questions:
            _, t = sc.semantic_search(q["query"], filters_for(q), query_vector=qvec[q["id"]])
            db_only.append(t["search_ms"])
    R["latency_ms"] = {
        "end_to_end": {"n": len(total), "p50": pct(total, 50), "p95": pct(total, 95)},
        "embedding_call": {"n": len(emb), "p50": pct(emb, 50), "p95": pct(emb, 95)},
        "database": {"n": len(db_only), "p50": pct(db_only, 50), "p95": pct(db_only, 95)},
        "embedding_share_of_p50_pct": round(100 * pct(emb, 50) / pct(total, 50), 1)}

    # AC6: ANN (numCandidates sweep) vs exact on the same questions.
    sweep = []
    exact_lists = {q["id"]: [r["document_id"] for r in sc.semantic_search(
        q["query"], filters_for(q), exact=True, query_vector=qvec[q["id"]])[0]] for q in questions}
    exact_ms = []
    for q in questions:
        for _ in range(5):
            exact_ms.append(sc.semantic_search(q["query"], filters_for(q), exact=True, query_vector=qvec[q["id"]])[1]["search_ms"])
    for nc in SWEEP:
        ov, rc, ms = [], [], []
        for q in questions:
            ids = [r["document_id"] for r in sc.semantic_search(q["query"], filters_for(q), num_candidates=nc,
                                                                 query_vector=qvec[q["id"]])[0]]
            ex = exact_lists[q["id"]]
            ov.append(len(set(ids) & set(ex)) / max(len(ex), 1))
            rc.append(recall_at_k(ids, q["relevant_ids"]))
            for _ in range(5):
                ms.append(sc.semantic_search(q["query"], filters_for(q), num_candidates=nc,
                                             query_vector=qvec[q["id"]])[1]["search_ms"])
        sweep.append({"numCandidates": nc, "overlap@5_with_exact": round(statistics.mean(ov), 3),
                      "recall@5": round(statistics.mean(rc), 3), "db_p50_ms": pct(ms, 50)})
    R["ann_vs_exact"] = {"sweep": sweep, "exact_db_p50_ms": pct(exact_ms, 50),
                         "exact_recall@5": R["recall@5_mean_exact"]}

    # AC2 and AC7 through the real API.
    from fastapi.testclient import TestClient
    import api
    client = TestClient(api.app)
    key_a = next(k for k, t in api.API_KEYS.items() if t == "company_A")
    key_b = next(k for k, t in api.API_KEYS.items() if t == "company_B")
    probes = [q["query"] for q in questions] + ["What is the dress code?", "How are databases backed up?",
                                                "What is the code of conduct?", "How do I install software?"]
    b_docs, a_leak = set(), []
    for text in probes:
        r = client.post("/search", headers={"X-API-Key": key_b}, json={"query": text})
        r.raise_for_status()
        for d in r.json()["results"]:
            b_docs.add(d["document_id"])
            if d["tenant_id"] != "company_B":
                a_leak.append(d["document_id"])
    spoof = client.post("/search", headers={"X-API-Key": key_b},
                        json={"query": "How do I take vacation?", "tenant_id": "company_A"})
    spoof_filters = client.post("/search", headers={"X-API-Key": key_b},
                                json={"query": "How do I take vacation?", "filters": {"tenant_id": "company_A"}})
    a_ok = client.post("/search", headers={"X-API-Key": key_a}, json={"query": "How do I take vacation?"})
    wrong = client.post("/search", headers={"X-API-Key": "wrong-key"}, json={"query": "How do I take vacation?"})
    missing = client.post("/search", json={"query": "How do I take vacation?"})
    country = client.post("/search", headers={"X-API-Key": key_a},
                          json={"query": "How do I take vacation?", "department": "HR", "country": "USA"})
    R["AC2"] = {"company_B_queries": len(probes), "distinct_docs_returned_to_B": sorted(b_docs),
                "company_A_docs_returned_to_B": a_leak,
                "body_with_tenant_id_status": spoof.status_code, "body_with_filters_tenant_status": spoof_filters.status_code}
    R["AC2_pass"] = not a_leak and spoof.status_code == 422 and spoof_filters.status_code == 422
    R["AC7"] = {"wrong_key_status": wrong.status_code, "missing_key_status": missing.status_code,
                "wrong_key_body": wrong.json()}
    R["AC7_pass"] = wrong.status_code == 401 and missing.status_code == 401
    R["api_company_A_vacation"] = [d["document_id"] for d in a_ok.json()["results"]]
    R["api_filter_HR_USA"] = [(d["document_id"], d["country"], d["department"]) for d in country.json()["results"]]

    R["AC4_pass"] = len(questions) >= 8
    if scale_demo:
        R["scale_demo"] = run_scale_demo()

    (HERE / "results.json").write_text(json.dumps(R, indent=2))
    summary = {k: R[k] for k in ("embedding_model", "embedding_dim", "recall@5_mean", "recall@5_mean_exact",
                                 "hit@1_rate", "latency_ms", "AC1_pass", "AC2_pass", "AC3_pass", "AC4_pass", "AC7_pass")}
    summary["ann_vs_exact"] = R["ann_vs_exact"]
    print(json.dumps(summary, indent=2))


def run_scale_demo(n=5000, queries=20, k=10):
    """Synthetic 768-d vectors in a temporary collection (no embedding calls): where ANN and exact diverge."""
    import numpy as np
    from pymongo.operations import SearchIndexModel
    coll = sc.collection().database["ann_scale_demo"]
    for i in list(coll.list_search_indexes()):
        coll.drop_search_index(i["name"])
    coll.drop()
    rng = np.random.default_rng(7)
    centres = rng.normal(size=(50, sc.EMBED_DIM))
    X = centres[rng.integers(0, 50, n)] + 0.8 * rng.normal(size=(n, sc.EMBED_DIM))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    coll.insert_many([{"n": i, "embedding": X[i].round(5).tolist()} for i in range(n)])
    coll.create_search_index(SearchIndexModel(name="scale_index", type="vectorSearch", definition={
        "fields": [{"type": "vector", "path": "embedding", "numDimensions": sc.EMBED_DIM, "similarity": "cosine"}]}))
    while True:
        idx = next((i for i in coll.list_search_indexes() if i["name"] == "scale_index"), None)
        if idx and idx.get("queryable"):
            got = list(coll.aggregate([{"$vectorSearch": {"index": "scale_index", "path": "embedding",
                       "queryVector": X[0].tolist(), "exact": True, "limit": n}}, {"$count": "c"}]))
            if got and got[0]["c"] == n:
                break
        time.sleep(3)
    Q = X[rng.choice(n, queries, replace=False)] + 0.3 * rng.normal(size=(queries, sc.EMBED_DIM))

    def run(qv, exact=False, nc=None):
        stage = {"index": "scale_index", "path": "embedding", "queryVector": qv, "limit": k}
        stage.update({"exact": True} if exact else {"numCandidates": nc})
        t = time.perf_counter()
        ids = [d["_id"] for d in coll.aggregate([{"$vectorSearch": stage}, {"$project": {"_id": 1}}])]
        return ids, (time.perf_counter() - t) * 1000
    rows = []
    for nc in (10, 20, 50, 100, 200):
        ov, ms_a, ms_e = [], [], []
        for q in Q:
            qv = (q / np.linalg.norm(q)).tolist()
            ex, te = run(qv, exact=True)
            an, ta = run(qv, nc=nc)
            ov.append(len(set(ex) & set(an)) / k); ms_a.append(ta); ms_e.append(te)
        rows.append({"numCandidates": nc, f"overlap@{k}_with_exact": round(statistics.mean(ov), 3),
                     "ann_median_ms": round(statistics.median(ms_a), 1), "exact_median_ms": round(statistics.median(ms_e), 1)})
    for i in list(coll.list_search_indexes()):
        coll.drop_search_index(i["name"])
    coll.drop()
    return {"vectors": n, "queries": queries, "k": k, "rows": rows}


if __name__ == "__main__":
    main(scale_demo="--scale-demo" in sys.argv)
