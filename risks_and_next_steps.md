# Risks and next steps

| Risk | What I would do |
|---|---|
| Evaluation is small (20 questions, 38 docs) and written by one person | Collect 100+ real helpdesk questions, have someone else label them, track Recall@5 per department |
| No "no answer" behaviour: off-topic queries return weak matches | Add a score cutoff; log queries that return nothing to find missing documents |
| Embedding call is 97% of latency and a single point of failure (slow outliers, 429s) | Cache embeddings of frequent queries; timeout and retry; monitor p95 and error rate |
| Near-duplicate policies rank in the wrong order (HR002 vs HR003 vs HR004) | Try a re-ranker, or add country as a default filter from the user's profile |
| API keys are static strings in an env var | Use signed tokens or the identity provider; rotate keys; keep tenant lookup server-side |
| Tenant isolation rests on one filter in one code path | Keep the response check, add a test in CI that B never sees A; consider a collection per tenant if the contract needs it |
| Changing the embedding model or dimension silently breaks results | Content hash includes model and dimension; migrate by re-embedding into a new collection, evaluating, then switching |
| Documents change or are deleted | Loader does not remove documents deleted from the source yet; add a delete pass and a schedule |
| ANN settings tuned on 38 documents | Re-run the numCandidates sweep when the corpus reaches thousands of documents |
