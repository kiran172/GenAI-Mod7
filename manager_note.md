# SEARCH-101: semantic search, note for the manager

**What I built.** A search that takes a plain question and returns the top 5 documents by meaning. It uses Gemini `gemini-embedding-001` at 768 dimensions for both documents and queries (L2-normalised, cosine), MongoDB `$vectorSearch`, and a FastAPI `POST /search`. The tenant is taken from the `X-API-Key` header on the server. The body rejects unknown fields, so `tenant_id` in a request gets a 422. A wrong or missing key gets a 401. Loading is idempotent (unique `document_id`, upsert, content hash), no language model is used.

**Numbers** (20 questions written before any search was run, `eval_questions.json`, each asked as its own tenant):
- Recall@5 = **0.983** (19 of 20 questions found every relevant document; the right document was ranked first on 20 of 20).
- Latency, end to end: p50 **230 ms**, p95 **305 ms**. The embedding call is about 222 ms of that (97%); the database is about 5.6 ms p50 / 7.3 ms p95. An earlier identical run had a p95 of 1.4 s from a few slow Gemini calls, so expect an occasional slow embedding call.
- Approximate vs exact: identical top 5 at every `numCandidates` from 5 to 200 (overlap 1.0, same Recall@5). I would use `numCandidates` = 100 (20 x limit). At 38 documents this proves nothing about scale; on 5,000 synthetic vectors, 10 candidates gave only 0.73 overlap, 50 gave 0.97 and 100 gave 0.985, which is why I would not go below 100.
- Acceptance criteria 1, 2, 3, 7 pass; 4, 5, 6 are measured above. Second load: 38 documents, 0 embedding calls.

**Where it fails and why.**
1. "How do I take vacation?" as Company A returns HR003, HR001, HR004 (HR002, the India entitlement, is 6th). It misses because the sick-leave document is also about days off. All three top results are leave policies, so the criterion passes, but ranking among near-identical policies is weak.
2. There is no "no answer" signal. Questions the documents cannot answer ("cafeteria menu", "football") still return 5 results with scores of 0.75 to 0.77, against 0.81 to 0.89 for real matches. Users would get confident-looking wrong results.
3. Only 38 documents and 20 questions that I wrote myself: the number is optimistic and has wide error bars.

**Recommendation: ship with conditions.** (a) Run the same evaluation against the real Atlas cluster first, because my numbers come from a local Atlas container, so the database part of the latency will be higher over the network. (b) Add a minimum score cutoff (about 0.80 looks right from this data, tune on more questions) so off-topic questions return nothing. (c) Replace the demo API keys with real credentials from your identity system before any user touches it.
