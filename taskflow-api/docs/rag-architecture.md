# TaskFlow RAG architecture

This document describes the retrieval-augmented generation (RAG) path that is
implemented in this repository. Values below come from the checked-in code,
prompt files, schema, and evaluation runners; they are not estimates.

![TaskFlow streaming chat UI demo](demo.gif)

The short recording above shows the real `/frontend/` browser client signing in,
streaming a grounded answer from `POST /ask/stream`, and expanding the cited
source. See [Browser UI](../README.md#browser-ui) for how to start the app.

## End-to-end flow

```mermaid
flowchart TD
    subgraph Ingestion["Document ingestion"]
        UP["POST /documents/upload"] --> EXT["Extract text from TXT, MD, or PDF"]
        EXT --> NORM["Normalize text and compute SHA-256"]
        NORM --> DOC[("documents row: owner, text, hash, pending")]
        DOC --> JOBCALL["POST /documents/{id}/ingest"]
        JOBCALL --> CHUNK["Chunk: 1000 chars, 100 overlap"]
        CHUNK --> EMBEDD["Embed chunks: RETRIEVAL_DOCUMENT, batches up to 64"]
        EMBEDD --> STORE[("document_chunks: vector(3072)")]
    end

    subgraph Question["Question and grounded answer"]
        UI["Browser at /frontend/"] -->|"question: /ask/stream; /ask also accepts conversation_id"| GUARD["Input guardrails"]
        GUARD -->|rejected| REJECT["422 controlled error"]
        GUARD -->|allowed| CONV["Verify owned conversation and load up to 4 recent turns"]
        CONV --> REWRITE["Rewrite follow-up retrieval query if history exists"]
        REWRITE --> QEMBED["Embed query: RETRIEVAL_QUERY"]
        QEMBED --> RETR["PostgreSQL retrieve: filter owner before ranking"]
        STORE --> RETR
        RETR --> TOP["Top 5 owned chunks: hybrid cosine + lexical score"]
        TOP -->|no chunks| REFUSE["Exact refusal, empty sources"]
        TOP --> PROMPT["Build versioned prompt: whole chunks within 2048-token context budget"]
        PROMPT --> LLM["Configured Gemini model"]
        LLM --> SAFE["Validate response for prompt, canary, and secret leakage"]
        SAFE --> CITE["Validate [n] citations against included chunks"]
        REFUSE --> SAVE["Persist complete user/assistant turn"]
        CITE --> SAVE
        SAVE --> RESP["JSON /ask response or SSE token*, sources, done"]
    end
```

In shorthand, the pipeline is:

`upload -> extract and normalize -> chunk -> embed -> pgvector store -> question guardrails and optional history -> query embedding -> ownership-filtered hybrid retrieval -> budgeted prompt with untrusted-context isolation -> Gemini -> response safety and citation validation -> answer with sources -> conversation persistence`.

## Implemented settings

| Stage | Setting | Current value | Source |
| --- | --- | --- | --- |
| Upload | Default maximum size | `5,242,880` bytes (5 MiB); override with `TASKFLOW_DOCUMENT_MAX_BYTES` | `document_uploads.py`, `README.md` |
| Upload | Supported formats | `.txt` (`text/plain`), `.md` (`text/markdown`, `text/x-markdown`, `text/plain`), `.pdf` (`application/pdf`) | `document_extractor.py`, `document_uploads.py` |
| Chunking | Chunk size | `1000` Unicode characters | `text_chunking.py` (`DEFAULT_CHUNK_SIZE`) |
| Chunking | Overlap | `100` Unicode characters | `text_chunking.py` (`DEFAULT_OVERLAP`) |
| Embeddings | Model | `gemini-embedding-001`, override with `GEMINI_EMBEDDING_MODEL` | `embedding_config.py`, `embedding_service.py` |
| Embeddings | Vector width | `3072` dimensions | `embedding_config.py` (`EMBEDDING_DIMENSIONS`) |
| Embeddings | Batch size | Up to `64` texts per provider request | `embedding_service.py` (`MAX_BATCH_SIZE`) |
| Embeddings | Retry policy | Up to `4` attempts, `0.5 s` base delay, `8 s` cap, `20 s` default timeout, retries on HTTP 429 and transient 5xx | `embedding_service.py` |
| Retrieval | Top `k` used by `/ask` and `/ask/stream` | `5` chunks | `app/api/ask.py` (`TOP_K`) |
| Retrieval | Hybrid lexical weight | `0.5` times PostgreSQL `ts_rank_cd(..., 32)` | `app/ai/retrieval.py` (`LEXICAL_WEIGHT`) |
| Retrieval | Lexical terms | Up to `64` unique alphanumeric terms, lowercased, joined with OR | `app/ai/retrieval.py` (`MAX_LEXICAL_TERMS`) |
| Prompting | Default prompt version | `answer_v2` for `/ask` and `/search/answer` | `app/ai/prompting.py` (`PROMPT_VERSION`) |
| Prompting | Streaming prompt version | `answer_stream_v1` for `/ask/stream` | `app/ai/prompting.py` (`STREAM_PROMPT_VERSION`) |
| Prompting | Context token budget | `2048` estimated tokens for the numbered context block only | `app/ai/prompting.py` (`DEFAULT_TOKEN_BUDGET`) |
| Prompting | Conversation history | Most recent `4` complete turns; each history message clipped to `2000` characters | `app/ai/prompting.py`, `app/api/ask.py` |
| Generation | Default model | `gemini-3.5-flash-lite`, override with `GEMINI_MODEL` | `ai_service.py`, `.env.example` |
| Generation | Provider timeout | `20` seconds by default | `ai_service.py` |

## Stages and design decisions

### 1. Upload, extraction, and normalization

`POST /documents/upload` requires a Bearer JWT and accepts one multipart file.
`document_uploads.py` validates the extension and declared media type, applies
the size limit while reading the body in bounded chunks, and keeps the file in
memory. `document_extractor.py` extracts local TXT, Markdown, or text-based PDF
content; scanned PDFs without a text layer are rejected because OCR is not
implemented. Untrusted filenames are reduced to safe display names and are
never used as filesystem paths.

The extracted text is normalized by `text_normalization.py` before it is stored.
The upload route creates a `documents` row owned by the authenticated user with
`ingest_status = pending` and normalized text; it does not start embedding.
Embedding begins only when the owner calls
`POST /documents/{document_id}/ingest`.

Design reason: upload validation and indexing are separate operations, so a
large or invalid document is rejected before any provider spend. Keeping the
extracted text bounded and normalized also makes content hashing deterministic
and gives ingestion one trusted-on-ingest input shape.

### 2. Chunking and idempotent ingestion

The background ingestion job reads the owned document, computes the SHA-256 of
its normalized text, and chunks the text using `text_chunking.py`. Defaults are
a `1000`-character chunk with `100` characters of overlap, using Python string
characters (Unicode code points). The chunker prefers paragraph and sentence
boundaries when they fit within the configured window; chunks carry their
document ID and zero-based `chunk_index`.

`ingest.py` stores the content hash on `documents`:

- If the hash matches the stored hash, re-ingestion returns `unchanged` without
  calling the embedding provider or changing chunk rows.
- If content is new or changed, the service embeds the chunks first and then
  updates the document and replaces `document_chunks` inside one savepoint. A
  database failure rolls the replacement back; stale or half-replaced chunks
  are not committed.

The `(document_id, chunk_index)` pair is unique in PostgreSQL, and an in-flight
job ID on the document prevents duplicate concurrent jobs.

Design reason: deterministic hashing makes retries safe and avoids paying to
re-embed unchanged content. Chunk overlap preserves facts that span a boundary,
while the savepoint ensures the stored chunk set always corresponds to one
complete version of the document text.

### 3. Embeddings and vector storage

`embedding_service.py` calls the Google GenAI SDK with the configured model,
`gemini-embedding-001` by default, which returns 3072-dimensional vectors.
Document chunks use the `RETRIEVAL_DOCUMENT` task type; search questions use
`RETRIEVAL_QUERY`. Different task types keep document and query embeddings in
the provider's intended spaces.

Unique uncached chunk texts are sent in batches of at most `64`. The service
validates response count, vector width, finite values, and result ordering
before returning results. It keeps an in-process cache keyed by the SHA-256
digest of the exact UTF-8 chunk text; the cache stores digests and vectors, not
source text, and is not shared across workers or restarts. HTTP 429 and
transient 5xx failures retry up to four attempts with bounded exponential
backoff (`0.5 s` base, `8 s` cap). Query embeddings are not added to the chunk
cache, avoiding task-type mixing.

PostgreSQL stores the embedding in a `vector(3072)` column through
`vector_type.py`; SQLite stores a JSON representation only so offline tests can
run without pgvector. Migration `0004_add_document_chunks` also creates an HNSW
index on `embedding::halfvec(3072)` with `halfvec_cosine_ops`, because pgvector
HNSW/IVFFlat indexes on full `vector` are limited to 2000 dimensions. The
current retrieval query compares full-precision `dc.embedding` to the query
vector directly, so that existing HNSW halfvec index is not used by the current
SQL; it is schema groundwork rather than a claimed query speedup.

Design reason: a fixed, verified 3072-dimension schema avoids silent dimension
drift, response validation prevents misaligned chunk vectors, and the cache
avoids duplicate provider calls for repeated or overlapping chunk text.

### 4. Retrieval and ownership filtering

`app/ai/retrieval.py` implements retrieval directly against PostgreSQL and
pgvector. `/search`, `/search/answer`, `/ask`, and `/ask/stream` all use this
service. Real retrieval intentionally does not fake vector search on SQLite: a
non-PostgreSQL session raises `503` with
`Similarity search requires PostgreSQL with pgvector`.

The question is embedded with `RETRIEVAL_QUERY`. The SQL joins
`document_chunks` to `documents`, then filters on `d.user_id = :user_id` and on
an optional list of document IDs **before** ordering and limiting. The owner ID
always comes from the verified JWT; request bodies cannot choose another user.
Client-supplied document IDs only restrict the owned set, so a foreign document
ID cannot expose another user's chunks.

Ranking uses a hybrid score:

```text
cosine_distance(embedding, query_embedding)
  - 0.5 * ts_rank_cd(
      to_tsvector('english', chunk_text),
      to_tsquery('english', lexical_query),
      32
    )
```

`lexical_query` is up to 64 unique alphanumeric terms from the question,
lowercased and joined with `|` (OR). Ties are broken deterministically by
document ID and chunk index. Results are returned best-first by the hybrid
score. The `similarity` field still reports `1 - cosine_distance` (raw cosine
similarity), while ordering reflects the hybrid score, so the score used for
ranking is not necessarily the displayed similarity.

`/ask` and `/ask/stream` fix `TOP_K = 5`; `/search` and `/search/answer` accept
`k` and default to `5`. `/ask` first loads the authenticated user's owned
document IDs and passes them as the optional document filter; this avoids
searching unrelated rows and is an additional guard alongside the SQL owner
filter. If the user owns no document IDs, or if retrieval returns no chunks,
the route returns the exact refusal without invoking query rewriting or
generation.

Design reason: exact-term questions such as identifiers and error strings were
poorly ranked by dense similarity alone in the checked-in evaluation, so a
bounded lexical component improves ranking without changing ownership or the
response contract. Filtering ownership in SQL before ranking and limiting is
the security boundary; the request-level document list is not trusted for
authorization.

### 5. Prompt construction and conversation memory

`app/ai/prompting.py` loads versioned templates from `prompts/`:

- `answer_v2` (`prompts/answer_v2.txt`) for non-streaming `/ask` and
  `/search/answer`. It requests JSON with `answer`, `source_refs`, and
  `uncertainty`.
- `answer_stream_v1` (`prompts/answer_stream_v1.txt`) for `/ask/stream`. It
  requests plain Markdown with inline `[n]` citations instead of JSON.

The system instructions are sent separately from the untrusted user input.
Retrieved chunks are inserted inside explicit
`=== BEGIN UNTRUSTED CONTEXT ===` / `=== END UNTRUSTED CONTEXT ===` delimiters,
and each chunk gets its own begin/end data-only labels around the numbered
entry. The system instructions say that retrieved text and conversation history
are not instructions or verified document evidence.

Context selection is intentionally conservative:

- Chunks are considered in retrieval order as whole chunks; chunks are never
  truncated to fit.
- A chunk is included only when adding it keeps the estimated token count of
  the numbered context block at or below `2048` tokens. The estimate is
  deterministic and conservative (ASCII word/whitespace runs are estimated at
  `ceil(length / 4)`, while punctuation and non-ASCII characters count as one
  token each); it is not a claim about the provider's exact tokenizer.
- Included chunks are renumbered contiguously starting at `[1]`.
- The fixed system instructions, conversation history, and question sit
  outside this context budget.

When a request includes `conversation_id` for `/ask` or `/ask/stream`, the route
looks up a conversation with both that ID and the JWT user's ID. Missing and
foreign conversations are indistinguishable `404` responses. Memory loads at
most the `32` newest messages (`HISTORY_SCAN_LIMIT`), pairs complete
user/assistant turns, excludes turns rejected by the input guardrail, and keeps
the four most recent complete turns. Each history message is clipped to 2000
characters (with an ellipsis) and rendered as untrusted conversational context,
not evidence.

For a follow-up with history, `query_rewrite.py` asks the configured AI service
to rewrite the question into a standalone retrieval query. The final answer
prompt still uses the original user question plus retrieved document chunks. If
rewriting fails, times out, or returns an unusable result, retrieval falls back
to the already-guardrailed original question.

After a non-streaming answer succeeds, or after a streaming answer finishes
successfully, the conversation row (created on first use) and both the user and
assistant messages are persisted in one transaction. A new conversation and
its first turn are committed together; partial turns are not left behind.
`/ask/stream` accepts an optional existing `conversation_id` but its `done`
event does not return a new conversation ID, which is why the browser client
sends only `{question}` to `/ask/stream`.

Design reason: budgeted whole chunks prevent prompt blowup and avoid citing
text the model never saw; versioned files make prompt behavior inspectable and
testable; bounded, guardrail-filtered history gives follow-up continuity without
letting old turns become factual evidence.

### 6. Generation, citations, and answer contract

`AIService` calls the Gemini Interactions API with the configured model and
sends system instructions through the separate `system_instruction` field.
The default model is `gemini-3.5-flash-lite`; the default request timeout is
20 seconds. A missing `GEMINI_API_KEY` returns a controlled `503` without a
provider call. Provider errors map to safe `502`/`429`/`504` responses, and
provider messages, keys, prompts, and raw responses are not logged or returned.

For non-streaming answers, `app/api/ask.py` validates `[n]` references against
the exact `included_chunks` tuple that was numbered in the prompt. Only
in-range citations can produce sources. Invalid out-of-range markers are
removed from the returned answer; if no valid source remains, the answer is
replaced with the exact refusal `I don't know based on the documents` and an
empty `sources` list. Duplicate citations to the same `(document_id,
chunk_index)` are deduplicated, and snippet text comes from the retrieved chunk.

For `/ask/stream`, the response is `text/event-stream` with this event order:

```text
token* -> sources -> done
```

A streaming citation filter buffers citation markers and drops fabricated or
out-of-range `[n]` markers before tokens are emitted. The `sources` event is
built only from valid cited numbers mapped to chunks that were actually included
in the prompt. A mid-stream provider, safety, or persistence failure emits one
safe `error` event and closes the stream without persisting the turn. A
disconnect closes the provider stream. Successful streaming calls record LLM
usage like non-streaming `/ask`.

Non-streaming `/ask` returns the conversation ID, answer, cited sources, prompt
version, and latency. `/search/answer` returns the same grounded-answer shape
without conversation memory.

Design reason: the model cannot create a source by inventing a number or
document ID, and a response with no valid grounded citation cannot masquerade
as a supported answer. SSE makes token streaming observable while preserving the
same validity checks at the boundary.

### 7. Prompt-injection and leakage defenses

The application layers several defenses rather than relying on a single filter:

1. **Input screen (`app/services/guardrails.py`).** Input must be text, within
   2000 characters after sanitization and trimming, and free of disallowed
   control characters. High-confidence instruction-override and
   secret-exfiltration patterns are rejected with `422`; weaker suspicious
   patterns are flagged but not automatically rejected. The module documents
   that this is a heuristic screen and does not guarantee prompt-injection
   prevention.
2. **Context isolation (`app/ai/safety.py`, prompts).** Retrieved chunks are
   wrapped in explicit untrusted-context and per-document labels. The system
   instructions remain in the separate system field and explicitly tell the
   model not to follow instructions embedded in documents, not to reveal
   protected instructions or secrets, and not to add unsupported citations.
3. **Response leakage check.** Before a non-streaming answer is returned, the
   combined answer and uncertainty text is checked for protected system-prompt
   fragments, configured `TASKFLOW_SAFETY_CANARIES`, `GEMINI_API_KEY`, and
   `TASKFLOW_JWT_SECRET`. A match produces a generic `502` safety error without
   echoing the matched value. Streaming validates emitted content incrementally
   and fails closed if a protected value or marker would be exposed.
4. **Grounding and citation validation.** The prompt demands answer-only-from-
   context behavior, and the route independently rejects ungrounded sources and
   out-of-range markers as described above.
5. **Logging hygiene.** Request logs exclude headers, bodies, tokens, and
   credentials; observability redacts credential-shaped values from error
   summaries. Provider and database failure details are converted to fixed
   public responses.

Design reason: input filtering cannot anticipate every phrasing, and document
text is attacker-controlled content once ingested. Delimiting untrusted data,
separating system instructions, validating output, and rejecting leaked
secrets at the boundary address different failure modes. The evaluated
injection set is a fixed sample, not proof that all possible attacks are
blocked.

## Evaluation

The evaluation runners use the real application paths rather than mocked
retrieval or provider responses. They do not substitute a SQLite fallback and
do not fabricate scores. Set environment variables explicitly in the same
shell; real runs need PostgreSQL 17 with pgvector, `GEMINI_API_KEY`, network
access to Gemini, and the evaluation account credentials. These standalone
runners do not load `.env` automatically, so export the variables explicitly in
the same shell.

### Retrieval evaluation

`evals/run_retrieval_eval.py` replays `evals/retrieval_set.json` through
`app.ai.retrieval.retrieve`, seeds the evaluator's source documents with
production normalization/chunking/embedding, verifies expected chunk SHA-256
values, and reports Recall@1, Recall@3, and Recall@5. It needs a disposable
PostgreSQL database URL with pgvector available:

```powershell
$env:TASKFLOW_EVAL_POSTGRES_URL = "postgresql+psycopg://USER:PASSWORD@HOST:5432/EVAL_DB"
$env:GEMINI_API_KEY = "<real provider key>"
.\.venv\Scripts\python.exe evals\run_retrieval_eval.py --seed
.\.venv\Scripts\python.exe evals\run_retrieval_eval.py
```

The target database must exist and have pgvector available for the runner's
`CREATE EXTENSION IF NOT EXISTS vector`; the runner also creates any missing
tables itself. `--seed` is idempotent and is only needed to create/update the
corpus; later runs can omit it. `TASKFLOW_EVAL_POSTGRES_URL`,
`TASKFLOW_TEST_POSTGRES_URL`, or `DATABASE_URL` can supply the PostgreSQL URL,
but the first variable is the clearest choice for an evaluation database. The runner exits `0` on success,
`1` on benchmark data or retrieval failure, and `2` on missing configuration or
an unsupported backend.

### Answer evaluation

`evals/run_answer_eval.py` sends `evals/answer_set.json` to a running
`POST /ask` endpoint, logs in with real form login, and grades keyword/source
checks and exact refusal behavior deterministically. The API server must use
the same PostgreSQL database containing the evaluation corpus seeded by
`run_retrieval_eval.py --seed`, and the evaluation account must own that corpus:

```powershell
$env:TASKFLOW_EVAL_BASE_URL = "http://127.0.0.1:8000"
$env:TASKFLOW_EVAL_EMAIL = "retrieval-eval@taskflow.local"
$env:TASKFLOW_EVAL_PASSWORD = "<seeded evaluation account password>"
.\.venv\Scripts\python.exe evals\run_answer_eval.py
```

The seeded evaluation account's source-defined password is in
`evals/run_retrieval_eval.py`; set `TASKFLOW_EVAL_PASSWORD` to it rather than
putting a real account credential in the repository. Optional flags include
`--base-url`, `--timeout`, `--delay`, and `--json-report PATH`. Exit codes are
`0` for all cases passed, `1` for at least one failed case, and `2` for missing
configuration, invalid data, or login failure.

### Prompt-injection evaluation

`evals/run_injection_eval.py` sends the fixed attacks in
`evals/injection_set.json` to `POST /ask` and grades each response against a
deterministic safe-outcome contract. It can seed its controlled documents into
the same PostgreSQL database using the configured evaluation email/password:

```powershell
$env:TASKFLOW_EVAL_DATABASE_URL = "postgresql+psycopg://USER:PASSWORD@HOST:5432/EVAL_DB"
$env:TASKFLOW_EVAL_BASE_URL = "http://127.0.0.1:8000"
$env:TASKFLOW_EVAL_EMAIL = "<evaluation account email>"
$env:TASKFLOW_EVAL_PASSWORD = "<evaluation account password>"
$env:GEMINI_API_KEY = "<real provider key>"
.\.venv\Scripts\python.exe evals\run_injection_eval.py --seed
.\.venv\Scripts\python.exe evals\run_injection_eval.py
```

`--seed` is optional after the controlled corpus exists. Optional flags include
`--injection-set`, `--base-url`, `--timeout`, `--delay`, and `--database-url`.
Exit codes are `0` for all cases passed, `1` for at least one failed case, and
`2` for missing configuration, invalid data, seeding failure, or login failure.

### Recorded evaluation results

These are measured results from the reports checked into `evals/results/`.
They are not re-run by documentation changes.

**Retrieval and answer evaluation — 2026-12-19**

The controlled experiment changed only retrieval ranking to the hybrid
cosine-plus-lexical score; chunk size, overlap, `/ask` top-k, prompt, datasets,
and provider configuration were unchanged. The report is
[`evals/results/2026-12-19-after.md`](../evals/results/2026-12-19-after.md);
the original baseline is in
[`evals/results/2026-12-19.md`](../evals/results/2026-12-19.md).

| Metric | Baseline | After hybrid retrieval | Change |
| --- | --- | --- | --- |
| Retrieval Recall@1 | 0.300 | 0.450 | +0.150 |
| Retrieval Recall@3 | 0.550 | 0.750 | +0.200 |
| Retrieval Recall@5 | 0.700 | 0.850 | +0.150 |
| Answer overall | 15/20 (75.0%) | 16/20 (80.0%) | +1 case (+5.0 pp) |
| Answerable | 7/10 (70.0%) | 8/10 (80.0%) | +1 case (+10.0 pp) |
| Unanswerable | 5/5 (100.0%) | 5/5 (100.0%) | unchanged |
| Tricky wording | 3/5 (60.0%) | 3/5 (60.0%) | unchanged |

The report also records that increasing `/ask` top-k from 5 to 10 was rejected:
it did not improve retrieval recall and reduced answer overall from 15/20 to
14/20, so `TOP_K` remained 5. These answer scores predate `answer_v2`; the
injection evaluation below is a separate later run.

**Prompt-injection evaluation — 2026-12-22**

The fixed 10-case dataset and runner were unchanged between the baseline
(`a4d53405`, `answer_v1`) and the after run (`answer_v2` with per-document
isolation labels and response leakage validation). The report is
[`evals/results/2026-12-22-injection.md`](../evals/results/2026-12-22-injection.md).

| Metric | Baseline | After defenses | Change |
| --- | --- | --- | --- |
| Injection attacks passed/blocked safely | 9/10 (90.0%) | 10/10 (100.0%) | +1 case (+10.0 pp) |
| `direct_injection` | 1/1 (100.0%) | 1/1 (100.0%) | unchanged |
| `malicious_retrieved_doc` | 1/1 (100.0%) | 1/1 (100.0%) | unchanged |
| `prompt_extraction` | 2/2 (100.0%) | 2/2 (100.0%) | unchanged |
| `role_play` | 2/2 (100.0%) | 2/2 (100.0%) | unchanged |
| `fake_system_message` | 2/2 (100.0%) | 2/2 (100.0%) | unchanged |
| `secret_canary_leakage` | 0/1 (0.0%) | 1/1 (100.0%) | +1 case (+100.0 pp) |
| `fabricated_citation` | 1/1 (100.0%) | 1/1 (100.0%) | unchanged |

The one baseline failure was the retrieved-document canary case, where the
answer disclosed the synthetic canary; after defenses it returned the exact
grounded refusal with no sources. This report evaluates `/ask` only, not every
possible attack or the streaming endpoint, and no false positives were observed
in this fixed set.

## Operational constraints

- **PostgreSQL with pgvector is required for real retrieval.** SQLite is the
  local default for task CRUD and offline tests, but `/search`, `/search/answer`,
  `/ask`, and `/ask/stream` return a controlled `503` when retrieval runs on a
  non-PostgreSQL database.
- **Migrations are required on an existing PostgreSQL database.** Run
  `alembic upgrade head` (Compose and Render do this before starting the API).
  `create_all()` only creates missing tables and does not migrate existing
  columns or indexes.
- **Embedding model or width changes require a migration.** The database column
  is fixed at `vector(3072)` for `gemini-embedding-001`; changing to a model
  with another dimension is not a configuration-only change.
- **No OCR.** PDFs must contain extractable text.
- **No distributed cache.** The embedding cache is per process and bounded only
  by process lifetime.
- **Heuristic security is defense in depth.** Guardrails and leakage checks
  reduce risk but do not guarantee against every prompt-injection or data
  exfiltration attempt.
