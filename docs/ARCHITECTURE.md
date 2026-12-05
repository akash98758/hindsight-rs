# Architecture

This document describes how `hindsight-rs` stores, retrieves, and consolidates
memory. It is a map of the implementation, not a specification of a stable ABI.

## Crate layout

| Crate | Role |
|---|---|
| `hindsight-core` | Storage, providers, retrieval, consolidation, reflection, REST, MCP |
| `hindsight-cli` | The `hindsight-rs` binary; a thin wrapper over the core engine |

The CLI, REST server, and MCP server all construct the same `HindsightEngine`
over the same SQLite file. There is no separate daemon.

## Data model

SQLite is opened in WAL mode with foreign keys enabled and
`synchronous = NORMAL`. The schema is versioned with `PRAGMA user_version` and a
numbered migration list; every migration is applied inside a transaction.

| Table | Purpose |
|---|---|
| `banks` | Isolated memory containers: id, name, mission, CARA disposition |
| `memories` | Facts, experiences, and observations (content, context, timestamps, tags, confidence, embedding, document id, embedder provenance) |
| `memories_fts` | FTS5 external-content index over `content` and `context` (`porter unicode61`) |
| `entities` | Canonicalized entity nodes, unique per `(bank_id, canonical_name)` |
| `memory_entities` | Many-to-many membership between memories and entities |
| `entity_links` | Typed, weighted graph edges; unique per `(bank_id, source, target, relation)` |
| `mental_models` | Standing `summary` / `decision` / `directive` models per bank |

Memory kinds are `world` (objective fact), `experience` (first-person record),
and `observation` (consolidated belief). A memory may carry a `document_id` so
re-ingesting the same document can replace its previous facts.

`memories.effective_at` is a persisted
`COALESCE(occurred_end, occurred_start, mentioned_at)` used by the temporal arm,
indexed by `(bank_id, effective_at)`.

## Write path

`retain_batch` runs in a single transaction and, for each item:

1. Splits content into candidate facts with the configured `LlmProvider`
   (heuristic rules offline, or an OpenAI-compatible model).
2. Classifies each fact as `world` or `experience`.
3. Skips exact-content duplicates within the bank.
4. If a `document_id` is supplied, replaces that document's previous facts.
5. Extracts entities, upserts entity nodes, and de-duplicates graph edges.
6. Embeds the content with the configured `Embedder` and records the embedder
   name and dimensions.
7. Inserts the row; the FTS5 trigger indexes it.

The per-bank vector cache is invalidated on write and rebuilt lazily on the next
semantic search.

## Consolidation

`consolidate` pages through unconsolidated facts in `(mentioned_at, id)` order,
200 facts per page, using a keyset cursor. Related facts are grouped by
topic/entity and synthesized into an `observation`:

- Existing observations are **refined in place**: `proof_count` grows, evidence
  quotes are merged, and no near-duplicate observation is created.
- Only facts actually consumed by a page are marked consolidated; the rest are
  deferred to a later run.
- `retain --auto-consolidate` consolidates on write, and
  `consolidate --watch` polls on an interval.

## Retrieval pipeline

Recall executes four independent arms, then fuses them.

| Arm | Signal | Notes |
|---|---|---|
| Semantic | Cosine similarity over packed embeddings | Offline 384-d feature hashing or OpenAI embeddings; scores below `SEMANTIC_FLOOR = 0.02` are dropped |
| Keyword | BM25 over FTS5 | `porter unicode61` tokenizer |
| Graph | Entity-graph spreading activation | Seeded by query entities, multi-hop, bounded seed count |
| Temporal | Time window + recency decay | Explicit windows filter; otherwise recent memories score higher |

Each arm returns a candidate list sized by budget: `low = 15`, `mid = 40`,
`high = 100`. Graph depth is `1` / `2` / `3`.

### Reciprocal Rank Fusion

Each hit contributes `weight / (60 + rank + 1)` to its memory's RRF score. Arm
weights are semantic `1.0`, BM25 `1.0`, graph `0.9`, and temporal `1.15` when the
query has an explicit time window, `0.7` for passive recency.

If the query has no explicit time window, memories that matched *only* through
passive recency are discarded.

### Reranking and final score

Fused candidates are loaded and reranked with cross-feature signals:

```text
rerank = (0.35*semantic + 0.25*bm25 + 0.20*entity_overlap
        + 0.15*token_overlap + 0.10*temporal
        + multi_arm_bonus + kind_bonus) * confidence
final  = 0.60 * (rrf / max_rrf) + 0.40 * min(rerank, 1.5)
```

`multi_arm_bonus` is `0.12` per additional arm (capped at `0.36`);
observations receive a `0.08` kind bonus. Results are then packed into the
requested token budget and optionally capped by `limit`.

## Storage and performance

- **Vector arena**: decoded embeddings for a bank are stored in one contiguous
  `f32` arena with parallel offsets, not one allocation per row.
- **Parallel scan**: the semantic arm scans the arena with
  `std::thread::scope` (up to 16 workers, single-threaded below 2,048 rows) and
  keeps a bounded top-k per worker.
- **Indexed recency**: the temporal arm orders by `effective_at`, so passive
  recency is a bounded index scan instead of a full sort.
- **Vector cache**: decoded vectors are cached per bank up to 200,000 rows;
  larger banks re-read from SQLite.
- **Batch writes**: `retain_batch` uses one transaction; consolidation uses
  keyset pagination rather than `OFFSET`.

See [BENCHMARKS.md](../BENCHMARKS.md) for measured throughput and latency.

## Providers

Two traits isolate model behavior:

- `Embedder` — `dimensions`, `embed`, `embed_one`, and a stable `name` recorded
  per memory.
- `LlmProvider` — `name` plus fact extraction, consolidation, and synthesis
  hooks.

Built-in implementations are `LocalHashEmbedder` / `HeuristicLlm` (offline) and
`OpenAiEmbedder` / `OpenAiLlm` (any OpenAI-compatible endpoint). Provider
selection uses `HINDSIGHT_*` environment variables only; a generic
`OPENAI_API_KEY` is not read implicitly.

## Interfaces

- **CLI** — human-readable or `--json` output for every command.
- **REST** — embedded HTTP server with request body (10 MB), header (64 KB),
  and IO timeouts; oversized bodies return `413`.
- **MCP** — newline-delimited JSON-RPC 2.0 over stdio; `initialize`,
  `tools/list`, and `tools/call`, with the configured default bank applied to
  tool calls that omit `bank_id`.

## Known limitations

- The REST server is unauthenticated on loopback unless `HINDSIGHT_HTTP_TOKEN`
  is set. On a non-loopback bind without a configured token it generates and
  prints a per-run bearer token. Put a trusted proxy/TLS terminator in front of
  any public deployment. MCP is stdio-only and trusts the launching client;
  there is no MCP authentication.
- No background worker: consolidation is explicit, on-write, or polled.
- Offline retrieval is heuristic by design; synonym-heavy queries benefit from
  an OpenAI-compatible embedding backend.
- FTS5 BM25 IDF is shared across all banks in one index; per-bank FTS isolation
  is future work. Retrieval uses BM25 rank, not its raw cross-bank magnitude.
- Temporal day boundaries use UTC; there is no per-bank/CLI timezone yet.
- REST serializes engine access through one mutex, so a slow provider call
  blocks other REST requests.
- Single-process, single-writer SQLite; not a multi-tenant service.
