# Hindsight (Python) vs hindsight-rs (Rust)

A side-by-side comparison of [Vectorize Hindsight](https://github.com/vectorize-io/hindsight) and this project.

> Snapshot: 2026-12-01. Official Hindsight **v1.3.0** (Python API server + Rust CLI client); hindsight-rs **v0.1.1** (Rust engine + Rust CLI).
>
> Important: the official project already ships a Rust CLI, but it is a thin HTTP client (`reqwest`) for the Python server. hindsight-rs is a Rust *memory engine* with no server. This repo installs the binary as **`hindsight-rs`** so both can coexist on `PATH`.

## TL;DR

| | Official Hindsight | hindsight-rs |
|---|---|---|
| What it is | Production memory platform | Local-first, embeddable memory engine |
| Core language | Python (API/worker) | Rust 2024 |
| Deployment | Server + worker + Postgres + UI | One binary + one SQLite file |
| Retrieval quality | SOTA models (embeddings + cross-encoder + LLM extraction) | Heuristic offline by default; OpenAI-compatible opt-in |
| Ecosystem | REST, MCP, SDKs (Python/Node/Go), Helm, Cloud | CLI + Rust library |
| Best for | Multi-tenant services, teams, production | Single-process agents, CLIs, edge/offline, hacking |

## At a glance

| Dimension | Official Hindsight | hindsight-rs |
|---|---|---|
| Version | 1.3.0 | 0.1.1 |
| Stars / forks | ~64.4k / ~7.4k | new repo |
| License | MIT | MIT |
| Language mix | Python + TypeScript + Rust CLI | Rust only |
| Repo shape | Monorepo (api, cli, clients, control-plane, integrations, helm, docs) | 2 crates, ~3.9k LOC |
| Runtime requirement | Python >= 3.11, or Docker/Kubernetes | none |
| Storage | PostgreSQL + pgvector (or embedded `pg0`) | SQLite (WAL) + FTS5 |
| Distribution | pip, Docker, Helm, `curl get-cli` | `curl \| sh`, `irm \| iex`, `cargo install` |
| Binary | thin client to a server | self-contained engine |
| Offline with zero API keys | partial (LLM-centric) | yes (hash embeddings + heuristics) |

## Feature parity

| Capability | Official | hindsight-rs |
|---|---|---|
| Memory banks + mission | yes | yes |
| CARA disposition (skepticism / literalism / empathy, 1-5) | yes | yes |
| World facts / Experiences / Observations | yes | yes |
| Retain with fact + entity + temporal extraction | LLM | `HeuristicLlm` rules, or OpenAI |
| 4 retrieval arms (semantic, BM25, graph, temporal) | yes | yes |
| Reciprocal Rank Fusion | yes | yes (`k = 60`) |
| Reranking | cross-encoder model | cross-feature heuristic rerank |
| Dense embeddings | purpose-built embedding models | 384-d feature hashing offline, or OpenAI |
| Multi-hop entity graph | yes | yes (spreading activation) |
| Consolidation into observations | background worker, evidence quotes + proof counts, refine-not-replace | explicit `consolidate`, heuristic merge |
| Mental models | yes, plus **Pages**, background rewrite | yes (create / refresh / list / show / delete) |
| Decision models | yes | no |
| Reflect with citations | yes | yes |
| REST API / HTTP server | yes | no |
| MCP server | yes | no |
| SDKs (Python / Node / Go / REST) | yes | no (CLI + Rust lib) |
| Control-plane UI / multi-tenant / auth | yes | no |
| Docker / Helm / managed cloud | yes | no |
| Published benchmarks (LongMemEval) | yes | no |

## Retrieval pipeline

Both systems implement the same TEMPR shape:

1. **Semantic** — cosine similarity over embeddings.
2. **Keyword** — BM25 (official uses its own index; this project uses SQLite FTS5 with `porter unicode61`).
3. **Graph** — entity links and multi-hop traversal (spreading activation here).
4. **Temporal** — time-window filtering plus recency scoring.

Results are merged with **Reciprocal Rank Fusion** and trimmed to a token budget.

The meaningful difference is in the *signals*:

| Stage | Official | hindsight-rs |
|---|---|---|
| Extraction | LLM canonicalizes entities, relationships, time series | regex/heuristic entity + date extraction, or OpenAI |
| Embeddings | trained embedding model | 384-d feature hashing, or OpenAI |
| Rerank | cross-encoder | weighted feature fusion (lexical/semantic/graph/temporal/kind) |

So expect **lower recall quality out of the box**, and parity-ish behavior only when pointed at a real OpenAI-compatible embedding/chat endpoint.

## Data model

| | Official | hindsight-rs |
|---|---|---|
| Banks | yes, multi-tenant | yes, isolated by `bank_id` |
| Memory kinds | world / experience / observation / mental model | same, plus `entity` graph tables |
| Graph storage | normalized entities + links (+ temporal/causal edges) | `entities`, `memory_entities`, `entity_links` |
| Vectors | pgvector indexes | packed `f32` blobs scanned in-process |
| Portability | DB-level, plus APIs | `export` / `import` as JSON per bank |
| Migrations | managed by server | embedded schema bootstrap |

## Operations

| | Official | hindsight-rs |
|---|---|---|
| Processes | API server, background worker | none |
| Background consolidation | yes | no — `consolidate` is an explicit command |
| Background model refresh | yes | no — `model refresh` is explicit |
| Scaling | horizontal behind Postgres | single writer, file-locked SQLite |
| Backup | pg_dump / managed | copy the `.db` file, or `export` |
| Observability | metrics, dashboards, control plane | `stats` command, JSON output |
| Failure surface | service ops, migrations, DB capacity | file lock, schema version |

## Performance expectations

Qualitative, because hindsight-rs has no published benchmarks:

| | Official | hindsight-rs |
|---|---|---|
| Startup | server boot + DB connect | milliseconds |
| Footprint | Python runtime + Postgres | 6-7 MB stripped binary, single file |
| Latency per recall | network + model calls | in-process SQLite + hash math |
| Throughput ceiling | scales with infra | bounded by one SQLite writer |
| Accuracy ceiling | high (trained models) | moderate offline, higher with OpenAI |

## When to use which

Choose **official Hindsight** when you need:

- Multi-tenant SaaS memory with auth and a control plane.
- Highest retrieval accuracy and published benchmark backing.
- REST/MCP/SDK integration into many services.
- Postgres-backed scale, Helm deploys, managed cloud.

Choose **hindsight-rs** when you need:

- A single binary with no Python, no server, no Docker.
- Offline operation with zero API keys.
- Embeddable memory inside a Rust agent or CLI.
- A small, hackable codebase (~3.9k LOC) to extend.

## Closing the gap (roadmap)

Reasonable next steps for hindsight-rs, in rough order of impact:

1. Optional local embedding backend (e.g. ONNX/fastembed) for real semantic vectors offline.
2. MCP server mode (`hindsight-rs mcp`) exposing retain/recall/reflect as tools.
3. Background consolidation + mental-model refresh (daemon or on-write debounce).
4. Evidence quotes and proof counts on observations (refine-not-replace).
5. Retrieval benchmarks on a public dataset to make quality claims measurable.
6. Optional Postgres backend behind the same store trait.

## Verification

hindsight-rs v0.1.1 is validated by:

- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace --locked` (4 unit + 2 integration tests)
- CI on Linux, macOS, and Windows
- Tagged releases producing signed-checksum archives for 5 targets
