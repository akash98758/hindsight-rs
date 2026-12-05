# hindsight-rs — local-first long-term memory for AI agents (Rust, SQLite, MCP)

[![CI](https://github.com/akash98758/hindsight-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/akash98758/hindsight-rs/actions/workflows/ci.yml)
[![Release](https://github.com/akash98758/hindsight-rs/actions/workflows/release.yml/badge.svg)](https://github.com/akash98758/hindsight-rs/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/rust-2024-orange.svg)](https://www.rust-lang.org)
[![MCP](https://img.shields.io/badge/MCP-stdio-6f42c1.svg)](https://modelcontextprotocol.io)
[![Offline-first](https://img.shields.io/badge/offline--first-yes-2ea44f.svg)](#why-hindsight-rs)

**hindsight-rs** is a fast, single-binary, local-first **long-term memory engine for AI agents**, written in Rust. It gives LLM agents persistent memory — **Retain**, **Recall** (TEMPR: dense vectors + BM25 + entity graph + temporal, fused with RRF), **Consolidate**, **Mental Models**, and **Reflect** — backed by **one SQLite file**, with **REST** and **MCP** interfaces. No Python, no Postgres, no external vector database, and no API keys required.

> This is a Rust memory *engine*, not a thin client. The CLI, library, REST server, and MCP server all run in one process over the same database. The binary installs as **`hindsight-rs`** so it can coexist with the official Hindsight CLI. See [docs/COMPARISON.md](docs/COMPARISON.md) for a feature-by-feature comparison with [Vectorize Hindsight](https://github.com/vectorize-io/hindsight).

## Table of contents

- [Why hindsight-rs?](#why-hindsight-rs)
- [Features](#features)
- [Install](#install)
- [Quickstart](#quickstart)
- [CLI reference](#cli-reference)
- [How retrieval works (TEMPR + RRF)](#how-retrieval-works-tempr--rrf)
- [Architecture](#architecture)
- [REST API](#rest-api)
- [MCP server](#mcp-server)
- [Benchmarks](#benchmarks)
- [Optional OpenAI-compatible backend](#optional-openai-compatible-backend)
- [Comparison](#comparison)
- [Use cases](#use-cases)
- [FAQ](#faq)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Why hindsight-rs?

- **Single binary, single file.** `hindsight-rs` plus one SQLite database. No Python runtime, Postgres, pgvector, Docker, or background worker to operate.
- **Works fully offline.** Deterministic hash embeddings and heuristic extraction run with zero API keys. Switch to any OpenAI-compatible endpoint when you want model-quality extraction and dense embeddings.
- **Agent-native memory model.** Separate `world` facts, first-person `experience` records, consolidated `observation` beliefs, and standing `mental_models` (`summary` / `decision` / `directive`).
- **Hybrid retrieval that actually fuses.** Dense semantic search, SQLite FTS5 BM25, multi-hop entity-graph spreading activation, and temporal window/recency, merged with Reciprocal Rank Fusion and reranked inside a token budget.
- **Consolidation, not duplication.** Related facts refine an existing observation and grow `proof_count` instead of piling up near-duplicates.
- **Drop-in for agent tooling.** JSON CLI output, a local REST API, and an MCP stdio server for Claude Desktop, Cursor, and any MCP client.
- **Fast and small.** ~158 ms p50 recall over 50,000 facts in the offline benchmark, with a ~187 MB database. See [BENCHMARKS.md](BENCHMARKS.md).

## Features

| Capability | What you get |
|---|---|
| Memory banks | Isolated stores with a `mission` and CARA disposition (`skepticism`, `literalism`, `empathy`, 1-5) |
| Memory kinds | `world` facts, `experience` records, consolidated `observation` beliefs, and `mental_models` |
| Retrieval | TEMPR 4-way: dense semantic, FTS5 BM25 (`porter unicode61`), entity-graph spreading activation, temporal window/recency |
| Fusion | Reciprocal Rank Fusion (`k = 60`) plus cross-feature reranking under a token budget (`low` / `mid` / `high`) |
| Consolidation | Refine-not-replace observations with `proof_count` and evidence quotes; one-shot, on-write, or `--watch` |
| Mental models | Standing `summary` / `decision` / `directive` models, refreshable and citation-backed |
| Reflect | Disposition-aware synthesis with citations |
| Providers | Offline `LocalHashEmbedder` + `HeuristicLlm`, or `OpenAiEmbedder` + `OpenAiLlm` via any OpenAI-compatible API |
| Interfaces | CLI, embeddable Rust library, embedded REST server, MCP stdio JSON-RPC |
| Storage | SQLite WAL, FTS5, packed `f32` vectors, entity nodes, and typed `entity_links` |
| Import/export | Full bank snapshots as JSON, including memories, entities, and graph links |

## Install

### macOS & Linux

```sh
curl -fsSL https://raw.githubusercontent.com/akash98758/hindsight-rs/main/install.sh | sh
```

### Windows (PowerShell)

```powershell
irm https://raw.githubusercontent.com/akash98758/hindsight-rs/main/install.ps1 | iex
```

### Cargo (from GitHub)

```sh
cargo install --git https://github.com/akash98758/hindsight-rs hindsight-cli --locked
```

### Cargo (local checkout)

```sh
cargo install --path crates/hindsight-cli --locked
```

Prebuilt archives are published for Linux (`x86_64`, `aarch64`), macOS (`x86_64`, `aarch64`), and Windows (`x86_64`), with a `checksums.txt`. The installers verify the SHA-256 checksum when `sha256sum`/`shasum` is available.

> **Installer options:**
> - `HINDSIGHT_VERSION=v0.2.0` — pin a specific release tag (default: `latest`)
> - `HINDSIGHT_INSTALL_DIR=/custom/bin` — override the binary install directory
> - `HINDSIGHT_FROM_SOURCE=1` — build from source via `cargo install` (`install.sh`)

## Quickstart

```sh
# 1. Create an isolated memory bank with a mission and CARA disposition (1-5)
hindsight-rs bank create eng \
  --name "Engineering" \
  --mission "Track architecture decisions, outages, and deployment lessons" \
  --skepticism 4 --literalism 3 --empathy 4

# 2. Retain raw facts and first-person experiences
hindsight-rs -b eng retain "The API gateway uses PostgreSQL with pgvector. I tried deploying v2.1 without running migrations and hit a schema error."

# 3. Recall via 4-way TEMPR + RRF (Semantic, BM25, Entity Graph, Temporal)
hindsight-rs -b eng recall "Why did the deployment fail?" --explain

# 4. Consolidate raw world/experience memories into observations (refine-not-replace)
hindsight-rs -b eng consolidate
# ...or consolidate on write, or poll continuously:
hindsight-rs -b eng retain --auto-consolidate "I tried deploying without migrations and hit a schema error."
hindsight-rs -b eng consolidate --watch --interval-secs 30

# 5. Build standing Mental Models (summary / decision / directive) & Reflect with citations
hindsight-rs -b eng model create deploy-risks --query "What deployment risks exist?"
hindsight-rs -b eng model create db-choice --query "Which database did we choose?" --kind decision
hindsight-rs -b eng reflect "What should I check before deploying?"

# 6. Structured JSON output for AI agent tool calls
hindsight-rs -b eng --json recall "PostgreSQL migration risks"

# 7. Expose the engine over a local REST API
hindsight-rs -b eng serve --host 127.0.0.1 --port 8080

# 8. Or run as an MCP stdio server for Claude Desktop / Cursor / any MCP client
hindsight-rs -b eng mcp
```

## CLI reference

| Command | Purpose |
|---|---|
| `bank create \| list \| show \| delete` | Manage isolated memory banks |
| `retain` | Ingest text: decompose into facts, extract entities, build graph links, embed |
| `recall` | TEMPR retrieval with optional `--explain` per-arm scores |
| `reflect` | Disposition-aware answer with citations |
| `consolidate` | Turn raw facts into observations (`--watch` to poll) |
| `reindex` | Re-embed a bank with the configured embedder |
| `model create \| list \| show \| refresh \| delete` | Standing mental models |
| `entities` | List discovered entities |
| `graph` | Inspect the entity graph |
| `stats` | Counts and bank statistics |
| `export \| import` | JSON bank snapshots |
| `serve` | Embedded REST API server |
| `mcp` | MCP stdio JSON-RPC server |

Global flags include `--db`, `--bank` / `-b`, `--json`, and `--provider` (`auto`, `local`, `openai`).

## How retrieval works (TEMPR + RRF)

1. **Semantic** — cosine similarity over packed embeddings (offline 384-d feature hashing, or OpenAI embeddings).
2. **Keyword** — BM25 over SQLite FTS5 with the `porter unicode61` tokenizer.
3. **Graph** — entity seeds and multi-hop spreading activation over `entity_links`.
4. **Temporal** — explicit time-window filtering, plus recency decay when no window is given.

The four ranked lists are fused with **Reciprocal Rank Fusion** (`k = 60`), reranked with cross-feature signals (arm agreement, kind, confidence), and packed into the requested token budget. `recall --explain` prints per-arm scores for debugging.

## Architecture

- **`crates/hindsight-core`** — embeddable Rust library:
  - **Memory banks**: isolated containers with a `mission` and CARA disposition.
  - **Logical memory networks**: `world` facts, `experience` records, consolidated `observation` beliefs, and `mental_models`.
  - **SQLite storage (`SqliteStore`)**: single-file WAL database with an FTS5 BM25 index, packed `f32` vectors, entity nodes, and `entity_links` graph edges.
  - **TEMPR retrieval**: four arms fused with RRF and cross-feature reranking inside a token budget.
  - **Consolidation**: groups related facts, tracks `proof_count` and evidence quotes, and refines observations instead of duplicating them.
  - **Providers**: offline `LocalHashEmbedder` + `HeuristicLlm`, or any OpenAI-compatible API.
  - **Embedded interfaces**: `http` (REST) and `mcp` (stdio JSON-RPC) modules, so no separate server is required.
- **`crates/hindsight-cli`** — the `hindsight-rs` binary (`bank`, `retain`, `recall`, `reflect`, `consolidate`, `reindex`, `model`, `entities`, `graph`, `stats`, `export`, `import`, `serve`, `mcp`).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the data model, write path, retrieval pipeline, and performance design.

## REST API

Both interfaces use the same embedded engine and SQLite file as the CLI. No Python, no separate service, and no extra ports unless you start the server.

```sh
hindsight-rs -b eng serve --host 127.0.0.1 --port 8080
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | service metadata |
| GET | `/health` | liveness + active provider |
| GET | `/banks` | list banks |
| POST | `/banks` | create bank (`id`, `name`, `mission`, `disposition`) |
| GET | `/banks/{bank}` | bank detail |
| DELETE | `/banks/{bank}` | delete bank |
| POST | `/banks/{bank}/retain` | retain content (`content`, `context`, `kind`, `tags`, `timestamp`, `auto_consolidate`) |
| POST | `/banks/{bank}/recall` | TEMPR recall (`query`, `budget`, `max_tokens`, `kinds`, `tags`, `after`, `before`) |
| POST | `/banks/{bank}/reflect` | reflect with citations |
| POST | `/banks/{bank}/consolidate` | consolidate facts into observations |
| POST | `/banks/{bank}/reindex` | re-embed all memories with the active embedder |
| GET | `/banks/{bank}/stats` | counts |
| GET | `/banks/{bank}/entities` | entities (`limit`) |
| GET | `/banks/{bank}/graph/{entity}` | entity graph (`depth`) |
| GET | `/banks/{bank}/models` | list mental models |
| POST | `/banks/{bank}/models` | create mental model (`name`, `query`, `kind`) |
| GET | `/banks/{bank}/models/{name}` | get mental model |
| POST | `/banks/{bank}/models/{name}/refresh` | refresh mental model |
| DELETE | `/banks/{bank}/models/{name}` | delete mental model |
| GET | `/banks/{bank}/export` | export bank as JSON |
| POST | `/banks/import` | import an exported bank |

The server binds to loopback by default. If you bind to a non-loopback host, set
`HINDSIGHT_HTTP_TOKEN` and send `Authorization: Bearer <token>`; if it is unset,
the server generates a per-run token and prints it at startup. `/health` stays
public for liveness probes. CORS headers are disabled unless
`HINDSIGHT_CORS_ORIGIN` names one exact origin. `HINDSIGHT_HTTP_MAX_CONNECTIONS`
(default `64`) bounds concurrent connections.

```sh
curl -s http://127.0.0.1:8080/banks/eng/retain \
  -H 'content-type: application/json' \
  -d '{"content":"Alice deployed PostgreSQL to production."}'

curl -s http://127.0.0.1:8080/banks/eng/recall \
  -H 'content-type: application/json' \
  -d '{"query":"PostgreSQL deployment"}'
```

## MCP server

Newline-delimited JSON-RPC 2.0 over stdio (protocol `2024-11-05`). Tools:

`hindsight_create_bank`, `hindsight_list_banks`, `hindsight_retain`, `hindsight_recall`, `hindsight_reflect`, `hindsight_consolidate`, `hindsight_stats`, `hindsight_entities`, `hindsight_graph`, `hindsight_list_mental_models`, `hindsight_create_mental_model`, `hindsight_get_mental_model`, `hindsight_refresh_mental_model`, `hindsight_delete_mental_model`.

Example client config (Claude Desktop / Cursor / any MCP client):

```json
{
  "mcpServers": {
    "hindsight-rs": {
      "command": "hindsight-rs",
      "args": ["--db", "/path/to/memory.db", "--bank", "eng", "mcp"]
    }
  }
}
```

## Benchmarks

Measured offline (`local-heuristic` provider, no API keys) throughput, latency, and retrieval quality up to 50,000 facts are in [BENCHMARKS.md](BENCHMARKS.md).

| Metric (p50) | Result |
|---|---:|
| Recall, 10,000 facts | 33.6 ms |
| Recall, 50,000 facts | 158 ms |
| Reflect, 50,000 facts | 175 ms |
| Seed throughput, 50,000 facts | 1,766 facts/s |

Reproduce with:

```sh
cargo run --release --example bench -- --facts 5000 --json
```

## Optional OpenAI-compatible backend

By default, `hindsight-rs` runs 100% locally with zero API keys. To enable LLM extraction, consolidation, reflection, and dense embeddings via an OpenAI-compatible endpoint:

```sh
export HINDSIGHT_API_KEY="sk-..."
# Optional overrides:
# export HINDSIGHT_BASE_URL="https://api.openai.com/v1"
# export HINDSIGHT_LLM_MODEL="gpt-4o-mini"
# export HINDSIGHT_EMBED_MODEL="text-embedding-3-small"
# export HINDSIGHT_EMBED_DIM=1536

hindsight-rs --provider openai -b eng reflect "Summarize recent database incidents"
```

A base URL with no key works for local OpenAI-compatible servers such as Ollama:

```sh
export HINDSIGHT_BASE_URL="http://localhost:11434/v1"
export HINDSIGHT_LLM_MODEL="llama3.1"
export HINDSIGHT_EMBED_MODEL="nomic-embed-text"
export HINDSIGHT_EMBED_DIM=768
hindsight-rs --provider openai -b eng recall "local models"
```

Only `HINDSIGHT_*` variables are used for provider selection; a generic `OPENAI_API_KEY` is not picked up implicitly.

## Comparison

| | Official Hindsight | hindsight-rs |
|---|---|---|
| What it is | Production memory platform | Local-first, embeddable memory engine |
| Core language | Python (API/worker) | Rust 2024 |
| Deployment | Server + worker + Postgres + UI | One binary + one SQLite file |
| Retrieval | SOTA models (embeddings + cross-encoder + LLM extraction) | Heuristic offline by default; OpenAI-compatible opt-in |
| Ecosystem | REST, MCP, SDKs, Helm, Cloud | CLI + Rust library + embedded REST/MCP |
| Best for | Multi-tenant services, teams, production | Single-process agents, CLIs, edge/offline, prototyping |

Full breakdown: [docs/COMPARISON.md](docs/COMPARISON.md).

## Use cases

- **Long-running coding agents** — give Claude Desktop, Cursor, or a custom MCP client durable project memory.
- **CLI copilots and terminal agents** — one binary, JSON in/out, no service to operate.
- **Offline and edge assistants** — full retrieval without network access or API keys.
- **RAG with structure** — facts, experiences, observations, and entities instead of raw chunks.
- **Retrieval research** — compare semantic, BM25, graph, and temporal signals with `--explain`.

## FAQ

**Is hindsight-rs a Rust alternative to Vectorize Hindsight?**
It implements the same Retain / Recall (TEMPR) / Consolidate / Reflect model as a local-first Rust engine. See [docs/COMPARISON.md](docs/COMPARISON.md) for differences.

**Do I need an API key or internet access?**
No. The default `local-heuristic` provider runs offline. An OpenAI-compatible backend is optional.

**How is this different from a vector database?**
A vector database stores embeddings. hindsight-rs also models memory kinds, entity graphs, temporal validity, consolidation, and mental models, then fuses four retrieval arms with RRF.

**Can I use it with Claude Desktop or Cursor?**
Yes. Run `hindsight-rs mcp` and register it as an MCP stdio server.

**Does it work on Windows, macOS, and Linux?**
Yes. Prebuilt binaries cover Linux (x86_64, aarch64), macOS (x86_64, aarch64), and Windows (x86_64); `cargo install` works anywhere Rust does.

**How does consolidation avoid duplicates?**
Observations are refined in place: related facts increase `proof_count` and update evidence instead of creating a new near-duplicate.

**Is there a hosted or multi-tenant version?**
No. This project is intentionally a single-process, local-first engine without a multi-user control plane. The REST server supports an optional bearer token (`HINDSIGHT_HTTP_TOKEN`) but has no tenant isolation beyond separate banks.

**What is TEMPR?**
A four-arm retrieval strategy: semantic, keyword (BM25), entity graph, and temporal, fused with Reciprocal Rank Fusion.

**Can I embed it in my Rust application?**
Yes. Use `hindsight-core` directly; the CLI, REST, and MCP servers are thin wrappers over the same engine.

## Roadmap

- OAuth/OIDC and MCP authentication
- Background consolidation worker
- ONNX / local embedding models
- Upstream-compatible HTTP API
- Ollama provider
- Larger public retrieval-quality benchmarks

## Contributing

Issues and pull requests are welcome. Before sending a PR:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for details. For security reports, see [SECURITY.md](SECURITY.md).

## License

MIT — see [LICENSE](LICENSE).
