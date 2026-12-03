# hindsight-rs

[![CI](https://github.com/akash98758/hindsight-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/akash98758/hindsight-rs/actions/workflows/ci.yml)
[![Release](https://github.com/akash98758/hindsight-rs/actions/workflows/release.yml/badge.svg)](https://github.com/akash98758/hindsight-rs/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A fast, single-binary, local-first Rust alternative to [Vectorize Hindsight](https://github.com/vectorize-io/hindsight) — biomimetic long-term memory for AI agents built around **Retain**, **Recall (TEMPR + RRF)**, **Consolidate**, **Mental Models**, and **Reflect (CARA Disposition)**.

> The installed binary is named **`hindsight-rs`** (not `hindsight`) so it can coexist with the official Hindsight CLI. See [docs/COMPARISON.md](docs/COMPARISON.md) for a feature-by-feature comparison.

---

## One-Line Installation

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

> **Installer options:**
> - `HINDSIGHT_VERSION=v0.2.0` — pin a specific release tag (default: `latest`)
> - `HINDSIGHT_INSTALL_DIR=/custom/bin` — override binary install directory
> - `HINDSIGHT_FROM_SOURCE=1` — build from source via `cargo install` (`install.sh`)

---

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

---

## Architecture

- **`crates/hindsight-core`** — Embeddable Rust library:
  - **Memory Banks**: Isolated containers with a `mission` and CARA disposition (`skepticism`, `literalism`, `empathy`).
  - **Logical Memory Networks**: Separates objective `world` facts, first-person `experience` records, consolidated `observation` beliefs, and standing `mental_models` (kind `summary` / `decision` / `directive`).
  - **SQLite Storage (`SqliteStore`)**: Single-file WAL-mode SQLite database with `FTS5` (`porter unicode61`) BM25 index, packed `f32` vector embeddings, entity nodes, and `entity_links` graph edges.
  - **TEMPR 4-Way Retrieval + RRF**: Executes dense semantic search, FTS5 BM25 keyword search, multi-hop entity-graph spreading activation, and temporal window/recency ranking, fused with Reciprocal Rank Fusion ($k = 60$) and cross-feature reranking within a token budget.
  - **Consolidation (refine-not-replace)**: Groups related facts by topic/entity, tracks `proof_count` and `evidence_quotes`, and refines an existing observation instead of duplicating it.
  - **Offline & API Providers**: Runs completely offline out of the box (`LocalHashEmbedder` + `HeuristicLlm`) or with any OpenAI-compatible API (`OpenAiEmbedder` + `OpenAiLlm`).
  - **Embedded Interfaces**: The same engine is exposed through `http` (REST) and `mcp` (stdio JSON-RPC) modules, so no separate server is required.
- **`crates/hindsight-cli`** — `hindsight-rs` CLI binary (`bank`, `retain`, `recall`, `reflect`, `consolidate`, `model`, `entities`, `graph`, `stats`, `export`, `import`, `serve`, `mcp`).

---

## Benchmarks

Measured offline (`local-heuristic` provider, no API keys) throughput, latency,
and retrieval quality up to 50,000 facts are in [BENCHMARKS.md](BENCHMARKS.md).
Reproduce with:

```sh
cargo run --release --example bench -- --facts 5000 --json
```

---

## Optional OpenAI-Compatible Backend

By default, `hindsight-rs` runs 100% locally with zero API keys. To enable LLM extraction, consolidation, reflection, and dense embeddings via an OpenAI-compatible endpoint:

```sh
export HINDSIGHT_API_KEY="sk-..."
# Optional overrides:
# export HINDSIGHT_BASE_URL="https://api.openai.com/v1"
# export HINDSIGHT_LLM_MODEL="gpt-4o-mini"
# export HINDSIGHT_EMBED_MODEL="text-embedding-3-small"

hindsight-rs --provider openai -b eng reflect "Summarize recent database incidents"
```

---

## REST API & MCP

Both interfaces use the same embedded engine and SQLite file as the CLI. No Python, no separate service, no extra ports unless you start the server.

### REST (`hindsight-rs serve`)

```sh
hindsight-rs -b eng serve --host 127.0.0.1 --port 8080
```

JSON routes:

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
| GET | `/banks/{bank}/stats` | counts |
| GET | `/banks/{bank}/entities` | entities (`limit`) |
| GET | `/banks/{bank}/graph` | entity graph (`entity`, `depth`) |
| GET | `/banks/{bank}/models` | list mental models |
| POST | `/banks/{bank}/models` | create mental model (`name`, `query`, `kind`) |
| GET | `/banks/{bank}/models/{name}` | get mental model |
| POST | `/banks/{bank}/models/{name}/refresh` | refresh mental model |
| DELETE | `/banks/{bank}/models/{name}` | delete mental model |
| GET | `/banks/{bank}/export` | export bank as JSON |
| POST | `/banks/import` | import an exported bank |

```sh
curl -s http://127.0.0.1:8080/banks/eng/retain \
  -H 'content-type: application/json' \
  -d '{"content":"Alice deployed PostgreSQL to production."}'

curl -s http://127.0.0.1:8080/banks/eng/recall \
  -H 'content-type: application/json' \
  -d '{"query":"PostgreSQL deployment"}'
```

### MCP (`hindsight-rs mcp`)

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

---

## Publishing Releases on GitHub

1. Replace `akash98758` in `Cargo.toml`, `install.sh`, `install.ps1`, and `README.md` with your GitHub username or organization.
2. Push to GitHub and tag a release:
   ```sh
   git init
   git add .
   git commit -m "Initial release of hindsight-rs"
   git branch -M main
   git remote add origin https://github.com/akash98758/hindsight-rs.git
   git push -u origin main
   git tag v0.2.0
   git push origin v0.2.0
   ```
3. GitHub Actions ([release.yml](.github/workflows/release.yml)) automatically builds binaries for Linux (`x86_64`, `aarch64`), macOS (`x86_64`, `aarch64`), and Windows (`x86_64`), generates `checksums.txt`, and publishes the GitHub Release used by the one-line installers.
