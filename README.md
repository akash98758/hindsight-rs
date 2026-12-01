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
> - `HINDSIGHT_VERSION=v0.1.1` — pin a specific release tag (default: `latest`)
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

# 4. Consolidate raw world/experience memories into observations
hindsight-rs -b eng consolidate

# 5. Build a standing Mental Model & Reflect with citations
hindsight-rs -b eng model create deploy-risks --query "What deployment risks exist?"
hindsight-rs -b eng reflect "What should I check before deploying?"

# 6. Structured JSON output for AI agent tool calls
hindsight-rs -b eng --json recall "PostgreSQL migration risks"
```

---

## Architecture

- **`crates/hindsight-core`** — Embeddable Rust library:
  - **Memory Banks**: Isolated containers with a `mission` and CARA disposition (`skepticism`, `literalism`, `empathy`).
  - **Logical Memory Networks**: Separates objective `world` facts, first-person `experience` records, consolidated `observation` beliefs, and standing `mental_models`.
  - **SQLite Storage (`SqliteStore`)**: Single-file WAL-mode SQLite database with `FTS5` (`porter unicode61`) BM25 index, packed `f32` vector embeddings, entity nodes, and `entity_links` graph edges.
  - **TEMPR 4-Way Retrieval + RRF**: Executes dense semantic search, FTS5 BM25 keyword search, multi-hop entity-graph spreading activation, and temporal window/recency ranking, fused with Reciprocal Rank Fusion ($k = 60$) and cross-feature reranking within a token budget.
  - **Offline & API Providers**: Runs completely offline out of the box (`LocalHashEmbedder` + `HeuristicLlm`) or with any OpenAI-compatible API (`OpenAiEmbedder` + `OpenAiLlm`).
- **`crates/hindsight-cli`** — `hindsight-rs` CLI binary (`bank`, `retain`, `recall`, `reflect`, `consolidate`, `model`, `entities`, `graph`, `stats`, `export`, `import`).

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
   git tag v0.1.1
   git push origin v0.1.1
   ```
3. GitHub Actions ([release.yml](.github/workflows/release.yml)) automatically builds binaries for Linux (`x86_64`, `aarch64`), macOS (`x86_64`, `aarch64`), and Windows (`x86_64`), generates `checksums.txt`, and publishes the GitHub Release used by the one-line installers.
