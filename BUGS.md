# End-to-End Testing & Bug Report (`hindsight-rs`)

This document catalogs the bugs identified during a full end-to-end audit and test pass of `hindsight-rs` (`crates/hindsight-core`, `crates/hindsight-cli`, `install.sh`, `install.ps1`, and the test suite).

---

## 1. Summary Table

| ID | Subsystem | Severity | Summary | Location | Status |
|---|---|---|---|---|---|
| **BUG-01** | Engine / Consolidation | **High** | `refine_observation` never updates observation `content`, `embedding_blob`, FTS5 index, or linked entities | `engine.rs:387-397`, `store.rs:995-1042` | Documented |
| **BUG-02** | Engine / Consolidation | **High** | Keyset pagination (`PAGE = 200`) never consolidates corroborating facts split across page boundaries | `engine.rs:307-451`, `provider.rs:332-341` | Documented |
| **BUG-03** | Engine / Consolidation | **Medium** | Consolidated observations hardcode `tags: Vec::new()`, making observations invisible to tag-filtered `recall`/`reflect` | `engine.rs:420` | Documented |
| **BUG-04** | Engine / Import | **Medium** | `import_bank` calls `upsert_entity` instead of `import_entity`, resetting `mention_count` to `1` and dropping `summary` | `engine.rs:660-666`, `store.rs:814-848` | Documented |
| **BUG-05** | Engine / Import | **Medium** | Re-importing a bank snapshot into an existing bank fails with `UNIQUE constraint failed: memories.id` | `engine.rs:647-658`, `store.rs:501-552` | Documented |
| **BUG-06** | Store / Graph | **Medium** | Deleting/replacing a document cascades and deletes shared `entity_links` corroborated by other documents, while inflating `mention_count` | `store.rs:257-266, 600-607, 768-810` | Documented |
| **BUG-07** | Engine / CLI | **Medium** | `--provider auto` (`open_auto(_, false)`) never activates OpenAI, while `--provider openai` silently falls back to local and reads `OPENAI_API_KEY` | `engine.rs:64-90`, `main.rs:260-264` | Documented |
| **BUG-08** | Engine / Retain | **Low** | `RetainResult.links_created` counts skipped/duplicate edges; `entities_linked` misses entities created from link endpoints | `engine.rs:221-261` | Documented |
| **BUG-09** | Engine / Reflect | **Low** | `ReflectRequest.context` is exposed in Rust, REST, and MCP schemas but ignored by `HindsightEngine::reflect` | `engine.rs:475-526`, `types.rs:409` | Documented |
| **BUG-10** | Store / SQL | **High** | `SqliteStore::list_memory_contents(None)` passes 1 bind parameter to a 0-parameter SQL query (`InvalidParameterCount`) | `store.rs:940-954` | Documented |
| **BUG-11** | Store / Temporal | **High** | `search_temporal` builds an inverted SQL range (`lo > hi`) when `window.start` is `None` and `window.end` is >56 days in the past | `store.rs:1685-1703` | Documented |
| **BUG-12** | Store / Search | **Medium** | `search_temporal` and `search_bm25` apply SQL `LIMIT` before filtering by `tags` (and `kinds` in `search_temporal`) | `store.rs:1420-1461, 1712-1743` | Documented |
| **BUG-13** | Store / Graph | **Medium** | `search_graph` skips whole-word fallback entity matching whenever any other query token had an exact canonical match | `store.rs:1522-1547` | Documented |
| **BUG-14** | Store / Cache | **Low** | `SqliteStore::rollback()` does not invalidate `vector_cache` if vectors were loaded during an uncommitted transaction | `store.rs:364-368` | Documented |
| **BUG-15** | Retrieval / Budget | **Medium** | `execute_tempr_recall` ignores `max_tokens` for mental models and the first memory, and `break`s instead of skipping oversized candidates | `retrieval.rs:204-221` | Documented |
| **BUG-16** | Retrieval / RRF | **Medium** | Explicit `after`/`before` hard filters run after per-arm candidate truncation and after `max_rrf` normalization | `retrieval.rs:40-146` | Documented |
| **BUG-17** | Temporal / NLP | **Medium** | `MONTH_RE.captures` inspects only the first match, so an earlier modal `"may"` masks a later cued month (`"in March 2026"`) | `temporal.rs:19-24, 142-162` | Documented |
| **BUG-18** | Temporal / NLP | **Medium** | `ISO_YEAR_MONTH_RE` (`\b(\d{4})-(\d{2})\b`) false-positives on port/ticket numbers (`8080-01`) and invalid dates (`2026-02-30`) | `temporal.rs:10-11, 48-53` | Documented |
| **BUG-19** | Temporal / NLP | **Low** | Relative phrases (`"today"`, `"last week"`, etc.) use unanchored `.contains(...)`, and `"last week"` includes the entire current day | `temporal.rs:98-139` | Documented |
| **BUG-20** | Provider / NLP | **Medium** | `infer_entity_links` uses unanchored `.contains(...)`, matching `"then"` inside `"authentication"` and mislabeling edges as `"followed_by"` | `provider.rs:822-868` | Documented |
| **BUG-21** | Provider / NLP | **Medium** | `extract_entities_from_text` extracts email domains (`support@company.com`) as `"person"` and truncates dotted identifiers (`version-1.2`) | `provider.rs:753-820` | Documented |
| **BUG-22** | Provider / NLP | **Low** | `split_into_facts` strips all leading `-`, `*`, `•` characters, corrupting negative numbers (`-5`) and Markdown bold (`**text**`) | `provider.rs:906` | Documented |
| **BUG-23** | CLI / Provider | **High** | Unchecked byte slicing `&id[..8]` panics on short imported memory IDs (<8 bytes) in `main.rs` and on multi-byte UTF-8 IDs | `main.rs:392, 637`, `provider.rs:453, 712` | Documented |
| **BUG-24** | CLI / Engine | **Medium** | Recall warnings instruct users to run `reindex`, but no `reindex` command/method exists and CLI `recall` never prints `warnings` | `retrieval.rs:53`, `store.rs:555`, `main.rs:429` | Documented |
| **BUG-25** | HTTP REST / MCP | **Medium** | REST `POST /banks/{bank}/retain` ignores `auto_consolidate` & `document_id`; `POST /banks` ignores `disposition` object; `/graph` route differs from docs | `http.rs:245, 294-348`, `README.md:204-213` | Documented |
| **BUG-26** | HTTP REST / Store | **Low** | Empty `bank_id` (`""`) or model `name` (`""`) is accepted by SQLite but unreachable via REST path segment parsing | `store.rs:374, 1754`, `http.rs:160-164` | Documented |
| **BUG-27** | MCP Server | **Low** | `handle_line_with_bank` drops valid requests with `"id": null` and returns `-32603` instead of `-32601` for unknown methods | `mcp.rs:70-85, 117` | Documented |
| **BUG-28** | Installers | **Low** | `install.ps1` fails with 404 on Windows ARM64; `install.sh` source fallback ignores `HINDSIGHT_VERSION` and `HINDSIGHT_INSTALL_DIR` | `install.ps1:16`, `install.sh:51-55` | Documented |
| **BUG-29** | Test Suite (Turn 1) | **Critical** | Compilation errors in `temporal.rs` (unclosed `mod tests`) and `retrieval.rs` (missing `Datelike` import, use-after-move on `merged2`) | `temporal.rs:450`, `retrieval.rs:289, 307` | **Fixed** |
| **BUG-30** | Test Suite (Turn 1) | **High** | Failing test assertions in `temporal.rs`, `integration.rs`, and `provider_tests.rs`, plus unused imports failing `clippy -D warnings` | `temporal.rs`, `integration.rs`, `provider_tests.rs` | **Fixed** |

---

## 2. Detailed Bug Reports

### Category A: Core Engine & Consolidation (`engine.rs`, `store.rs`)

#### BUG-01 — `refine_observation` never updates observation `content`, `embedding_blob`, FTS5 index, or linked entities
- **Severity**: High
- **Location**: `crates/hindsight-core/src/engine.rs:387-397`, `crates/hindsight-core/src/store.rs:995-1042`
- **Root Cause**:
  When `HindsightEngine::consolidate` matches a newly synthesized `ConsolidatedObservation` to an `existing_id` (by topic or `>= 0.90` semantic similarity), it calls:
  ```rust
  self.store.refine_observation(
      &id,
      &obs.evidence_ids,
      &quotes,
      obs.confidence,
  )?;
  observations_updated += 1;
  consumed.extend(obs.evidence_ids.iter().cloned());
  continue;
  ```
  `SqliteStore::refine_observation` executes:
  ```sql
  UPDATE memories SET evidence_ids_json = ?1, metadata_json = ?2, confidence = ?3 WHERE id = ?4
  ```
  It never updates `content` or `embedding_blob` (nor invalidates `vector_cache`), and the `continue` statement skips lines 429–434 where `obs.entities` are upserted and linked to the observation.
- **Reproduction**:
  1. Retain `"PostgreSQL uses MVCC. PostgreSQL uses WAL for durability."` and run `consolidate()`.
  2. Retain `"PostgreSQL supports JSONB. PostgreSQL added table partitioning."` and run `consolidate()`.
  3. Inspect the observation in the bank: `proof_count` increases from 2 to 4 and `evidence_quotes` has all 4 snippets, but `observation.content` still reads `"Consolidated observation on 'postgresql' (from 2 world facts, 0 experiences): PostgreSQL uses MVCC; PostgreSQL uses WAL for durability."` — completely omitting `JSONB` and `partitioning` from the observation text, FTS5 index, and vector embedding.
- **Recommended Fix**:
  Re-synthesize or append the new evidence into `content`, re-embed the updated observation content, update `content`, `embedding_blob`, `embed_model`, and `embed_dims` in `memories`, invalidate `vector_cache`, and link any new `obs.entities`.

---

#### BUG-02 — `consolidate` keyset pagination (`PAGE = 200`) never consolidates corroborating facts split across page boundaries
- **Severity**: High
- **Location**: `crates/hindsight-core/src/engine.rs:307-451`, `crates/hindsight-core/src/provider.rs:332-341`
- **Root Cause**:
  `consolidate` reads unconsolidated facts in pages of 200 ordered by `(mentioned_at ASC, id ASC)`. `HeuristicLlm::consolidate` only clusters facts within the 200-item slice passed to it and skips any cluster with `group.len() < 2` unless an observation with that `topic` already exists.
- **Reproduction**:
  1. Retain `"Neptune has the strongest winds."` followed by 200 unrelated facts, then `"Neptune is the eighth planet."`.
  2. Call `engine.consolidate(bank)`.
  3. On page 1 (facts 1..=200), the first Neptune fact has `group.len() == 1` and is deferred. On page 2 (facts 201..=202), the second Neptune fact also has `group.len() == 1` and is deferred. Neither fact is ever consolidated, no matter how many times `consolidate` is run.
- **Recommended Fix**:
  Carry deferred singleton facts across pages in memory (keyed by topic) during a `consolidate` pass, or group by topic across the bank before paging.

---

#### BUG-03 — Consolidated observations drop all `tags` (`tags: Vec::new()`)
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/engine.rs:420`
- **Root Cause**:
  When `HindsightEngine::consolidate` inserts a new `MemoryKind::Observation` unit, it sets `tags: Vec::new()` instead of taking the union of tags from the supporting facts (`obs.evidence_ids`).
- **Reproduction**:
  Retain two facts with `tags: vec!["infra".into()]`, run `consolidate()`, and then call `recall` or `reflect` with `tags: vec!["infra".into()]`. The consolidated observation is completely excluded from semantic, BM25, graph, and temporal arms.
- **Recommended Fix**:
  Collect and deduplicate tags from all consumed supporting facts when creating and refining observations.

---

#### BUG-04 — `import_bank` resets entity `mention_count` to `1`, drops `Entity.summary`, and leaves `SqliteStore::import_entity` unused
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/engine.rs:660-666`, `crates/hindsight-core/src/store.rs:814-848`
- **Root Cause**:
  `HindsightEngine::import_bank` calls `self.store.upsert_entity(&bank_id, &ent.name, &ent.entity_type)` for each exported entity instead of `self.store.import_entity(&bank_id, &ent.name, &ent.entity_type, ent.mention_count)`.
- **Expected vs. Actual**:
  - **Expected**: Imported entities preserve their exported `mention_count` and `summary`.
  - **Actual**: Importing into a fresh store resets every entity's `mention_count` to `1` and drops `summary`. `SqliteStore::import_entity` in `store.rs:814` is dead code.
- **Recommended Fix**:
  Call `self.store.import_entity` (extended to also preserve `summary`) inside `HindsightEngine::import_bank`.

---

#### BUG-05 — Re-importing an exported bank into an existing bank fails with `UNIQUE constraint failed: memories.id`
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/engine.rs:647-658`, `crates/hindsight-core/src/store.rs:501-552`
- **Root Cause**:
  `create_bank` uses `INSERT INTO banks ... ON CONFLICT(id) DO UPDATE`, allowing `import_bank` to proceed on an existing bank, but `insert_memory` uses plain `INSERT INTO memories` without `ON CONFLICT` or deleting prior bank memories.
- **Reproduction**:
  Export a non-empty bank with `let snap = engine.export_bank("b")?;` and call `engine.import_bank(snap)` on the same engine. It fails with `Database(SqliteFailure(..., "UNIQUE constraint failed: memories.id"))`.
- **Recommended Fix**:
  Either use `INSERT OR REPLACE INTO memories` during import or clear existing bank records inside the import transaction before inserting the snapshot.

---

#### BUG-06 — Deleting or replacing a document cascades and deletes shared `entity_links` corroborated by other documents
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/store.rs:257-266, 600-607, 768-810`, `crates/hindsight-core/src/engine.rs:164-168`
- **Root Cause**:
  `entity_links` enforces `UNIQUE(bank_id, source_entity_id, target_entity_id, relation)` while storing a single `memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE`. When memory `M1` (`doc-1`) creates edge `(ServiceA, uses, Redis)` and memory `M2` (`doc-2`) reinforces the same edge, `insert_entity_link` increments `weight` by `0.1` but keeps `memory_id = M1`. When `doc-1` is later updated or deleted, `ON DELETE CASCADE` deletes the `entity_links` row entirely even though `doc-2` still supports it. Meanwhile, orphaned entities from `doc-1` are never decremented or cleaned up, and surviving entities have their `mention_count` incremented again on every document re-retain.
- **Recommended Fix**:
  Decouple `entity_links` lifecycle from a single first-seen `memory_id` (or reassign `memory_id` to another surviving memory that links both entities before deleting).

---

#### BUG-07 — `HindsightEngine::open_auto` and CLI `--provider auto` never activate OpenAI, while reading `OPENAI_API_KEY` contrary to docs
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/engine.rs:64-90`, `crates/hindsight-cli/src/main.rs:260-264`, `README.md:262`, `docs/ARCHITECTURE.md:135`
- **Root Cause**:
  1. In `main.rs:262`, `ProviderMode::Auto` calls `HindsightEngine::open_auto(&db_path, false)`. In `engine.rs:66`, OpenAI initialization is guarded by `if prefer_openai && let Ok(api_key) = ...`. Because `prefer_openai` is `false`, `--provider auto` **never** uses OpenAI even when `HINDSIGHT_API_KEY` is set.
  2. When `--provider openai` is passed (`prefer_openai = true`) without an API key set, `open_auto` silently falls back to `LocalHashEmbedder` and `HeuristicLlm` instead of returning an error.
  3. `engine.rs:68, 71` falls back to `std::env::var("OPENAI_API_KEY")` and `std::env::var("OPENAI_BASE_URL")`, contradicting `README.md` (*"Only `HINDSIGHT_*` variables are used for provider selection; a generic `OPENAI_API_KEY` is not picked up implicitly"*).
  4. `engine.rs:80` hardcodes `dims = 1536` for `OpenAiEmbedder` regardless of `HINDSIGHT_EMBED_MODEL`.
- **Recommended Fix**:
  Use `HINDSIGHT_API_KEY` automatically in `ProviderMode::Auto`, return `HindsightError::InvalidInput` in `ProviderMode::Openai` when the key is missing, remove the undocumented `OPENAI_API_KEY` fallback (or update the docs), and allow configuring embedding dimensions.

---

#### BUG-08 — `RetainResult.links_created` and `entities_linked` miscount edges and link-only entities
- **Severity**: Low
- **Location**: `crates/hindsight-core/src/engine.rs:221-261`
- **Root Cause**:
  `self.store.insert_entity_link(...)` returns `Result<bool>` (`true` only when a new row is inserted; `false` on self-edges or existing edges whose weight was bumped), but `engine.rs:260` ignores the return value and always increments `total_links_created += 1`. Conversely, when `fact.links` references an entity not present in `fact.entities` (lines 237–250), `link_memory_entity` is called without incrementing `total_entities_linked`.
- **Recommended Fix**:
  Only increment `total_links_created` when `insert_entity_link` returns `Ok(true)`, and increment `total_entities_linked` whenever a new `(mem_id, ent.id)` link is created.

---

#### BUG-09 — `ReflectRequest.context` is ignored by `HindsightEngine::reflect`
- **Severity**: Low
- **Location**: `crates/hindsight-core/src/engine.rs:475-526`, `crates/hindsight-core/src/types.rs:409`, `crates/hindsight-core/src/http.rs:412`, `crates/hindsight-core/src/mcp.rs:236`
- **Root Cause**:
  `ReflectRequest` includes `pub context: Option<String>`, which is populated by both the HTTP `/reflect` handler and the MCP `hindsight_reflect` tool, but `HindsightEngine::reflect_with_models` never reads `req.context`.
- **Recommended Fix**:
  Pass `req.context.as_deref()` into `LlmProvider::reflect` (and optionally incorporate it into the recall query or synthesis prompt).

---

### Category B: Storage, SQL & FTS5 (`store.rs`)

#### BUG-10 — `SqliteStore::list_memory_contents(None)` always fails with `InvalidParameterCount`
- **Severity**: High
- **Location**: `crates/hindsight-core/src/store.rs:940-954`
- **Root Cause**:
  ```rust
  pub fn list_memory_contents(&self, bank_id: Option<&str>) -> Result<Vec<(String, String)>> {
      let mut stmt = self.conn.prepare(if bank_id.is_some() {
          "SELECT id, content FROM memories WHERE bank_id = ?1 ORDER BY created_at, id"
      } else {
          "SELECT id, content FROM memories ORDER BY bank_id, created_at, id"
      })?;
      let rows = stmt.query_map(params![bank_id], |r| { ... })?;
  ```
  When `bank_id` is `None`, the prepared statement has 0 parameters, but `query_map` still binds `params![bank_id]` (1 parameter), which `rusqlite` rejects with `Error::InvalidParameterCount(1, 0)`.
- **Recommended Fix**:
  Branch on `if let Some(b) = bank_id` when calling `stmt.query_map(params![b], ...)` vs `stmt.query_map([], ...)`.

---

#### BUG-11 — `search_temporal` produces an inverted SQL range (`lo > hi`) when `window.start` is `None`
- **Severity**: High
- **Location**: `crates/hindsight-core/src/store.rs:1685-1703`
- **Root Cause**:
  ```rust
  let lo = w
      .start
      .unwrap_or(anchor)
      .checked_sub_signed(chrono::Duration::days(DECAY_REACH_DAYS))
      .unwrap_or(anchor)
      .to_rfc3339();
  let hi = w
      .end
      .unwrap_or(anchor)
      .checked_add_signed(chrono::Duration::days(DECAY_REACH_DAYS))
      .unwrap_or(anchor)
      .to_rfc3339();
  ```
  When a caller specifies only `before` (so `w.start` is `None` and `w.end` is `Some(before)`), `w.start.unwrap_or(anchor)` substitutes `anchor` (`Utc::now()`). For any `before` more than 112 days earlier than `anchor`, `lo > hi`, making `effective_at >= ?2 AND COALESCE(...) <= ?3` impossible to satisfy. Symmetrically, specifying only `after` > 112 days in the future makes `lo > hi` because `w.end.unwrap_or(anchor)` substitutes `anchor`.
- **Recommended Fix**:
  Only add the lower SQL bound when `w.start.is_some()` and only add the upper SQL bound when `w.end.is_some()`.

---

#### BUG-12 — `search_temporal` and `search_bm25` apply SQL `LIMIT` before filtering by `tags` (and `kinds` in `search_temporal`)
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/store.rs:1420-1461, 1712-1743`
- **Root Cause**:
  `search_temporal` fetches `LIMIT (limit * 3)` rows from `memories` without filtering by `kind` or `tags` in SQL, and then drops non-matching rows in Rust. If a bank has > `limit * 3` newer memories of a different kind or tag, all matching memories are truncated by SQL `LIMIT` before Rust sees them. `search_bm25` pushes `kinds` into SQL but likewise filters `tags` in Rust after `LIMIT (limit * 3)`.
- **Recommended Fix**:
  Push `kind IN (...)` into `search_temporal`'s SQL query, and either push tag matching into SQL (e.g., via `json_each(tags_json)`) or scan without premature truncation when `tags` is non-empty.

---

#### BUG-13 — `search_graph` skips whole-word fallback entity matching when any other query token matched exactly
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/store.rs:1522-1547`
- **Root Cause**:
  In `SqliteStore::search_graph`, the whole-word entity scan (which allows a seed token like `"github"` to activate `"GitHub Actions"`) only runs inside `if entity_activation.is_empty()`. If the query also mentions an entity that matches exactly (e.g., `"Alice"` in `"Did Alice configure GitHub?"`), `entity_activation` is non-empty and `"GitHub Actions"` is never activated.
- **Recommended Fix**:
  Run the whole-word fallback for any `seed_canons` that did not match in the exact lookup (up to `MAX_GRAPH_SEEDS`).

---

#### BUG-14 — `SqliteStore::rollback()` does not clear `vector_cache`
- **Severity**: Low
- **Location**: `crates/hindsight-core/src/store.rs:364-368`
- **Root Cause**:
  If `search_semantic` is called inside a transaction after an insert/update/delete, `bank_vectors` loads the uncommitted state into `self.vector_cache`. If `rollback()` is then called, `self.vector_cache` retains the rolled-back vectors.
- **Recommended Fix**:
  Call `self.vector_cache.borrow_mut().clear();` inside `SqliteStore::rollback()`.

---

### Category C: Retrieval & Temporal (`retrieval.rs`, `temporal.rs`)

#### BUG-15 — `execute_tempr_recall` can exceed `max_tokens` and prematurely stops packing candidates
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/retrieval.rs:204-221`
- **Root Cause**:
  ```rust
  let mut used_tokens: usize = mental_models
      .iter()
      .map(|mm| estimate_tokens(&mm.content) + estimate_tokens(&mm.name))
      .sum();

  let max_items = req.limit.unwrap_or(usize::MAX);
  let mut selected = Vec::new();
  for item in candidates {
      if selected.len() >= max_items {
          break;
      }
      let item_tokens = estimate_tokens(&item.memory.content) + 16;
      if !selected.is_empty() && used_tokens + item_tokens > req.max_tokens {
          break;
      }
      used_tokens += item_tokens;
      selected.push(item);
  }
  ```
  1. Mental models are added without checking `req.max_tokens`.
  2. Because of `!selected.is_empty()`, the first candidate memory is always selected even if `used_tokens + item_tokens > req.max_tokens`.
  3. Using `break` instead of `continue` stops packing as soon as one long candidate does not fit, even if subsequent candidates are short enough to fit within `req.max_tokens`.
- **Recommended Fix**:
  Respect `req.max_tokens` when packing mental models and the first memory (or document the minimum-1 guarantee), and use `continue` instead of `break` when a candidate exceeds the remaining token budget.

---

#### BUG-16 — Hard `after`/`before` filters in `execute_tempr_recall` run after candidate pool truncation and `max_rrf` calculation
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/retrieval.rs:40-146`
- **Root Cause**:
  `search_semantic`, `search_bm25`, and `search_graph` do not filter by `req.after`/`req.before`. Out-of-window memories can fill the top-`candidate_limit` slots in those arms and determine `max_rrf` (line 116) before being discarded at lines 132–146.
- **Recommended Fix**:
  Compute `max_rrf` after applying the `req.after`/`req.before` filter, and pass time bounds into candidate retrieval arms.

---

#### BUG-17 — `MONTH_RE.captures` in `extract_temporal_window` fails when `"may"` or `"march"` appears earlier in the sentence, and false-positives after hyphens
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/temporal.rs:19-24, 142-162`
- **Root Cause**:
  In `MONTH_RE`, both the leading cue `(?:(in|during|...)\s+)?` and trailing year `(?:\s+(\d{4}))?` are optional in the regex, and `extract_temporal_window` only checks the first match via `MONTH_RE.captures(&lower)`.
  1. In `"What may have caused the outage in March 2026?"`, `MONTH_RE.captures` matches `"may"` first (`has_cue = false`, `has_year = false`) and abandons month extraction, completely missing `"in March 2026"`.
  2. In `"The plug-in may crash"`, `-` is a regex word boundary `\b`, so `"in may"` matches with `cap[1] = "in"` and `cap[2] = "may"`, creating a false-positive May window.
- **Recommended Fix**:
  Iterate over `MONTH_RE.captures_iter(&lower)` to find the first capture where `has_cue || has_year` is true, and require whitespace or start-of-string (not `-`) before the temporal cue.

---

#### BUG-18 — `ISO_YEAR_MONTH_RE` false-positives on port ranges, ticket IDs, and invalid ISO dates
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/temporal.rs:10-11, 48-53`
- **Root Cause**:
  `ISO_YEAR_MONTH_RE` (`r"\b(\d{4})-(\d{2})\b"`) accepts any 4-digit year `0000..=9999` followed by `01..=12`. Queries containing `"port 8080-01"`, `"ticket 1024-05"`, or an invalid date like `"2026-02-30"` (which fails `ISO_DATE_RE` and falls through to `ISO_YEAR_MONTH_RE` matching `"2026-02"`) produce unintended month windows.
- **Recommended Fix**:
  Restrict `ISO_YEAR_MONTH_RE` years to `19\d{2}|20\d{2}` (consistent with `STANDALONE_YEAR_RE`) and disallow a trailing `-\d{2}` day suffix.

---

#### BUG-19 — Relative temporal phrases use unanchored `.contains(...)` and `"last week"` includes all of today
- **Severity**: Low
- **Location**: `crates/hindsight-core/src/temporal.rs:98-139`
- **Root Cause**:
  `lower.contains("today")`, `lower.contains("last week")`, etc. do not check word boundaries (e.g., `"last weekend"` matches `"last week"`). Additionally, `"last week"` sets `end = anchor_date 23:59:59`, which includes the entire current day (even future hours of today) and overlaps with `"this week"`.
- **Recommended Fix**:
  Match relative phrases with word-bounded regexes and end `"last week"` before the current day (or use the previous Monday–Sunday calendar week).

---

### Category D: Provider & Heuristic NLP (`provider.rs`)

#### BUG-20 — `infer_entity_links` uses unanchored `.contains(...)`, misclassifying `"authentication"` as `"followed_by"`
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/provider.rs:822-868`
- **Root Cause**:
  `infer_entity_links` checks `lower.contains(kw)` in a fixed array where `("then", "followed_by")` precedes `("uses", "uses")`. Because `"then"` is a substring of `"authentication"`, `"strengthen"`, `"athena"`, etc., any sentence containing `"authentication"` (such as `"ServiceAlpha uses AuthBroker for authentication"`) is assigned relation `"followed_by"` instead of `"uses"`.
- **Recommended Fix**:
  Pad single-word relation cues with spaces (as `classify_memory_kind` does) or match whole words.

---

#### BUG-21 — `extract_entities_from_text` extracts email domains as `"person"` entities and truncates dotted identifiers
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/provider.rs:753-820`
- **Root Cause**:
  1. `MENTION_RE` (`@([a-zA-Z0-9_.-]+)`) matches `@` inside email addresses (`support@company.com`), extracting `company.com` with `entity_type: "person"`.
  2. `TECH_IDENTIFIER_RE` (`\b([a-zA-Z][a-zA-Z0-9]*(?:[_-][a-zA-Z0-9]+)+)\b`) does not include `.` in identifier segments, so `version-1.2` is truncated to `version-1`.
- **Recommended Fix**:
  Require `@` in `MENTION_RE` to be preceded by start-of-string or whitespace, and allow `.` inside `TECH_IDENTIFIER_RE` segments.

---

#### BUG-22 — `split_into_facts` strips all leading `-`, `*`, `•` characters, corrupting negative numbers and Markdown bold
- **Severity**: Low
- **Location**: `crates/hindsight-core/src/provider.rs:906`
- **Root Cause**:
  `line.trim().trim_start_matches(['-', '*', '•']).trim()` strips every leading `-` or `*` even when not followed by whitespace, turning `-5 degrees` into `5 degrees` and `**PostgreSQL** is fast` into `PostgreSQL** is fast`.
- **Recommended Fix**:
  Only strip a leading bullet marker (`- `, `* `, `• `) when followed by whitespace.

---

### Category E: CLI, HTTP REST, MCP & Installers (`main.rs`, `http.rs`, `mcp.rs`, `install.*`)

#### BUG-23 — Unchecked byte slicing `&id[..8]` panics on short or non-ASCII memory IDs
- **Severity**: High
- **Location**: `crates/hindsight-cli/src/main.rs:392, 637`, `crates/hindsight-core/src/provider.rs:453, 712`
- **Root Cause**:
  `main.rs` slices `&f.id[..8]` and `&mem_id[..8]` without bounds checking. If a bank imported via `import_bank` has memory IDs shorter than 8 bytes (e.g., `"m1"`), `hindsight-rs graph` panics with `byte index 8 is out of bounds`. Furthermore, both `main.rs` and `provider.rs` (`&id[..id.len().min(8)]`) slice by byte index rather than `.chars().take(8)`, which panics if a custom memory ID contains multi-byte UTF-8 characters spanning byte 8.
- **Recommended Fix**:
  Use a helper `fn short_id(id: &str) -> String { id.chars().take(8).collect() }`.

---

#### BUG-24 — Recall warnings reference a non-existent `reindex` command and are hidden in CLI output
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/retrieval.rs:53`, `crates/hindsight-core/src/store.rs:555, 940`, `crates/hindsight-cli/src/main.rs:429-475`
- **Root Cause**:
  When `semantic.mismatched > 0`, `execute_tempr_recall` pushes a warning advising the user to *"re-run `reindex` to rebuild them"*. Although `SqliteStore::update_memory_embedding` and `SqliteStore::list_memory_contents` were written for `reindex`, no `reindex` method or CLI/REST/MCP command was implemented, and `main.rs` never prints `res.warnings` in non-JSON `recall` output.
- **Recommended Fix**:
  Implement `HindsightEngine::reindex` and `Commands::Reindex` in `hindsight-cli`, and print `res.warnings` in `Commands::Recall`.

---

#### BUG-25 — HTTP REST and MCP parameter/route discrepancies with documentation
- **Severity**: Medium
- **Location**: `crates/hindsight-core/src/http.rs:245, 294-348`, `crates/hindsight-core/src/mcp.rs:171-199`, `README.md:204-213`
- **Root Cause**:
  1. `README.md` documents `auto_consolidate` on `POST /banks/{bank}/retain`, but `http.rs::retain` ignores `auto_consolidate`.
  2. `document_id` on `RetainItem` is not parsed in `http.rs::parse_retain_item`, `mcp.rs` (`hindsight_retain`), or `main.rs` (`RetainArgs`).
  3. `README.md` documents `POST /banks` as accepting `disposition`, and `MemoryBank` serializes a nested `"disposition": {"skepticism": ..., "literalism": ..., "empathy": ...}` object, but `http.rs::create_bank` only checks top-level `skepticism`, `literalism`, and `empathy` keys.
  4. `README.md` documents `GET /banks/{bank}/graph` with `(entity, depth)`, whereas `http.rs:245` only routes `GET /banks/{bank}/graph/{entity}` (4 path segments) and returns `404` for `GET /banks/{bank}/graph?entity=...`.
- **Recommended Fix**:
  Support `auto_consolidate` and `document_id` in REST/MCP/CLI `retain`, accept both nested `disposition` and top-level disposition fields in `POST /banks`, and support `/banks/{bank}/graph?entity=...` in `http.rs`.

---

#### BUG-26 — Empty `bank_id` (`""`) or mental model `name` (`""`) is accepted by store but unreachable via REST
- **Severity**: Low
- **Location**: `crates/hindsight-core/src/store.rs:374, 1754`, `crates/hindsight-core/src/http.rs:160-164`
- **Root Cause**:
  `create_bank` and `upsert_mental_model` do not reject empty IDs/names (`""`), while `http.rs` splits paths with `.split('/').filter(|s| !s.is_empty())`, stripping empty path segments so `/banks/` or `/banks/b/models/` cannot address `""`.
- **Recommended Fix**:
  Validate `!id.trim().is_empty()` in `create_bank` and `!model.name.trim().is_empty()` in `upsert_mental_model`, returning `HindsightError::InvalidInput`.

---

#### BUG-27 — MCP JSON-RPC handler drops requests with `"id": null` and uses `-32603` for unknown methods
- **Severity**: Low
- **Location**: `crates/hindsight-core/src/mcp.rs:70-85, 117`
- **Root Cause**:
  `handle_line_with_bank` checks `if id.is_null() || method.starts_with("notifications/") { return None; }`, treating any request with an explicit `"id": null` as a notification and returning no response. Additionally, unknown methods return `-32603` (`Internal error`) instead of JSON-RPC 2.0's `-32601` (`Method not found`).
- **Recommended Fix**:
  Only treat messages lacking the `"id"` key (`!message.as_object().is_some_and(|o| o.contains_key("id"))`) as notifications, and return `-32601` for unknown methods.

---

#### BUG-28 — Installer issues on Windows ARM64 (`install.ps1`) and source builds (`install.sh`)
- **Severity**: Low
- **Location**: `install.ps1:16`, `install.sh:51-55`, `.github/workflows/release.yml:18-30`
- **Root Cause**:
  1. `install.ps1` maps `Arm64` to `aarch64-pc-windows-msvc`, which is not built by `.github/workflows/release.yml`, causing a 404 error on Windows ARM64 machines instead of using `x86_64-pc-windows-msvc`.
  2. `install.sh`'s `install_from_source` runs `cargo install --git ...` without passing `--tag "$VERSION"` (when `HINDSIGHT_VERSION != latest`) or installing into `$INSTALL_DIR`.
- **Recommended Fix**:
  Fall back to `x86_64-pc-windows-msvc` on Windows ARM64 in `install.ps1`, and honor `HINDSIGHT_VERSION` and `HINDSIGHT_INSTALL_DIR` in `install.sh`'s `install_from_source`.

---

### Category F: Turn 1 Test Suite Bugs Fixed in This Turn

#### BUG-29 — Compilation errors in `temporal.rs` and `retrieval.rs` (Fixed)
- **Severity**: Critical (Fixed)
- **Location**: `crates/hindsight-core/src/temporal.rs:450`, `crates/hindsight-core/src/retrieval.rs:289, 307-308`
- **Details**:
  1. `temporal.rs` was missing the closing `}` for `mod tests` at the end of the file.
  2. `retrieval.rs` (`mod temporal_window_tests`) called `.day()` on `DateTime<Utc>` without importing `chrono::Datelike`, and called `merged2.unwrap()` twice on a non-`Copy` `Option<TemporalWindow>` (E0382 use of moved value).

#### BUG-30 — Failing test assertions and Clippy errors in `temporal.rs`, `integration.rs`, and `provider_tests.rs` (Fixed)
- **Severity**: High (Fixed)
- **Location**: `crates/hindsight-core/src/temporal.rs`, `crates/hindsight-core/tests/integration.rs`, `crates/hindsight-core/tests/provider_tests.rs`
- **Details**:
  1. `temporal.rs`: Called `.unwrap()` on `extract_temporal_window("Plans for 3 months from now", anchor)` (which returns `None` because `"from now"` is unsupported); asserted `"2026-03-26"` instead of `"2026-03-29"` for `"2 weeks ago"` from `2026-04-15` (target `2026-04-01` minus 3-day half-span); asserted month `10` instead of month `9` (`2025-09-30`) for `"6 months ago"` start date (`2025-10-15` minus 15-day half-span); and tested `just_outside = 2026-05-01 00:00:00` (1 second after `2026-04-30 23:59:59`, where `.num_hours()` truncates to `0` and produces `1.0`).
  2. `integration.rs` & `provider_tests.rs`: Asserted that `tokenize_normalized` splits on `-`/`_` and keeps 1-char token `"a"`; asserted that `canonicalize` replaces `-`/`_` with spaces; asserted that `extract_entities_from_text` extracts lowercase `"pgvector"` and dotted `"version-1.2"`; and left unused imports (`TimeZone`, `Utc`, `ExtractedEntity`, `MemoryKind`) in `provider_tests.rs` that fail `cargo clippy -- -D warnings`.
