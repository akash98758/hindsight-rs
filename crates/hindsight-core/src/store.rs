use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::Arc;

use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, ToSql, params, params_from_iter};
use uuid::Uuid;

use crate::error::{HindsightError, Result};
use crate::provider::{canonicalize, tokenize_normalized};
use crate::temporal::temporal_score;
use crate::types::{
    BankExport, BankStats, Disposition, Entity, EntityLink, EntityNeighborhood, MemoryBank,
    MemoryEntityLink, MemoryKind, MemoryUnit, MentalModel, TemporalWindow,
};

/// Parameters for Arm 3 entity-graph spreading activation search.
pub struct GraphSearchParams<'a> {
    pub bank_id: &'a str,
    pub seed_names: &'a [String],
    pub query: &'a str,
    pub max_depth: usize,
    pub kinds: &'a [MemoryKind],
    pub tags: &'a [String],
    pub limit: usize,
}

/// SQLite-backed storage engine for Hindsight memory banks, FTS5 BM25 index,
/// vector embeddings, entity graph, and mental models.
pub struct SqliteStore {
    conn: Connection,
    /// Decoded embedding vectors per bank, so the semantic arm skips SQL and blob
    /// decoding once a bank is warm. Any insert or delete in a bank drops its entry.
    vector_cache: RefCell<HashMap<String, Arc<BankVectors>>>,
}

/// A bank's embeddings laid out in one contiguous `f32` arena (row i is
/// `data[offsets[i]..offsets[i+1]]`). Compared with one `Vec<f32>` per row, this
/// keeps the exact-scan dot product linear in memory and free of per-row pointer
/// chasing, which is what made the old layout slow at scale. Variable-length rows
/// are kept so a bank that mixed embedders (and therefore dimensions) stays correct.
struct BankVectors {
    data: Vec<f32>,
    offsets: Vec<usize>,
    ids: Vec<String>,
    kinds: Vec<MemoryKind>,
    tags: Vec<Vec<String>>,
    /// Embedder that produced each vector (`None` for rows written before provenance).
    models: Vec<Option<String>>,
}

impl BankVectors {
    fn len(&self) -> usize {
        self.ids.len()
    }

    fn row(&self, i: usize) -> &[f32] {
        &self.data[self.offsets[i]..self.offsets[i + 1]]
    }
}

/// Largest bank (in vectors) kept in the in-process cache; bigger banks scan SQL each recall.
const VECTOR_CACHE_CAP: usize = 200_000;

/// Minimum cosine similarity for the semantic arm to contribute a candidate.
pub const SEMANTIC_FLOOR: f32 = 0.02;

/// Result of the semantic arm: ranked hits plus a provenance mismatch count.
#[derive(Debug, Default)]
pub struct SemanticSearch {
    pub hits: Vec<(String, f32)>,
    /// Memories whose stored embedding came from a different model or dimension.
    pub mismatched: usize,
}

/// Numbered schema migrations, applied in order; `PRAGMA user_version` stores how
/// many have been applied. Version 0 is the original layout created by the baseline
/// DDL in `init_schema`.
const MIGRATIONS: &[&str] = &[
    // 1: document provenance, so re-ingesting a document can replace its old facts.
    "BEGIN;
     ALTER TABLE memories ADD COLUMN document_id TEXT;
     CREATE INDEX IF NOT EXISTS idx_memories_bank_document ON memories(bank_id, document_id);
     COMMIT;",
    // 2: embedder provenance per memory.
    "BEGIN;
     ALTER TABLE memories ADD COLUMN embed_model TEXT;
     ALTER TABLE memories ADD COLUMN embed_dims INTEGER;
     COMMIT;",
    // 3: one row per distinct edge. Older databases may hold duplicate edges, so the
    // survivor absorbs their support (weight bump) before the unique index is built.
    "BEGIN;
     UPDATE entity_links SET weight = MIN(2.0, weight + 0.1 * (
         SELECT COUNT(*) FROM entity_links c
         WHERE c.bank_id = entity_links.bank_id
           AND c.source_entity_id = entity_links.source_entity_id
           AND c.target_entity_id = entity_links.target_entity_id
           AND c.relation = entity_links.relation) - 0.1)
     WHERE rowid IN (
         SELECT MIN(rowid) FROM entity_links
         GROUP BY bank_id, source_entity_id, target_entity_id, relation);
     DELETE FROM entity_links WHERE rowid NOT IN (
         SELECT MIN(rowid) FROM entity_links
         GROUP BY bank_id, source_entity_id, target_entity_id, relation);
     CREATE UNIQUE INDEX IF NOT EXISTS idx_entity_links_edge
         ON entity_links(bank_id, source_entity_id, target_entity_id, relation);
     COMMIT;",
    // 4: indexable recency key. The temporal arm used to sort every in-range row by
    // COALESCE(occurred_end, occurred_start, mentioned_at), which no index can serve.
    // Persisting that expression lets (bank_id, effective_at) answer the passive-recency
    // path with a bounded index scan instead of a full sort.
    "BEGIN;
     ALTER TABLE memories ADD COLUMN effective_at TEXT;
     UPDATE memories SET effective_at = COALESCE(occurred_end, occurred_start, mentioned_at);
     CREATE INDEX IF NOT EXISTS idx_memories_bank_effective_at
         ON memories(bank_id, effective_at);
     COMMIT;",
];

/// Column list shared by every memory read, in `row_to_memory_raw` order.
const MEMORY_COLUMNS: &str = "id, bank_id, kind, content, context, occurred_start, occurred_end,
       mentioned_at, confidence, evidence_ids_json, tags_json, metadata_json,
       consolidated, created_at, document_id";

impl SqliteStore {
    /// Opens (or creates) a SQLite database at `path` and initializes the schema.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        let store = Self {
            conn,
            vector_cache: RefCell::new(HashMap::new()),
        };
        store.init_schema()?;
        Ok(store)
    }

    /// Opens an ephemeral in-memory SQLite database (ideal for tests).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let store = Self {
            conn,
            vector_cache: RefCell::new(HashMap::new()),
        };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<()> {
        let _: std::result::Result<String, _> =
            self.conn
                .query_row("PRAGMA journal_mode = WAL;", [], |r| r.get(0));
        self.conn.pragma_update(None, "foreign_keys", "ON")?;
        // WAL + NORMAL: commits no longer fsync per write. Recent commits may be lost
        // on an OS or power failure, but the database stays consistent.
        self.conn.pragma_update(None, "synchronous", "NORMAL")?;

        self.conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS banks (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                mission TEXT NOT NULL DEFAULT '',
                skepticism INTEGER NOT NULL DEFAULT 3,
                literalism INTEGER NOT NULL DEFAULT 3,
                empathy INTEGER NOT NULL DEFAULT 3,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,
                kind TEXT NOT NULL CHECK(kind IN ('world', 'experience', 'observation')),
                content TEXT NOT NULL,
                context TEXT,
                occurred_start TEXT,
                occurred_end TEXT,
                mentioned_at TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.9,
                evidence_ids_json TEXT NOT NULL DEFAULT '[]',
                tags_json TEXT NOT NULL DEFAULT '[]',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                embedding_blob BLOB,
                consolidated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_memories_bank_kind
                ON memories(bank_id, kind);
            CREATE INDEX IF NOT EXISTS idx_memories_bank_mentioned
                ON memories(bank_id, mentioned_at DESC);
            CREATE INDEX IF NOT EXISTS idx_memories_bank_consolidated
                ON memories(bank_id, consolidated);
            CREATE INDEX IF NOT EXISTS idx_memories_bank_content
                ON memories(bank_id, content);

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                content,
                context,
                content='memories',
                content_rowid='rowid',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, content, context)
                VALUES (new.rowid, new.content, COALESCE(new.context, ''));
            END;

            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, content, context)
                VALUES ('delete', old.rowid, old.content, COALESCE(old.context, ''));
            END;

            -- Only content/context changes touch the index. An UPDATE OF-everything
            -- trigger would re-index each row whenever an unrelated column flips
            -- (for example `consolidated` during consolidation).
            DROP TRIGGER IF EXISTS memories_au;
            CREATE TRIGGER memories_au AFTER UPDATE OF content, context ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, content, context)
                VALUES ('delete', old.rowid, old.content, COALESCE(old.context, ''));
                INSERT INTO memories_fts(rowid, content, context)
                VALUES (new.rowid, new.content, COALESCE(new.context, ''));
            END;

            CREATE TABLE IF NOT EXISTS entities (
                id TEXT PRIMARY KEY,
                bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                canonical_name TEXT NOT NULL,
                entity_type TEXT NOT NULL DEFAULT 'entity',
                summary TEXT,
                mention_count INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(bank_id, canonical_name)
            );

            CREATE INDEX IF NOT EXISTS idx_entities_bank_canon
                ON entities(bank_id, canonical_name);

            CREATE TABLE IF NOT EXISTS memory_entities (
                memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                PRIMARY KEY (memory_id, entity_id)
            );

            CREATE INDEX IF NOT EXISTS idx_memory_entities_entity
                ON memory_entities(entity_id);

            CREATE TABLE IF NOT EXISTS entity_links (
                id TEXT PRIMARY KEY,
                bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,
                source_entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                target_entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
                relation TEXT NOT NULL,
                memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
                weight REAL NOT NULL DEFAULT 1.0,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_entity_links_src
                ON entity_links(bank_id, source_entity_id);
            CREATE INDEX IF NOT EXISTS idx_entity_links_tgt
                ON entity_links(bank_id, target_entity_id);

            CREATE TABLE IF NOT EXISTS mental_models (
                id TEXT PRIMARY KEY,
                bank_id TEXT NOT NULL REFERENCES banks(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                source_query TEXT NOT NULL,
                content TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'summary',
                tags_json TEXT NOT NULL DEFAULT '[]',
                last_refreshed_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(bank_id, name)
            );
            "#,
        )?;
        // Pre-migration databases may predate the mental-model `kind` column.
        self.ensure_column(
            "mental_models",
            "kind",
            "kind TEXT NOT NULL DEFAULT 'summary'",
        )?;

        let applied: i64 = self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))?;
        let applied = applied.clamp(0, MIGRATIONS.len() as i64) as usize;
        for (version, sql) in MIGRATIONS.iter().enumerate().skip(applied) {
            self.conn.execute_batch(sql)?;
            self.conn
                .pragma_update(None, "user_version", (version + 1) as i64)?;
        }
        Ok(())
    }

    /// Number of the newest schema migration this build understands.
    pub fn schema_version() -> usize {
        MIGRATIONS.len()
    }

    /// Migration level currently applied to this database.
    pub fn applied_schema_version(&self) -> Result<usize> {
        let v: i64 = self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))?;
        Ok(v.max(0) as usize)
    }

    /// Adds a column to an existing table when an older schema is detected.
    fn ensure_column(&self, table: &str, column: &str, ddl: &str) -> Result<()> {
        let exists = {
            let mut stmt = self.conn.prepare(&format!("PRAGMA table_info({table})"))?;
            let mut rows = stmt.query([])?;
            let mut found = false;
            while let Some(row) = rows.next()? {
                let name: String = row.get(1)?;
                if name == column {
                    found = true;
                    break;
                }
            }
            found
        };
        if !exists {
            self.conn
                .execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {ddl}"))?;
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Transactions
    // -------------------------------------------------------------------------

    /// Begins a write transaction (no-op when one is already open on this connection).
    pub fn begin(&self) -> Result<()> {
        if !self.conn.is_autocommit() {
            return Ok(());
        }
        self.conn.execute_batch("BEGIN")?;
        Ok(())
    }

    /// Commits the open transaction (no-op when autocommit is active).
    pub fn commit(&self) -> Result<()> {
        if self.conn.is_autocommit() {
            return Ok(());
        }
        self.conn.execute_batch("COMMIT")?;
        Ok(())
    }

    /// Rolls back the open transaction (no-op when autocommit is active).
    pub fn rollback(&self) {
        if !self.conn.is_autocommit() {
            let _ = self.conn.execute_batch("ROLLBACK");
        }
        // Vectors loaded during an uncommitted transaction no longer match the
        // database after rollback.
        self.vector_cache.borrow_mut().clear();
    }

    // -------------------------------------------------------------------------
    // Banks
    // -------------------------------------------------------------------------

    pub fn create_bank(
        &self,
        id: &str,
        name: Option<&str>,
        mission: Option<&str>,
        disposition: Disposition,
    ) -> Result<MemoryBank> {
        if id.trim().is_empty() {
            return Err(HindsightError::InvalidInput(
                "bank id must not be empty".into(),
            ));
        }
        let now = Utc::now();
        let display_name = name.unwrap_or(id);
        let mission_str = mission.unwrap_or("");
        self.conn.execute(
            r#"
            INSERT INTO banks (id, name, mission, skepticism, literalism, empathy, created_at, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                mission = excluded.mission,
                skepticism = excluded.skepticism,
                literalism = excluded.literalism,
                empathy = excluded.empathy,
                updated_at = excluded.updated_at
            "#,
            params![
                id,
                display_name,
                mission_str,
                disposition.skepticism as i64,
                disposition.literalism as i64,
                disposition.empathy as i64,
                now.to_rfc3339(),
                now.to_rfc3339(),
            ],
        )?;
        self.get_bank(id)
    }

    pub fn ensure_bank(&self, id: &str) -> Result<MemoryBank> {
        match self.get_bank(id) {
            Ok(bank) => Ok(bank),
            Err(HindsightError::NotFound(_)) => {
                self.create_bank(id, Some(id), None, Disposition::default())
            }
            Err(e) => Err(e),
        }
    }

    pub fn get_bank(&self, id: &str) -> Result<MemoryBank> {
        let row = self
            .conn
            .query_row(
                "SELECT id, name, mission, skepticism, literalism, empathy, created_at, updated_at FROM banks WHERE id = ?1",
                params![id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, i64>(3)?,
                        r.get::<_, i64>(4)?,
                        r.get::<_, i64>(5)?,
                        r.get::<_, String>(6)?,
                        r.get::<_, String>(7)?,
                    ))
                },
            )
            .optional()?;

        let Some((id, name, mission, sk, lit, emp, created_s, updated_s)) = row else {
            return Err(HindsightError::NotFound(format!("memory bank '{id}'")));
        };

        Ok(MemoryBank {
            id,
            name,
            mission,
            disposition: Disposition::new(sk as u8, lit as u8, emp as u8),
            created_at: parse_dt(&created_s)?,
            updated_at: parse_dt(&updated_s)?,
        })
    }

    pub fn list_banks(&self) -> Result<Vec<MemoryBank>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, mission, skepticism, literalism, empathy, created_at, updated_at FROM banks ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, String>(6)?,
                r.get::<_, String>(7)?,
            ))
        })?;

        let mut banks = Vec::new();
        for row in rows {
            let (id, name, mission, sk, lit, emp, created_s, updated_s) = row?;
            banks.push(MemoryBank {
                id,
                name,
                mission,
                disposition: Disposition::new(sk as u8, lit as u8, emp as u8),
                created_at: parse_dt(&created_s)?,
                updated_at: parse_dt(&updated_s)?,
            });
        }
        Ok(banks)
    }

    pub fn delete_bank(&self, id: &str) -> Result<bool> {
        let affected = self
            .conn
            .execute("DELETE FROM banks WHERE id = ?1", params![id])?;
        self.vector_cache.borrow_mut().remove(id);
        Ok(affected > 0)
    }

    // -------------------------------------------------------------------------
    // Memories & Entities
    // -------------------------------------------------------------------------

    /// Inserts a memory. `embed_model` names the embedder that produced `embedding`
    /// so a later embedder change can be detected instead of silently degrading recall.
    pub fn insert_memory(
        &self,
        mem: &MemoryUnit,
        embedding: Option<&[f32]>,
        embed_model: Option<&str>,
    ) -> Result<()> {
        let evidence_json = serde_json::to_string(&mem.evidence_ids)?;
        let tags_json = serde_json::to_string(&mem.tags)?;
        let meta_json = serde_json::to_string(&mem.metadata)?;
        let blob = embedding.map(encode_f32_slice);
        let effective_at = mem
            .occurred_end
            .or(mem.occurred_start)
            .unwrap_or(mem.mentioned_at)
            .to_rfc3339();

        self.conn.execute(
            r#"
            INSERT INTO memories (
                id, bank_id, kind, content, context,
                occurred_start, occurred_end, mentioned_at,
                confidence, evidence_ids_json, tags_json, metadata_json,
                embedding_blob, consolidated, created_at, document_id, embed_model, embed_dims,
                effective_at
            )
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)
            "#,
            params![
                mem.id,
                mem.bank_id,
                mem.kind.as_str(),
                mem.content,
                mem.context,
                mem.occurred_start.map(|d| d.to_rfc3339()),
                mem.occurred_end.map(|d| d.to_rfc3339()),
                mem.mentioned_at.to_rfc3339(),
                mem.confidence,
                evidence_json,
                tags_json,
                meta_json,
                blob,
                if mem.consolidated { 1i64 } else { 0i64 },
                mem.created_at.to_rfc3339(),
                mem.document_id,
                embed_model,
                embedding.map(|e| e.len() as i64),
                effective_at,
            ],
        )?;
        self.vector_cache.borrow_mut().remove(&mem.bank_id);
        Ok(())
    }

    /// Replaces a memory's embedding and provenance (used by `reindex`).
    pub fn update_memory_embedding(
        &self,
        id: &str,
        embedding: &[f32],
        embed_model: &str,
    ) -> Result<()> {
        let bank: Option<String> = self
            .conn
            .query_row(
                "SELECT bank_id FROM memories WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()?;
        let Some(bank) = bank else {
            return Err(HindsightError::NotFound(format!("memory '{id}'")));
        };
        self.conn.execute(
            "UPDATE memories SET embedding_blob = ?1, embed_model = ?2, embed_dims = ?3 WHERE id = ?4",
            params![encode_f32_slice(embedding), embed_model, embedding.len() as i64, id],
        )?;
        self.vector_cache.borrow_mut().remove(&bank);
        Ok(())
    }

    /// Deletes one memory. Its entity memberships and graph edges cascade.
    pub fn delete_memory(&self, id: &str) -> Result<bool> {
        let bank: Option<String> = self
            .conn
            .query_row(
                "SELECT bank_id FROM memories WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()?;
        let Some(bank) = bank else {
            return Ok(false);
        };
        self.conn
            .execute("DELETE FROM memories WHERE id = ?1", params![id])?;
        self.vector_cache.borrow_mut().remove(&bank);
        Ok(true)
    }

    /// Deletes every fact retained under `document_id` in a bank.
    pub fn delete_memories_by_document(&self, bank_id: &str, document_id: &str) -> Result<usize> {
        let affected = self.conn.execute(
            "DELETE FROM memories WHERE bank_id = ?1 AND document_id = ?2",
            params![bank_id, document_id],
        )?;
        self.vector_cache.borrow_mut().remove(bank_id);
        Ok(affected)
    }

    /// Most recent memories in a bank, newest first.
    pub fn list_memories(
        &self,
        bank_id: &str,
        kinds: &[MemoryKind],
        limit: usize,
        offset: usize,
    ) -> Result<Vec<MemoryUnit>> {
        let mut bind: Vec<Box<dyn ToSql>> = vec![Box::new(bank_id.to_string())];
        let mut kind_sql = String::new();
        if !kinds.is_empty() {
            let placeholders = kinds
                .iter()
                .map(|k| {
                    bind.push(Box::new(k.as_str().to_string()));
                    format!("?{}", bind.len())
                })
                .collect::<Vec<_>>()
                .join(", ");
            kind_sql = format!(" AND kind IN ({placeholders})");
        }
        bind.push(Box::new(limit as i64));
        let limit_idx = bind.len();
        bind.push(Box::new(offset as i64));
        let sql = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories WHERE bank_id = ?1{kind_sql} ORDER BY mentioned_at DESC, id ASC LIMIT ?{limit_idx} OFFSET ?{}",
            bind.len()
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(
            params_from_iter(bind.iter().map(|b| b.as_ref())),
            row_to_memory_raw,
        )?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?.into_unit()?);
        }
        Ok(out)
    }

    /// Returns the id of an existing memory in `bank_id` whose content matches
    /// `content` exactly, used to skip duplicate retains.
    pub fn find_memory_id_by_content(
        &self,
        bank_id: &str,
        content: &str,
    ) -> Result<Option<String>> {
        let id: Option<String> = self
            .conn
            .query_row(
                "SELECT id FROM memories WHERE bank_id = ?1 AND content = ?2 LIMIT 1",
                params![bank_id, content],
                |r| r.get(0),
            )
            .optional()?;
        Ok(id)
    }

    pub fn upsert_entity(&self, bank_id: &str, name: &str, entity_type: &str) -> Result<Entity> {
        let canon = canonicalize(name);
        let now = Utc::now().to_rfc3339();
        let existing: Option<String> = self
            .conn
            .query_row(
                "SELECT id FROM entities WHERE bank_id = ?1 AND canonical_name = ?2",
                params![bank_id, canon],
                |r| r.get(0),
            )
            .optional()?;

        let id = if let Some(existing_id) = existing {
            self.conn.execute(
                "UPDATE entities SET mention_count = mention_count + 1, updated_at = ?1 WHERE id = ?2",
                params![now, existing_id],
            )?;
            existing_id
        } else {
            let new_id = Uuid::new_v4().to_string();
            self.conn.execute(
                r#"
                INSERT INTO entities (id, bank_id, name, canonical_name, entity_type, mention_count, created_at, updated_at)
                VALUES (?1, ?2, ?3, ?4, ?5, 1, ?6, ?7)
                "#,
                params![new_id, bank_id, name, canon, entity_type, now, now],
            )?;
            new_id
        };

        self.get_entity(&id)
    }

    pub fn get_entity(&self, id: &str) -> Result<Entity> {
        let row = self
            .conn
            .query_row(
                "SELECT id, bank_id, name, canonical_name, entity_type, summary, mention_count, created_at, updated_at FROM entities WHERE id = ?1",
                params![id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, Option<String>>(5)?,
                        r.get::<_, i64>(6)?,
                        r.get::<_, String>(7)?,
                        r.get::<_, String>(8)?,
                    ))
                },
            )
            .optional()?;

        let Some((id, bank_id, name, canonical_name, entity_type, summary, count, cr, up)) = row
        else {
            return Err(HindsightError::NotFound(format!("entity '{id}'")));
        };

        Ok(Entity {
            id,
            bank_id,
            name,
            canonical_name,
            entity_type,
            summary,
            mention_count: count.max(0) as u64,
            created_at: parse_dt(&cr)?,
            updated_at: parse_dt(&up)?,
        })
    }

    pub fn find_entity_by_name(&self, bank_id: &str, name: &str) -> Result<Option<Entity>> {
        let canon = canonicalize(name);
        let id: Option<String> = self
            .conn
            .query_row(
                "SELECT id FROM entities WHERE bank_id = ?1 AND canonical_name = ?2",
                params![bank_id, canon],
                |r| r.get(0),
            )
            .optional()?;
        match id {
            Some(eid) => Ok(Some(self.get_entity(&eid)?)),
            None => Ok(None),
        }
    }

    pub fn link_memory_entity(&self, memory_id: &str, entity_id: &str) -> Result<bool> {
        let inserted = self.conn.execute(
            "INSERT OR IGNORE INTO memory_entities (memory_id, entity_id) VALUES (?1, ?2)",
            params![memory_id, entity_id],
        )?;
        Ok(inserted > 0)
    }

    /// Records or strengthens an entity edge. Each distinct
    /// `(source, target, relation)` edge exists once; repeated observations raise its
    /// weight instead of adding rows, so hubs cannot multiply links without bound.
    /// Returns `true` when a new edge was created.
    pub fn insert_entity_link(
        &self,
        bank_id: &str,
        source_entity_id: &str,
        target_entity_id: &str,
        relation: &str,
        memory_id: &str,
        weight: f32,
    ) -> Result<bool> {
        if source_entity_id == target_entity_id {
            return Ok(false);
        }
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        let inserted = self.conn.execute(
            r#"
            INSERT OR IGNORE INTO entity_links (id, bank_id, source_entity_id, target_entity_id, relation, memory_id, weight, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            "#,
            params![
                id,
                bank_id,
                source_entity_id,
                target_entity_id,
                relation,
                memory_id,
                weight,
                now
            ],
        )?;
        if inserted > 0 {
            return Ok(true);
        }
        self.conn.execute(
            r#"
            UPDATE entity_links
            SET weight = MIN(2.0, weight + 0.1)
            WHERE bank_id = ?1 AND source_entity_id = ?2 AND target_entity_id = ?3 AND relation = ?4
            "#,
            params![bank_id, source_entity_id, target_entity_id, relation],
        )?;
        Ok(false)
    }

    /// Creates an entity or raises its mention count to at least `mention_count`,
    /// without incrementing on repeat imports.
    pub fn import_entity(
        &self,
        bank_id: &str,
        name: &str,
        entity_type: &str,
        summary: Option<&str>,
        mention_count: u64,
    ) -> Result<Entity> {
        let canon = canonicalize(name);
        let now = Utc::now().to_rfc3339();
        let new_id = Uuid::new_v4().to_string();
        self.conn.execute(
            r#"
            INSERT INTO entities (id, bank_id, name, canonical_name, entity_type, summary, mention_count, created_at, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?8)
            ON CONFLICT(bank_id, canonical_name) DO UPDATE SET
                summary = COALESCE(excluded.summary, summary),
                mention_count = MAX(mention_count, excluded.mention_count),
                updated_at = excluded.updated_at
            "#,
            params![
                new_id,
                bank_id,
                name,
                canon,
                entity_type,
                summary,
                mention_count.min(i64::MAX as u64) as i64,
                now
            ],
        )?;
        let id: String = self.conn.query_row(
            "SELECT id FROM entities WHERE bank_id = ?1 AND canonical_name = ?2",
            params![bank_id, canon],
            |r| r.get(0),
        )?;
        self.get_entity(&id)
    }

    pub fn get_memory(&self, id: &str) -> Result<MemoryUnit> {
        let row = self
            .conn
            .query_row(
                &format!("SELECT {MEMORY_COLUMNS} FROM memories WHERE id = ?1"),
                params![id],
                row_to_memory_raw,
            )
            .optional()?;

        let Some(raw) = row else {
            return Err(HindsightError::NotFound(format!("memory '{id}'")));
        };
        raw.into_unit()
    }

    pub fn get_entities_for_memory(&self, memory_id: &str) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT e.name
            FROM entities e
            JOIN memory_entities me ON me.entity_id = e.id
            WHERE me.memory_id = ?1
            ORDER BY e.mention_count DESC, e.name ASC
            "#,
        )?;
        let rows = stmt.query_map(params![memory_id], |r| r.get::<_, String>(0))?;
        let mut names = Vec::new();
        for row in rows {
            names.push(row?);
        }
        Ok(names)
    }

    pub fn list_unconsolidated_facts(
        &self,
        bank_id: &str,
        limit: usize,
    ) -> Result<Vec<MemoryUnit>> {
        self.list_unconsolidated_facts_page(bank_id, None, limit)
    }

    /// One page of unconsolidated facts in `(mentioned_at, id)` order. Pass the last
    /// row's `(mentioned_at, id)` as `after` to continue; keyset pagination keeps a
    /// multi-page consolidation pass from re-reading facts it has already handled.
    pub fn list_unconsolidated_facts_page(
        &self,
        bank_id: &str,
        after: Option<(&str, &str)>,
        limit: usize,
    ) -> Result<Vec<MemoryUnit>> {
        let mut sql = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories
             WHERE bank_id = ?1 AND kind IN ('world', 'experience') AND consolidated = 0"
        );
        let mut bind: Vec<Box<dyn ToSql>> = vec![Box::new(bank_id.to_string())];
        if let Some((ts, id)) = after {
            sql.push_str(" AND (mentioned_at > ?2 OR (mentioned_at = ?2 AND id > ?3))");
            bind.push(Box::new(ts.to_string()));
            bind.push(Box::new(id.to_string()));
        }
        bind.push(Box::new(limit as i64));
        sql.push_str(&format!(
            " ORDER BY mentioned_at ASC, id ASC LIMIT ?{}",
            bind.len()
        ));
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(
            params_from_iter(bind.iter().map(|b| b.as_ref())),
            row_to_memory_raw,
        )?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?.into_unit()?);
        }
        Ok(out)
    }

    /// Number of facts still waiting for consolidation.
    pub fn count_unconsolidated(&self, bank_id: &str) -> Result<u64> {
        let c: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE bank_id = ?1 AND kind IN ('world', 'experience') AND consolidated = 0",
            params![bank_id],
            |r| r.get(0),
        )?;
        Ok(c.max(0) as u64)
    }

    /// Ids and text of every memory in a bank (or all banks when `bank_id` is `None`),
    /// for re-embedding.
    pub fn list_memory_contents(&self, bank_id: Option<&str>) -> Result<Vec<(String, String)>> {
        let mut out = Vec::new();
        if let Some(bank_id) = bank_id {
            let mut stmt = self.conn.prepare(
                "SELECT id, content FROM memories WHERE bank_id = ?1 ORDER BY created_at, id",
            )?;
            let rows = stmt.query_map(params![bank_id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            for row in rows {
                out.push(row?);
            }
        } else {
            let mut stmt = self
                .conn
                .prepare("SELECT id, content FROM memories ORDER BY bank_id, created_at, id")?;
            let rows =
                stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
            for row in rows {
                out.push(row?);
            }
        }
        Ok(out)
    }

    pub fn list_memories_by_kind(
        &self,
        bank_id: &str,
        kind: MemoryKind,
        limit: usize,
    ) -> Result<Vec<MemoryUnit>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {MEMORY_COLUMNS} FROM memories
             WHERE bank_id = ?1 AND kind = ?2
             ORDER BY mentioned_at DESC
             LIMIT ?3"
        ))?;
        let rows = stmt.query_map(
            params![bank_id, kind.as_str(), limit as i64],
            row_to_memory_raw,
        )?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?.into_unit()?);
        }
        Ok(out)
    }

    pub fn mark_memories_consolidated(&self, ids: &[String]) -> Result<()> {
        for chunk in ids.chunks(500) {
            let placeholders = (1..=chunk.len())
                .map(|i| format!("?{i}"))
                .collect::<Vec<_>>()
                .join(", ");
            let sql = format!("UPDATE memories SET consolidated = 1 WHERE id IN ({placeholders})");
            self.conn
                .execute(&sql, params_from_iter(chunk.iter().map(String::as_str)))?;
        }
        Ok(())
    }

    /// Refines an existing consolidated observation in place: updates its text
    /// when supplied, unions evidence ids and source quotes, blends confidence,
    /// and refreshes the proof count instead of inserting a duplicate observation.
    pub fn refine_observation(
        &self,
        id: &str,
        new_content: Option<&str>,
        add_evidence: &[String],
        add_quotes: &[String],
        add_tags: &[String],
        new_confidence: f32,
    ) -> Result<()> {
        let mem = self.get_memory(id)?;
        let mut evidence = mem.evidence_ids.clone();
        for e in add_evidence {
            if !evidence.contains(e) {
                evidence.push(e.clone());
            }
        }

        let mut tags = mem.tags.clone();
        for tag in add_tags {
            if !tags.contains(tag) {
                tags.push(tag.clone());
            }
        }

        let mut metadata = mem.metadata.clone();
        let mut quotes: Vec<String> = metadata
            .get("evidence_quotes")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        for q in add_quotes {
            if !quotes.contains(q) {
                quotes.push(q.clone());
            }
        }

        metadata.insert("proof_count".to_string(), serde_json::json!(evidence.len()));
        metadata.insert(
            "evidence_quotes".to_string(),
            serde_json::to_value(&quotes)?,
        );
        metadata.insert(
            "last_refined_at".to_string(),
            serde_json::json!(Utc::now().to_rfc3339()),
        );

        // New evidence can lower as well as raise confidence; blend rather than
        // ratcheting the old value upward forever.
        let confidence = ((mem.confidence + new_confidence) / 2.0).clamp(0.0, 0.99);
        self.conn.execute(
            "UPDATE memories SET content = COALESCE(?1, content), evidence_ids_json = ?2, tags_json = ?3, metadata_json = ?4, confidence = ?5 WHERE id = ?6",
            params![
                new_content,
                serde_json::to_string(&evidence)?,
                serde_json::to_string(&tags)?,
                serde_json::to_string(&metadata)?,
                confidence,
                id,
            ],
        )?;
        if new_content.is_some() {
            self.vector_cache.borrow_mut().remove(mem.bank_id.as_str());
        }
        Ok(())
    }

    pub fn list_entities(&self, bank_id: &str, limit: usize) -> Result<Vec<Entity>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, bank_id, name, canonical_name, entity_type, summary, mention_count, created_at, updated_at
            FROM entities
            WHERE bank_id = ?1
            ORDER BY mention_count DESC, name ASC
            LIMIT ?2
            "#,
        )?;
        let rows = stmt.query_map(params![bank_id, limit as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, Option<String>>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, String>(7)?,
                r.get::<_, String>(8)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, bank_id, name, canonical_name, entity_type, summary, count, cr, up) = row?;
            out.push(Entity {
                id,
                bank_id,
                name,
                canonical_name,
                entity_type,
                summary,
                mention_count: count.max(0) as u64,
                created_at: parse_dt(&cr)?,
                updated_at: parse_dt(&up)?,
            });
        }
        Ok(out)
    }

    /// Returns neighborhood links and connected entities up to `max_depth` hops from `entity_name`.
    pub fn get_entity_neighborhood(
        &self,
        bank_id: &str,
        entity_name: &str,
        max_depth: usize,
    ) -> Result<EntityNeighborhood> {
        let seed = self
            .find_entity_by_name(bank_id, entity_name)?
            .ok_or_else(|| {
                HindsightError::NotFound(format!("entity '{entity_name}' in bank '{bank_id}'"))
            })?;

        let mut visited: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();
        visited.insert(seed.id.clone());
        queue.push_back((seed.id.clone(), 0));

        let mut edges = Vec::new();
        let mut seen_link_ids = HashSet::new();

        // Two indexed seeks instead of an OR over both endpoints, which would
        // otherwise scan the bank's whole link table per hop.
        let mut src_stmt = self.conn.prepare(
            r#"
            SELECT id, source_entity_id, target_entity_id, relation, memory_id
            FROM entity_links
            WHERE bank_id = ?1 AND source_entity_id = ?2
            "#,
        )?;
        let mut tgt_stmt = self.conn.prepare(
            r#"
            SELECT id, source_entity_id, target_entity_id, relation, memory_id
            FROM entity_links
            WHERE bank_id = ?1 AND target_entity_id = ?2
            "#,
        )?;

        while let Some((eid, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }
            let mut rows = Vec::new();
            let src_rows = src_stmt.query_map(params![bank_id, eid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })?;
            for row in src_rows {
                rows.push(row?);
            }
            let tgt_rows = tgt_stmt.query_map(params![bank_id, eid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })?;
            for row in tgt_rows {
                rows.push(row?);
            }

            for (lid, src_id, tgt_id, rel, mem_id) in rows {
                if !seen_link_ids.insert(lid) {
                    continue;
                }
                let src = self.get_entity(&src_id)?;
                let tgt = self.get_entity(&tgt_id)?;
                let neighbor_id = if src_id == eid {
                    tgt_id.clone()
                } else {
                    src_id.clone()
                };
                edges.push((src, rel, tgt, mem_id));
                if visited.insert(neighbor_id.clone()) {
                    queue.push_back((neighbor_id, depth + 1));
                }
            }
        }

        Ok((seed, edges))
    }

    // -------------------------------------------------------------------------
    // TEMPR 4-Arm Candidate Retrieval
    // -------------------------------------------------------------------------

    /// Arm 1: Dense Semantic Vector Similarity Search.
    ///
    /// Vectors come from a per-bank in-process cache after the first recall, so a
    /// warm bank costs one cosine pass and no SQL. Memories embedded by a different
    /// model than `query_model` (or with a different dimension) are skipped and counted.
    pub fn search_semantic(
        &self,
        bank_id: &str,
        query_vec: &[f32],
        query_model: &str,
        kinds: &[MemoryKind],
        tags: &[String],
        limit: usize,
    ) -> Result<SemanticSearch> {
        if query_vec.is_empty() || limit == 0 {
            return Ok(SemanticSearch::default());
        }
        let bv = self.bank_vectors(bank_id)?;
        let n = bv.len();
        if n == 0 {
            return Ok(SemanticSearch::default());
        }

        // Small banks stay on one thread. Larger ones split the contiguous arena
        // across cores; each worker keeps only its top-`limit`, so the merge is
        // tiny and ids are cloned only for the winners.
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .clamp(1, 16)
            .min(n);
        let threads = if n < 2048 { 1 } else { threads };

        let mut all: Vec<(usize, f32)> = Vec::new();
        let mut mismatched = 0usize;
        if threads <= 1 {
            let (mut hits, mism) =
                Self::score_range(&bv, query_vec, query_model, kinds, tags, 0, n);
            hits.sort_by(|a, b| b.1.total_cmp(&a.1));
            hits.truncate(limit);
            all = hits;
            mismatched = mism;
        } else {
            let chunk = n.div_ceil(threads);
            let partials: Vec<(Vec<(usize, f32)>, usize)> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for t in 0..threads {
                    let start = t * chunk;
                    let end = ((t + 1) * chunk).min(n);
                    if start >= end {
                        break;
                    }
                    let bv_ref = &bv;
                    handles.push(scope.spawn(move || {
                        let (mut hits, mism) = Self::score_range(
                            bv_ref,
                            query_vec,
                            query_model,
                            kinds,
                            tags,
                            start,
                            end,
                        );
                        hits.sort_by(|a, b| b.1.total_cmp(&a.1));
                        hits.truncate(limit);
                        (hits, mism)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("semantic scan worker panicked"))
                    .collect()
            });
            for (hits, mism) in partials {
                all.extend(hits);
                mismatched += mism;
            }
        }

        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.truncate(limit);
        Ok(SemanticSearch {
            hits: all
                .into_iter()
                .map(|(i, sim)| (bv.ids[i].clone(), sim))
                .collect(),
            mismatched,
        })
    }

    /// Returns the bank's cached vectors, loading them from SQL on first use.
    fn bank_vectors(&self, bank_id: &str) -> Result<Arc<BankVectors>> {
        if let Some(cached) = self.vector_cache.borrow().get(bank_id) {
            return Ok(Arc::clone(cached));
        }
        let loaded = Arc::new(self.load_bank_vectors(bank_id)?);
        if loaded.len() <= VECTOR_CACHE_CAP {
            self.vector_cache
                .borrow_mut()
                .insert(bank_id.to_string(), Arc::clone(&loaded));
        }
        Ok(loaded)
    }

    fn load_bank_vectors(&self, bank_id: &str) -> Result<BankVectors> {
        let mut stmt = self.conn.prepare(
            "SELECT id, kind, tags_json, embedding_blob, embed_model FROM memories WHERE bank_id = ?1 AND embedding_blob IS NOT NULL",
        )?;
        let rows = stmt.query_map(params![bank_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Vec<u8>>(3)?,
                r.get::<_, Option<String>>(4)?,
            ))
        })?;
        let mut bv = BankVectors {
            data: Vec::new(),
            offsets: vec![0],
            ids: Vec::new(),
            kinds: Vec::new(),
            tags: Vec::new(),
            models: Vec::new(),
        };
        for row in rows {
            let (id, kind_s, tags_json, blob, model) = row?;
            let Ok(kind) = kind_s.parse::<MemoryKind>() else {
                continue;
            };
            let vec = decode_f32_slice(&blob);
            bv.offsets.push(bv.data.len() + vec.len());
            bv.data.extend_from_slice(&vec);
            bv.ids.push(id);
            bv.kinds.push(kind);
            bv.tags
                .push(serde_json::from_str(&tags_json).unwrap_or_default());
            bv.models.push(model);
        }
        Ok(bv)
    }

    fn score_range(
        bv: &BankVectors,
        query_vec: &[f32],
        query_model: &str,
        kinds: &[MemoryKind],
        tags: &[String],
        start: usize,
        end: usize,
    ) -> (Vec<(usize, f32)>, usize) {
        let mut hits = Vec::new();
        let mut mismatched = 0usize;
        let qlen = query_vec.len();
        for i in start..end {
            if !matches_kind_filter(bv.kinds[i].as_str(), kinds) {
                continue;
            }
            if !tags.is_empty() && !tags.iter().any(|t| bv.tags[i].contains(t)) {
                continue;
            }
            // Rows from before provenance was recorded are trusted when their
            // dimension still matches; otherwise a different model's vectors
            // would be compared in the wrong vector space.
            let v = bv.row(i);
            let compatible = match &bv.models[i] {
                Some(model) => model == query_model && v.len() == qlen,
                None => v.len() == qlen,
            };
            if !compatible {
                mismatched += 1;
                continue;
            }
            let sim = Self::dot_f32(query_vec, v);
            if sim > SEMANTIC_FLOOR {
                hits.push((i, sim));
            }
        }
        (hits, mismatched)
    }

    /// Dot product with eight independent accumulator lanes. Vectors are
    /// L2-normalized, so this equals cosine similarity; the lanes keep the
    /// dependency chain short enough for the compiler to vectorize.
    #[inline]
    fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut a4 = 0.0f32;
        let mut a5 = 0.0f32;
        let mut a6 = 0.0f32;
        let mut a7 = 0.0f32;
        let chunks = n / 8;
        for c in 0..chunks {
            let i = c * 8;
            a0 = a[i].mul_add(b[i], a0);
            a1 = a[i + 1].mul_add(b[i + 1], a1);
            a2 = a[i + 2].mul_add(b[i + 2], a2);
            a3 = a[i + 3].mul_add(b[i + 3], a3);
            a4 = a[i + 4].mul_add(b[i + 4], a4);
            a5 = a[i + 5].mul_add(b[i + 5], a5);
            a6 = a[i + 6].mul_add(b[i + 6], a6);
            a7 = a[i + 7].mul_add(b[i + 7], a7);
        }
        let mut sum = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
        for i in (chunks * 8)..n {
            sum = a[i].mul_add(b[i], sum);
        }
        sum
    }

    /// Arm 2: Sparse Keyword Search via SQLite FTS5 BM25.
    pub fn search_bm25(
        &self,
        bank_id: &str,
        query: &str,
        kinds: &[MemoryKind],
        tags: &[String],
        limit: usize,
    ) -> Result<Vec<(String, f32)>> {
        let fts_query = build_fts5_query(query);
        if fts_query.is_empty() {
            return Ok(Vec::new());
        }

        // Push kind filters into the SQL so LIMIT applies to filtered rows.
        let mut bind: Vec<Box<dyn ToSql>> =
            vec![Box::new(bank_id.to_string()), Box::new(fts_query.clone())];
        let mut kind_placeholders = Vec::new();
        for kind in kinds {
            let idx = bind.len() + 1;
            kind_placeholders.push(format!("?{idx}"));
            bind.push(Box::new(kind.as_str().to_string()));
        }
        let kind_clause = if kind_placeholders.is_empty() {
            String::new()
        } else {
            format!("AND m.kind IN ({})", kind_placeholders.join(", "))
        };
        let tag_base = bind.len();
        let mut tag_placeholders = Vec::new();
        for (i, tag) in tags.iter().enumerate() {
            tag_placeholders.push(format!("?{}", tag_base + i + 1));
            bind.push(Box::new(tag.clone()));
        }
        let tag_clause = if tag_placeholders.is_empty() {
            String::new()
        } else {
            format!(
                "AND EXISTS (SELECT 1 FROM json_each(m.tags_json) jt WHERE jt.value IN ({}))",
                tag_placeholders.join(", ")
            )
        };
        let limit_idx = bind.len() + 1;
        bind.push(Box::new((limit * 3) as i64));

        let sql = format!(
            r#"
            SELECT m.id, m.kind, m.tags_json, -bm25(memories_fts) AS score
            FROM memories_fts
            JOIN memories m ON m.rowid = memories_fts.rowid
            WHERE m.bank_id = ?1 AND memories_fts MATCH ?2 {kind_clause} {tag_clause}
            ORDER BY score DESC
            LIMIT ?{limit_idx}
            "#
        );
        let mut stmt = self.conn.prepare(&sql)?;

        let rows = stmt.query_map(params_from_iter(bind.iter().map(|b| b.as_ref())), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, f64>(3)?,
            ))
        })?;

        let mut out = Vec::new();
        for row in rows {
            let (id, _kind_s, tags_json, _raw) = row?;
            if !matches_tags_filter(&tags_json, tags) {
                continue;
            }
            // bm25() returns a negative magnitude (better match = more negative).
            // Feeding the raw corpus-dependent magnitude into the reranker lets a
            // high-document-frequency token in one bank change another bank's
            // scores, so rank position is used instead: rank 1 maps to 1.0 and
            // later ranks decay toward 0.
            let rank = out.len() + 1;
            let norm_score = 1.0 / (1.0 + (rank as f32 - 1.0) * 0.15);
            out.push((id, norm_score));
            if out.len() >= limit {
                break;
            }
        }
        Ok(out)
    }

    /// Arm 3: Entity-Graph Spreading Activation Search.
    pub fn search_graph(&self, params: &GraphSearchParams<'_>) -> Result<Vec<(String, f32)>> {
        let GraphSearchParams {
            bank_id,
            seed_names,
            query,
            max_depth,
            kinds,
            tags,
            limit,
        } = *params;
        // Gather candidate canonical tokens from explicit entities + query tokens.
        let mut seed_canons: HashSet<String> = seed_names.iter().map(|s| canonicalize(s)).collect();
        for tok in tokenize_normalized(query) {
            if tok.len() >= 3 {
                seed_canons.insert(tok);
            }
        }
        if seed_canons.is_empty() {
            return Ok(Vec::new());
        }

        let mut entity_activation: HashMap<String, f32> = HashMap::new();
        let mut queue: VecDeque<(String, usize, f32)> = VecDeque::new();

        // Exact canonical matches resolve through the bank index. The whole-word
        // fallback (for seeds like "github actions" that only partially overlap an
        // entity name) scans at most a few thousand rows and activates at most
        // MAX_GRAPH_SEEDS entities, so hub names cannot fan the search out.
        const MAX_GRAPH_SEEDS: usize = 25;
        let seeds: Vec<&str> = seed_canons
            .iter()
            .take(MAX_GRAPH_SEEDS)
            .map(|s| s.as_str())
            .collect();
        let placeholders = (2..2 + seeds.len())
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let seed_sql = format!(
            "SELECT id, canonical_name FROM entities WHERE bank_id = ?1 AND canonical_name IN ({placeholders})"
        );
        let mut seed_stmt = self.conn.prepare(&seed_sql)?;
        let mut seed_bind: Vec<Box<dyn ToSql>> = vec![Box::new(bank_id.to_string())];
        for s in &seeds {
            seed_bind.push(Box::new(s.to_string()));
        }
        let exact_rows = seed_stmt.query_map(
            params_from_iter(seed_bind.iter().map(|b| b.as_ref())),
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
        )?;
        for row in exact_rows {
            let (eid, _) = row?;
            entity_activation.insert(eid.clone(), 1.0);
            queue.push_back((eid, 0, 1.0));
        }

        if entity_activation.is_empty() {
            let mut scan_stmt = self
                .conn
                .prepare("SELECT id, canonical_name FROM entities WHERE bank_id = ?1 LIMIT 5000")?;
            let scan_rows = scan_stmt.query_map(params![bank_id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            for row in scan_rows {
                let (eid, canon) = row?;
                let canon_words: HashSet<&str> = canon.split_whitespace().collect();
                let matched = seed_canons.iter().any(|s| {
                    // Whole-word containment in either direction. Substring checks are
                    // unsafe here: "service12" ⊂ "service123" would activate the wrong
                    // entity, and hash-based token noise would spread activation.
                    canon_words.contains(s.as_str())
                        || s.split_whitespace().all(|w| canon_words.contains(w))
                });
                if matched {
                    entity_activation.insert(eid.clone(), 0.7);
                    queue.push_back((eid, 0, 0.7));
                    if entity_activation.len() >= MAX_GRAPH_SEEDS {
                        break;
                    }
                }
            }
        }

        if queue.is_empty() {
            return Ok(Vec::new());
        }

        // Propagate activation across entity_links up to max_depth hops. Two indexed
        // seeks per node: an OR over both endpoints defeats index usage in SQLite.
        // Hub entities (people mentioned in thousands of facts) are bounded by a
        // per-node fan-out cap and a global expansion budget.
        const MAX_FAN_OUT: usize = 32;
        const MAX_EXPANSIONS: usize = 5_000;
        let mut src_stmt = self.conn.prepare(
            "SELECT target_entity_id, weight FROM entity_links WHERE bank_id = ?1 AND source_entity_id = ?2",
        )?;
        let mut tgt_stmt = self.conn.prepare(
            "SELECT source_entity_id, weight FROM entity_links WHERE bank_id = ?1 AND target_entity_id = ?2",
        )?;

        let mut expansions = 0usize;
        while let Some((eid, depth, act)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }
            expansions += 1;
            if expansions > MAX_EXPANSIONS {
                break;
            }
            let mut neighbors: Vec<(String, f64)> = Vec::new();
            let src_rows = src_stmt.query_map(params![bank_id, eid], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
            })?;
            for row in src_rows {
                neighbors.push(row?);
            }
            let tgt_rows = tgt_stmt.query_map(params![bank_id, eid], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
            })?;
            for row in tgt_rows {
                neighbors.push(row?);
            }
            neighbors.sort_by(|a, b| b.1.total_cmp(&a.1));
            neighbors.truncate(MAX_FAN_OUT);

            for (neighbor, weight) in neighbors {
                let next_act = act * 0.65 * (weight as f32).clamp(0.2, 1.5);
                if next_act > 0.15 {
                    let prev = entity_activation.get(&neighbor).copied().unwrap_or(0.0);
                    if next_act > prev {
                        entity_activation.insert(neighbor.clone(), next_act);
                        queue.push_back((neighbor, depth + 1, next_act));
                    }
                }
            }
        }

        // Accumulate entity activation onto linked memories in batched IN queries,
        // driven from memory_entities' entity index.
        let mut mem_scores: HashMap<String, f32> = HashMap::new();
        let activated: Vec<&String> = entity_activation.keys().collect();
        for chunk in activated.chunks(500) {
            let placeholders = (2..2 + chunk.len())
                .map(|i| format!("?{i}"))
                .collect::<Vec<_>>()
                .join(", ");
            let sql = format!(
                r#"
                SELECT me.entity_id, m.id, m.kind, m.tags_json
                FROM memory_entities me
                CROSS JOIN memories m ON m.id = me.memory_id
                WHERE me.entity_id IN ({placeholders}) AND m.bank_id = ?1
                "#
            );
            let mut bind: Vec<Box<dyn ToSql>> = vec![Box::new(bank_id.to_string())];
            for eid in chunk {
                bind.push(Box::new(eid.to_string()));
            }
            let mut mem_stmt = self.conn.prepare(&sql)?;
            let rows =
                mem_stmt.query_map(params_from_iter(bind.iter().map(|b| b.as_ref())), |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                    ))
                })?;
            for m in rows {
                let (eid, mid, kind_s, tags_json) = m?;
                if !matches_kind_filter(&kind_s, kinds) || !matches_tags_filter(&tags_json, tags) {
                    continue;
                }
                let act = entity_activation.get(&eid).copied().unwrap_or(0.0);
                let entry = mem_scores.entry(mid).or_insert(0.0);
                *entry += act;
            }
        }

        let mut ranked: Vec<(String, f32)> = mem_scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(limit);
        if let Some(max_s) = ranked.first().map(|x| x.1).filter(|&s| s > 1.0) {
            for (_, s) in &mut ranked {
                *s /= max_s;
            }
        }
        Ok(ranked)
    }

    /// Arm 4: Temporal Window & Recency Search.
    ///
    /// Bounded in SQL: with an explicit window only memories whose effective date
    /// falls within the window widened by the score-decay reach (56 days, below
    /// which `temporal_score` is 0 anyway) are read; without one, only the most
    /// recent rows are fetched and scored. RFC 3339 UTC timestamps compare
    /// lexicographically, so `COALESCE` date ranges are safe in SQL.
    pub fn search_temporal(
        &self,
        bank_id: &str,
        window: Option<&TemporalWindow>,
        anchor: DateTime<Utc>,
        kinds: &[MemoryKind],
        tags: &[String],
        limit: usize,
    ) -> Result<Vec<(String, f32)>> {
        // temporal_score >= 0.2 requires the memory to sit within 56 days of the
        // window; anything further can never contribute, so don't read it.
        const DECAY_REACH_DAYS: i64 = 56;
        const RECENCY_FLOOR: f32 = 0.2;
        // Recency floor of 0.2 corresponds to an age of 240 days at the 60-day
        // half-life; older memories contribute almost nothing to the fusion.
        const RECENCY_REACH_DAYS: i64 = 240;

        let mut sql = String::from(
            "SELECT id, kind, tags_json, occurred_start, occurred_end, mentioned_at
             FROM memories WHERE bank_id = ?1",
        );
        let mut bind: Vec<Box<dyn ToSql>> = vec![Box::new(bank_id.to_string())];
        if !kinds.is_empty() {
            let base = bind.len();
            let placeholders = (0..kinds.len())
                .map(|i| format!("?{}", base + i + 1))
                .collect::<Vec<_>>();
            for kind in kinds {
                bind.push(Box::new(kind.as_str().to_string()));
            }
            sql.push_str(&format!(" AND kind IN ({})", placeholders.join(", ")));
        }
        if !tags.is_empty() {
            let base = bind.len();
            let placeholders = (0..tags.len())
                .map(|i| format!("?{}", base + i + 1))
                .collect::<Vec<_>>();
            for tag in tags {
                bind.push(Box::new(tag.clone()));
            }
            sql.push_str(&format!(
                " AND EXISTS (SELECT 1 FROM json_each(tags_json) jt WHERE jt.value IN ({}))",
                placeholders.join(", ")
            ));
        }
        if let Some(w) = window {
            if let Some(start) = w.start {
                let lo = start
                    .checked_sub_signed(chrono::Duration::days(DECAY_REACH_DAYS))
                    .unwrap_or(start)
                    .to_rfc3339();
                let idx = bind.len() + 1;
                sql.push_str(&format!(" AND effective_at >= ?{idx}"));
                bind.push(Box::new(lo));
            }
            if let Some(end) = w.end {
                let hi = end
                    .checked_add_signed(chrono::Duration::days(DECAY_REACH_DAYS))
                    .unwrap_or(end)
                    .to_rfc3339();
                let idx = bind.len() + 1;
                sql.push_str(&format!(
                    " AND COALESCE(occurred_start, occurred_end, mentioned_at) <= ?{idx}"
                ));
                bind.push(Box::new(hi));
            }
        } else {
            let earliest = anchor
                .checked_sub_signed(chrono::Duration::days(RECENCY_REACH_DAYS))
                .unwrap_or(anchor)
                .to_rfc3339();
            let idx = bind.len() + 1;
            sql.push_str(&format!(" AND effective_at >= ?{idx}"));
            bind.push(Box::new(earliest));
        }
        bind.push(Box::new((limit * 3) as i64));
        sql.push_str(&format!(
            " ORDER BY effective_at DESC LIMIT ?{}",
            bind.len()
        ));

        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(bind.iter().map(|b| b.as_ref())), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, String>(5)?,
            ))
        })?;

        let mut scored = Vec::new();
        for row in rows {
            let (id, kind_s, tags_json, os_s, oe_s, ment_s) = row?;
            if !matches_kind_filter(&kind_s, kinds) || !matches_tags_filter(&tags_json, tags) {
                continue;
            }
            let os = os_s.as_deref().map(parse_dt).transpose()?;
            let oe = oe_s.as_deref().map(parse_dt).transpose()?;
            let ment = parse_dt(&ment_s)?;
            let score = temporal_score(os, oe, ment, window, anchor);
            if window.is_none() || score >= RECENCY_FLOOR {
                scored.push((id, score));
            }
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(limit);
        Ok(scored)
    }

    // -------------------------------------------------------------------------
    // Mental Models
    // -------------------------------------------------------------------------

    pub fn upsert_mental_model(&self, model: &MentalModel) -> Result<MentalModel> {
        if model.name.trim().is_empty() {
            return Err(HindsightError::InvalidInput(
                "mental model name must not be empty".into(),
            ));
        }
        let tags_json = serde_json::to_string(&model.tags)?;
        self.conn.execute(
            r#"
            INSERT INTO mental_models (id, bank_id, name, source_query, content, kind, tags_json, last_refreshed_at, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
            ON CONFLICT(bank_id, name) DO UPDATE SET
                source_query = excluded.source_query,
                content = excluded.content,
                kind = excluded.kind,
                tags_json = excluded.tags_json,
                last_refreshed_at = excluded.last_refreshed_at
            "#,
            params![
                model.id,
                model.bank_id,
                model.name,
                model.source_query,
                model.content,
                model.kind.as_str(),
                tags_json,
                model.last_refreshed_at.to_rfc3339(),
                model.created_at.to_rfc3339(),
            ],
        )?;
        self.get_mental_model(&model.bank_id, &model.name)
    }

    pub fn get_mental_model(&self, bank_id: &str, name: &str) -> Result<MentalModel> {
        let row = self
            .conn
            .query_row(
                "SELECT id, bank_id, name, source_query, content, kind, tags_json, last_refreshed_at, created_at FROM mental_models WHERE bank_id = ?1 AND name = ?2",
                params![bank_id, name],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, String>(6)?,
                        r.get::<_, String>(7)?,
                        r.get::<_, String>(8)?,
                    ))
                },
            )
            .optional()?;

        let Some((
            id,
            bank_id,
            name,
            source_query,
            content,
            kind_s,
            tags_json,
            refreshed_s,
            created_s,
        )) = row
        else {
            return Err(HindsightError::NotFound(format!(
                "mental model '{name}' in bank '{bank_id}'"
            )));
        };

        Ok(MentalModel {
            id,
            bank_id,
            name,
            source_query,
            content,
            kind: kind_s.parse().unwrap_or_default(),
            tags: serde_json::from_str(&tags_json)?,
            last_refreshed_at: parse_dt(&refreshed_s)?,
            created_at: parse_dt(&created_s)?,
        })
    }

    pub fn list_mental_models(&self, bank_id: &str) -> Result<Vec<MentalModel>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, bank_id, name, source_query, content, kind, tags_json, last_refreshed_at, created_at FROM mental_models WHERE bank_id = ?1 ORDER BY last_refreshed_at DESC",
        )?;
        let rows = stmt.query_map(params![bank_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, String>(6)?,
                r.get::<_, String>(7)?,
                r.get::<_, String>(8)?,
            ))
        })?;

        let mut out = Vec::new();
        for row in rows {
            let (
                id,
                bank_id,
                name,
                source_query,
                content,
                kind_s,
                tags_json,
                refreshed_s,
                created_s,
            ) = row?;
            out.push(MentalModel {
                id,
                bank_id,
                name,
                source_query,
                content,
                kind: kind_s.parse().unwrap_or_default(),
                tags: serde_json::from_str(&tags_json)?,
                last_refreshed_at: parse_dt(&refreshed_s)?,
                created_at: parse_dt(&created_s)?,
            });
        }
        Ok(out)
    }

    pub fn delete_mental_model(&self, bank_id: &str, name: &str) -> Result<bool> {
        let affected = self.conn.execute(
            "DELETE FROM mental_models WHERE bank_id = ?1 AND name = ?2",
            params![bank_id, name],
        )?;
        Ok(affected > 0)
    }

    // -------------------------------------------------------------------------
    // Stats & Export / Import
    // -------------------------------------------------------------------------

    pub fn stats(&self, bank_id: &str) -> Result<BankStats> {
        let _ = self.get_bank(bank_id)?;
        let count_kind = |kind: &str| -> Result<u64> {
            let c: i64 = self.conn.query_row(
                "SELECT COUNT(*) FROM memories WHERE bank_id = ?1 AND kind = ?2",
                params![bank_id, kind],
                |r| r.get(0),
            )?;
            Ok(c.max(0) as u64)
        };
        let unconsolidated: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE bank_id = ?1 AND kind IN ('world', 'experience') AND consolidated = 0",
            params![bank_id],
            |r| r.get(0),
        )?;
        let entity_count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM entities WHERE bank_id = ?1",
            params![bank_id],
            |r| r.get(0),
        )?;
        let link_count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM entity_links WHERE bank_id = ?1",
            params![bank_id],
            |r| r.get(0),
        )?;
        let mental_model_count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM mental_models WHERE bank_id = ?1",
            params![bank_id],
            |r| r.get(0),
        )?;

        Ok(BankStats {
            bank_id: bank_id.to_string(),
            world_count: count_kind("world")?,
            experience_count: count_kind("experience")?,
            observation_count: count_kind("observation")?,
            unconsolidated_count: unconsolidated.max(0) as u64,
            entity_count: entity_count.max(0) as u64,
            link_count: link_count.max(0) as u64,
            mental_model_count: mental_model_count.max(0) as u64,
        })
    }

    pub fn export_bank(&self, bank_id: &str) -> Result<BankExport> {
        let bank = self.get_bank(bank_id)?;
        let mut mem_stmt = self.conn.prepare(&format!(
            "SELECT {MEMORY_COLUMNS} FROM memories WHERE bank_id = ?1 ORDER BY created_at ASC"
        ))?;
        let mem_rows = mem_stmt.query_map(params![bank_id], row_to_memory_raw)?;
        let mut memories = Vec::new();
        for r in mem_rows {
            memories.push(r?.into_unit()?);
        }

        let mut ent_stmt = self.conn.prepare(
            "SELECT id, bank_id, name, canonical_name, entity_type, summary, mention_count, created_at, updated_at
             FROM entities
             WHERE bank_id = ?1
             ORDER BY mention_count DESC, name ASC",
        )?;
        let ent_rows = ent_stmt.query_map(params![bank_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, Option<String>>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, String>(7)?,
                r.get::<_, String>(8)?,
            ))
        })?;
        let mut entities = Vec::new();
        for row in ent_rows {
            let (id, bank_id, name, canonical_name, entity_type, summary, count, cr, up) = row?;
            entities.push(Entity {
                id,
                bank_id,
                name,
                canonical_name,
                entity_type,
                summary,
                mention_count: count.max(0) as u64,
                created_at: parse_dt(&cr)?,
                updated_at: parse_dt(&up)?,
            });
        }

        let mut link_stmt = self.conn.prepare(
            "SELECT id, bank_id, source_entity_id, target_entity_id, relation, memory_id, weight, created_at FROM entity_links WHERE bank_id = ?1",
        )?;
        let link_rows = link_stmt.query_map(params![bank_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, f64>(6)?,
                r.get::<_, String>(7)?,
            ))
        })?;
        let mut links = Vec::new();
        for row in link_rows {
            let (id, bank_id, src, tgt, rel, mem_id, weight, cr) = row?;
            links.push(EntityLink {
                id,
                bank_id,
                source_entity_id: src,
                target_entity_id: tgt,
                relation: rel,
                memory_id: mem_id,
                weight: weight as f32,
                created_at: parse_dt(&cr)?,
            });
        }

        let mental_models = self.list_mental_models(bank_id)?;

        let mut me_stmt = self.conn.prepare(
            "SELECT memory_id, entity_id FROM memory_entities me
             JOIN memories m ON m.id = me.memory_id
             WHERE m.bank_id = ?1",
        )?;
        let me_rows = me_stmt.query_map(params![bank_id], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        let mut memory_entities = Vec::new();
        for row in me_rows {
            let (memory_id, entity_id) = row?;
            memory_entities.push(MemoryEntityLink {
                memory_id,
                entity_id,
            });
        }

        Ok(BankExport {
            version: 2,
            exported_at: Utc::now(),
            bank,
            memories,
            entities,
            memory_entities,
            links,
            mental_models,
        })
    }
}

struct RawMemoryRow {
    id: String,
    bank_id: String,
    kind: String,
    content: String,
    context: Option<String>,
    occurred_start: Option<String>,
    occurred_end: Option<String>,
    mentioned_at: String,
    confidence: f64,
    evidence_ids_json: String,
    tags_json: String,
    metadata_json: String,
    consolidated: i64,
    created_at: String,
    document_id: Option<String>,
}

impl RawMemoryRow {
    fn into_unit(self) -> Result<MemoryUnit> {
        let kind: MemoryKind = self.kind.parse()?;
        let evidence_ids: Vec<String> = serde_json::from_str(&self.evidence_ids_json)?;
        let tags: Vec<String> = serde_json::from_str(&self.tags_json)?;
        let metadata: BTreeMap<String, serde_json::Value> =
            serde_json::from_str(&self.metadata_json)?;
        Ok(MemoryUnit {
            id: self.id,
            bank_id: self.bank_id,
            kind,
            content: self.content,
            context: self.context,
            occurred_start: self.occurred_start.as_deref().map(parse_dt).transpose()?,
            occurred_end: self.occurred_end.as_deref().map(parse_dt).transpose()?,
            mentioned_at: parse_dt(&self.mentioned_at)?,
            confidence: self.confidence as f32,
            evidence_ids,
            tags,
            metadata,
            consolidated: self.consolidated != 0,
            created_at: parse_dt(&self.created_at)?,
            document_id: self.document_id,
        })
    }
}

fn row_to_memory_raw(r: &rusqlite::Row<'_>) -> rusqlite::Result<RawMemoryRow> {
    Ok(RawMemoryRow {
        id: r.get(0)?,
        bank_id: r.get(1)?,
        kind: r.get(2)?,
        content: r.get(3)?,
        context: r.get(4)?,
        occurred_start: r.get(5)?,
        occurred_end: r.get(6)?,
        mentioned_at: r.get(7)?,
        confidence: r.get(8)?,
        evidence_ids_json: r.get(9)?,
        tags_json: r.get(10)?,
        metadata_json: r.get(11)?,
        consolidated: r.get(12)?,
        created_at: r.get(13)?,
        document_id: r.get(14)?,
    })
}

fn parse_dt(s: &str) -> Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .map(|d| d.with_timezone(&Utc))
        .map_err(|e| HindsightError::InvalidInput(format!("invalid timestamp '{s}': {e}")))
}

fn encode_f32_slice(slice: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(slice.len() * 4);
    for &f in slice {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    bytes
}

fn decode_f32_slice(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn matches_kind_filter(kind_s: &str, kinds: &[MemoryKind]) -> bool {
    kinds.is_empty() || kinds.iter().any(|k| k.as_str() == kind_s)
}

fn matches_tags_filter(tags_json: &str, filter_tags: &[String]) -> bool {
    if filter_tags.is_empty() {
        return true;
    }
    let mem_tags: Vec<String> = serde_json::from_str(tags_json).unwrap_or_default();
    filter_tags.iter().any(|t| mem_tags.contains(t))
}

fn build_fts5_query(query: &str) -> String {
    let tokens = tokenize_normalized(query);
    if tokens.is_empty() {
        return String::new();
    }
    let mut terms = Vec::new();
    for t in tokens {
        let clean = t.replace('"', "");
        if matches!(
            clean.as_str(),
            "the"
                | "and"
                | "for"
                | "with"
                | "why"
                | "what"
                | "how"
                | "who"
                | "when"
                | "where"
                | "did"
                | "does"
                | "was"
                | "were"
                | "are"
                | "is"
                | "in"
                | "on"
                | "at"
                | "to"
                | "of"
                | "from"
                | "by"
                | "an"
                | "or"
        ) {
            continue;
        }
        terms.push(format!("\"{clean}\""));
        if clean.len() >= 7 {
            let stem_prefix: String = clean.chars().take(6).collect();
            terms.push(format!("\"{stem_prefix}\"*"));
        }
    }
    terms.join(" OR ")
}
