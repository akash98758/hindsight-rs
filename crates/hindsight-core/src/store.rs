use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::Path;

use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use uuid::Uuid;

use crate::error::{HindsightError, Result};
use crate::provider::{canonicalize, cosine_similarity, tokenize_normalized};
use crate::temporal::temporal_score;
use crate::types::{
    BankExport, BankStats, Disposition, Entity, EntityLink, EntityNeighborhood, MemoryBank,
    MemoryKind, MemoryUnit, MentalModel, TemporalWindow,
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
}

impl SqliteStore {
    /// Opens (or creates) a SQLite database at `path` and initializes the schema.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    /// Opens an ephemeral in-memory SQLite database (ideal for tests).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<()> {
        let _: std::result::Result<String, _> =
            self.conn
                .query_row("PRAGMA journal_mode = WAL;", [], |r| r.get(0));
        self.conn.pragma_update(None, "foreign_keys", "ON")?;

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

            CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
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
        self.ensure_column(
            "mental_models",
            "kind",
            "kind TEXT NOT NULL DEFAULT 'summary'",
        )?;
        Ok(())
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
    // Banks
    // -------------------------------------------------------------------------

    pub fn create_bank(
        &self,
        id: &str,
        name: Option<&str>,
        mission: Option<&str>,
        disposition: Disposition,
    ) -> Result<MemoryBank> {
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
        Ok(affected > 0)
    }

    // -------------------------------------------------------------------------
    // Memories & Entities
    // -------------------------------------------------------------------------

    pub fn insert_memory(&self, mem: &MemoryUnit, embedding: Option<&[f32]>) -> Result<()> {
        let evidence_json = serde_json::to_string(&mem.evidence_ids)?;
        let tags_json = serde_json::to_string(&mem.tags)?;
        let meta_json = serde_json::to_string(&mem.metadata)?;
        let blob = embedding.map(encode_f32_slice);

        self.conn.execute(
            r#"
            INSERT INTO memories (
                id, bank_id, kind, content, context,
                occurred_start, occurred_end, mentioned_at,
                confidence, evidence_ids_json, tags_json, metadata_json,
                embedding_blob, consolidated, created_at
            )
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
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
            ],
        )?;
        Ok(())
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

    pub fn link_memory_entity(&self, memory_id: &str, entity_id: &str) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO memory_entities (memory_id, entity_id) VALUES (?1, ?2)",
            params![memory_id, entity_id],
        )?;
        Ok(())
    }

    pub fn insert_entity_link(
        &self,
        bank_id: &str,
        source_entity_id: &str,
        target_entity_id: &str,
        relation: &str,
        memory_id: &str,
        weight: f32,
    ) -> Result<()> {
        if source_entity_id == target_entity_id {
            return Ok(());
        }
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            r#"
            INSERT INTO entity_links (id, bank_id, source_entity_id, target_entity_id, relation, memory_id, weight, created_at)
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
        Ok(())
    }

    pub fn get_memory(&self, id: &str) -> Result<MemoryUnit> {
        let row = self
            .conn
            .query_row(
                r#"
                SELECT id, bank_id, kind, content, context, occurred_start, occurred_end,
                       mentioned_at, confidence, evidence_ids_json, tags_json, metadata_json,
                       consolidated, created_at
                FROM memories WHERE id = ?1
                "#,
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
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, bank_id, kind, content, context, occurred_start, occurred_end,
                   mentioned_at, confidence, evidence_ids_json, tags_json, metadata_json,
                   consolidated, created_at
            FROM memories
            WHERE bank_id = ?1 AND kind IN ('world', 'experience') AND consolidated = 0
            ORDER BY mentioned_at ASC
            LIMIT ?2
            "#,
        )?;
        let rows = stmt.query_map(params![bank_id, limit as i64], row_to_memory_raw)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?.into_unit()?);
        }
        Ok(out)
    }

    pub fn list_memories_by_kind(
        &self,
        bank_id: &str,
        kind: MemoryKind,
        limit: usize,
    ) -> Result<Vec<MemoryUnit>> {
        let mut stmt = self.conn.prepare(
            r#"
            SELECT id, bank_id, kind, content, context, occurred_start, occurred_end,
                   mentioned_at, confidence, evidence_ids_json, tags_json, metadata_json,
                   consolidated, created_at
            FROM memories
            WHERE bank_id = ?1 AND kind = ?2
            ORDER BY mentioned_at DESC
            LIMIT ?3
            "#,
        )?;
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
        for id in ids {
            self.conn.execute(
                "UPDATE memories SET consolidated = 1 WHERE id = ?1",
                params![id],
            )?;
        }
        Ok(())
    }

    /// Refines an existing consolidated observation in place: unions evidence ids and
    /// source quotes, raises confidence, and refreshes the proof count instead of
    /// inserting a duplicate observation.
    pub fn refine_observation(
        &self,
        id: &str,
        add_evidence: &[String],
        add_quotes: &[String],
        new_confidence: f32,
    ) -> Result<()> {
        let mem = self.get_memory(id)?;
        let mut evidence = mem.evidence_ids.clone();
        for e in add_evidence {
            if !evidence.contains(e) {
                evidence.push(e.clone());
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

        let confidence = mem.confidence.max(new_confidence).min(0.99);
        self.conn.execute(
            "UPDATE memories SET evidence_ids_json = ?1, metadata_json = ?2, confidence = ?3 WHERE id = ?4",
            params![
                serde_json::to_string(&evidence)?,
                serde_json::to_string(&metadata)?,
                confidence,
                id,
            ],
        )?;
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

        while let Some((eid, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }
            let mut stmt = self.conn.prepare(
                r#"
                SELECT id, source_entity_id, target_entity_id, relation, memory_id
                FROM entity_links
                WHERE bank_id = ?1 AND (source_entity_id = ?2 OR target_entity_id = ?2)
                "#,
            )?;
            let rows = stmt.query_map(params![bank_id, eid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                ))
            })?;

            for row in rows {
                let (lid, src_id, tgt_id, rel, mem_id) = row?;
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
    pub fn search_semantic(
        &self,
        bank_id: &str,
        query_vec: &[f32],
        kinds: &[MemoryKind],
        tags: &[String],
        limit: usize,
    ) -> Result<Vec<(String, f32)>> {
        if query_vec.is_empty() {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare(
            "SELECT id, kind, tags_json, embedding_blob FROM memories WHERE bank_id = ?1 AND embedding_blob IS NOT NULL",
        )?;
        let rows = stmt.query_map(params![bank_id], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Vec<u8>>(3)?,
            ))
        })?;

        let mut scored = Vec::new();
        for row in rows {
            let (id, kind_s, tags_json, blob) = row?;
            if !matches_kind_filter(&kind_s, kinds) {
                continue;
            }
            if !matches_tags_filter(&tags_json, tags) {
                continue;
            }
            let vec = decode_f32_slice(&blob);
            let sim = cosine_similarity(query_vec, &vec);
            if sim > 0.02 {
                scored.push((id, sim));
            }
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(limit);
        Ok(scored)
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

        let mut stmt = self.conn.prepare(
            r#"
            SELECT m.id, m.kind, m.tags_json, -bm25(memories_fts) AS score
            FROM memories_fts
            JOIN memories m ON m.rowid = memories_fts.rowid
            WHERE m.bank_id = ?1 AND memories_fts MATCH ?2
            ORDER BY score DESC
            LIMIT ?3
            "#,
        )?;

        let rows = stmt.query_map(params![bank_id, fts_query, (limit * 3) as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, f64>(3)?,
            ))
        })?;

        let mut out = Vec::new();
        for row in rows {
            let (id, kind_s, tags_json, score) = row?;
            if !matches_kind_filter(&kind_s, kinds) || !matches_tags_filter(&tags_json, tags) {
                continue;
            }
            // Convert positive BM25 magnitude into bounded (0, 1] score.
            let norm_score =
                ((score.max(0.0) as f32) / (1.0 + score.max(0.0) as f32)).clamp(0.0, 1.0);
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

        let mut stmt = self
            .conn
            .prepare("SELECT id, canonical_name FROM entities WHERE bank_id = ?1")?;
        let entity_rows = stmt.query_map(params![bank_id], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;

        let mut entity_activation: HashMap<String, f32> = HashMap::new();
        let mut queue: VecDeque<(String, usize, f32)> = VecDeque::new();

        for row in entity_rows {
            let (eid, canon) = row?;
            let exact = seed_canons.contains(&canon);
            let partial = !exact
                && seed_canons
                    .iter()
                    .any(|s| canon.contains(s.as_str()) || s.contains(canon.as_str()));
            if exact || partial {
                let score = if exact { 1.0 } else { 0.7 };
                entity_activation.insert(eid.clone(), score);
                queue.push_back((eid, 0, score));
            }
        }

        if queue.is_empty() {
            return Ok(Vec::new());
        }

        // Propagate activation across entity_links up to max_depth hops.
        let mut link_stmt = self.conn.prepare(
            r#"
            SELECT source_entity_id, target_entity_id, weight
            FROM entity_links
            WHERE bank_id = ?1 AND (source_entity_id = ?2 OR target_entity_id = ?2)
            "#,
        )?;

        while let Some((eid, depth, act)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }
            let links = link_stmt.query_map(params![bank_id, eid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, f64>(2)?,
                ))
            })?;
            for link in links {
                let (src, tgt, weight) = link?;
                let neighbor = if src == eid { tgt } else { src };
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

        // Accumulate entity activation scores onto linked memories.
        let mut mem_scores: HashMap<String, f32> = HashMap::new();
        let mut mem_stmt = self.conn.prepare(
            r#"
            SELECT m.id, m.kind, m.tags_json
            FROM memory_entities me
            JOIN memories m ON m.id = me.memory_id
            WHERE me.entity_id = ?1 AND m.bank_id = ?2
            "#,
        )?;

        for (eid, act) in entity_activation {
            let mems = mem_stmt.query_map(params![eid, bank_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?;
            for m in mems {
                let (mid, kind_s, tags_json) = m?;
                if !matches_kind_filter(&kind_s, kinds) || !matches_tags_filter(&tags_json, tags) {
                    continue;
                }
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
    pub fn search_temporal(
        &self,
        bank_id: &str,
        window: Option<&TemporalWindow>,
        anchor: DateTime<Utc>,
        kinds: &[MemoryKind],
        tags: &[String],
        limit: usize,
    ) -> Result<Vec<(String, f32)>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, kind, tags_json, occurred_start, occurred_end, mentioned_at FROM memories WHERE bank_id = ?1",
        )?;
        let rows = stmt.query_map(params![bank_id], |r| {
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
            if window.is_none() || score >= 0.2 {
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
                model.kind,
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
            kind,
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
            kind,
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
            let (id, bank_id, name, source_query, content, kind, tags_json, refreshed_s, created_s) =
                row?;
            out.push(MentalModel {
                id,
                bank_id,
                name,
                source_query,
                content,
                kind,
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
        let mut mem_stmt = self.conn.prepare(
            r#"
            SELECT id, bank_id, kind, content, context, occurred_start, occurred_end,
                   mentioned_at, confidence, evidence_ids_json, tags_json, metadata_json,
                   consolidated, created_at
            FROM memories WHERE bank_id = ?1 ORDER BY created_at ASC
            "#,
        )?;
        let mem_rows = mem_stmt.query_map(params![bank_id], row_to_memory_raw)?;
        let mut memories = Vec::new();
        for r in mem_rows {
            memories.push(r?.into_unit()?);
        }

        let entities = self.list_entities(bank_id, 100_000)?;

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

        Ok(BankExport {
            version: 1,
            exported_at: Utc::now(),
            bank,
            memories,
            entities,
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
            terms.push(format!("{stem_prefix}*"));
        }
    }
    terms.join(" OR ")
}
