use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use chrono::Utc;
use serde_json::json;
use uuid::Uuid;

use crate::error::Result;
use crate::provider::{
    Embedder, HeuristicLlm, LlmProvider, LocalHashEmbedder, OpenAiEmbedder, OpenAiLlm, canonicalize,
};
use crate::retrieval::execute_tempr_recall;
use crate::store::SqliteStore;
use crate::types::{
    BankExport, BankStats, Citation, ConsolidateResult, Disposition, Entity, EntityNeighborhood,
    MemoryBank, MemoryKind, MemoryUnit, MentalModel, RecallRequest, RecallResult, ReflectRequest,
    ReflectResult, RetainItem, RetainResult,
};

/// Main coordinator for Hindsight's biomimetic agent memory operations:
/// `retain`, `recall`, `reflect`, `consolidate`, and `mental_models`.
pub struct HindsightEngine {
    store: SqliteStore,
    embedder: Box<dyn Embedder>,
    llm: Box<dyn LlmProvider>,
}

impl HindsightEngine {
    /// Creates an engine backed by a SQLite file at `db_path` using offline local providers.
    pub fn open_local(db_path: impl AsRef<Path>) -> Result<Self> {
        let store = SqliteStore::open(db_path)?;
        Ok(Self {
            store,
            embedder: Box::new(LocalHashEmbedder::default()),
            llm: Box::new(HeuristicLlm),
        })
    }

    /// Creates an in-memory engine with offline local providers (useful for tests/embedded use).
    pub fn open_in_memory() -> Result<Self> {
        let store = SqliteStore::open_in_memory()?;
        Ok(Self {
            store,
            embedder: Box::new(LocalHashEmbedder::default()),
            llm: Box::new(HeuristicLlm),
        })
    }

    /// Creates an engine with custom `Embedder` and `LlmProvider` implementations.
    pub fn with_providers(
        store: SqliteStore,
        embedder: Box<dyn Embedder>,
        llm: Box<dyn LlmProvider>,
    ) -> Self {
        Self {
            store,
            embedder,
            llm,
        }
    }

    /// Builds an OpenAI-compatible provider pair from environment variables or explicit overrides,
    /// falling back to local providers when API key is absent.
    pub fn open_auto(db_path: impl AsRef<Path>, prefer_openai: bool) -> Result<Self> {
        let store = SqliteStore::open(db_path)?;
        if prefer_openai
            && let Ok(api_key) =
                std::env::var("HINDSIGHT_API_KEY").or_else(|_| std::env::var("OPENAI_API_KEY"))
        {
            let base_url = std::env::var("HINDSIGHT_BASE_URL")
                .or_else(|_| std::env::var("OPENAI_BASE_URL"))
                .unwrap_or_else(|_| "https://api.openai.com/v1".to_string());
            let chat_model =
                std::env::var("HINDSIGHT_LLM_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_string());
            let embed_model = std::env::var("HINDSIGHT_EMBED_MODEL")
                .unwrap_or_else(|_| "text-embedding-3-small".to_string());

            return Ok(Self {
                store,
                embedder: Box::new(OpenAiEmbedder::new(&base_url, &api_key, embed_model, 1536)),
                llm: Box::new(OpenAiLlm::new(&base_url, &api_key, chat_model)),
            });
        }

        Ok(Self {
            store,
            embedder: Box::new(LocalHashEmbedder::default()),
            llm: Box::new(HeuristicLlm),
        })
    }

    pub fn provider_name(&self) -> &str {
        self.llm.name()
    }

    pub fn store(&self) -> &SqliteStore {
        &self.store
    }

    // -------------------------------------------------------------------------
    // Memory Bank Lifecycle
    // -------------------------------------------------------------------------

    pub fn create_bank(
        &self,
        id: &str,
        name: Option<&str>,
        mission: Option<&str>,
        disposition: Disposition,
    ) -> Result<MemoryBank> {
        self.store.create_bank(id, name, mission, disposition)
    }

    pub fn get_bank(&self, id: &str) -> Result<MemoryBank> {
        self.store.get_bank(id)
    }

    pub fn list_banks(&self) -> Result<Vec<MemoryBank>> {
        self.store.list_banks()
    }

    pub fn delete_bank(&self, id: &str) -> Result<bool> {
        self.store.delete_bank(id)
    }

    // -------------------------------------------------------------------------
    // Core Operation 1: RETAIN
    // -------------------------------------------------------------------------

    /// Ingests raw text/experiences into a bank: decomposes content into atomic
    /// World/Experience facts, embeds them, resolves named entities, and builds entity-graph links.
    pub fn retain(&self, bank_id: &str, item: RetainItem) -> Result<RetainResult> {
        self.retain_batch(bank_id, vec![item])
    }

    pub fn retain_batch(&self, bank_id: &str, items: Vec<RetainItem>) -> Result<RetainResult> {
        let bank = self.store.ensure_bank(bank_id)?;
        let mission = if bank.mission.is_empty() {
            None
        } else {
            Some(bank.mission.as_str())
        };

        let mut created_units = Vec::new();
        let mut total_entities_linked = 0usize;
        let mut total_links_created = 0usize;

        for item in items {
            if item.content.trim().is_empty() {
                continue;
            }
            let anchor = item.timestamp.unwrap_or_else(Utc::now);
            let extracted = self.llm.extract_facts(
                &item.content,
                item.context.as_deref(),
                mission,
                anchor,
                item.kind_override,
            )?;

            if extracted.is_empty() {
                continue;
            }

            let texts: Vec<&str> = extracted.iter().map(|f| f.content.as_str()).collect();
            let embeddings = self.embedder.embed(&texts)?;

            for (fact, emb) in extracted.into_iter().zip(embeddings) {
                let mem_id = Uuid::new_v4().to_string();
                let unit = MemoryUnit {
                    id: mem_id.clone(),
                    bank_id: bank_id.to_string(),
                    kind: fact.kind,
                    content: fact.content,
                    context: item.context.clone(),
                    occurred_start: fact.occurred_start.or(item.timestamp),
                    occurred_end: fact.occurred_end.or(item.timestamp),
                    mentioned_at: anchor,
                    confidence: fact.confidence,
                    evidence_ids: Vec::new(),
                    tags: item.tags.clone(),
                    metadata: item.metadata.clone(),
                    consolidated: false,
                    created_at: Utc::now(),
                };

                self.store.insert_memory(&unit, Some(&emb))?;

                // Upsert entities and link to memory
                let mut canon_to_entity_id: HashMap<String, String> = HashMap::new();
                for ent in &fact.entities {
                    let stored_ent =
                        self.store
                            .upsert_entity(bank_id, &ent.name, &ent.entity_type)?;
                    self.store.link_memory_entity(&mem_id, &stored_ent.id)?;
                    canon_to_entity_id.insert(stored_ent.canonical_name.clone(), stored_ent.id);
                    total_entities_linked += 1;
                }

                // Insert relationship edges in entity graph
                for link in &fact.links {
                    let src_id =
                        if let Some(id) = canon_to_entity_id.get(&canonicalize(&link.source)) {
                            id.clone()
                        } else {
                            let ent = self.store.upsert_entity(bank_id, &link.source, "entity")?;
                            self.store.link_memory_entity(&mem_id, &ent.id)?;
                            canon_to_entity_id.insert(ent.canonical_name.clone(), ent.id.clone());
                            ent.id
                        };
                    let tgt_id =
                        if let Some(id) = canon_to_entity_id.get(&canonicalize(&link.target)) {
                            id.clone()
                        } else {
                            let ent = self.store.upsert_entity(bank_id, &link.target, "entity")?;
                            self.store.link_memory_entity(&mem_id, &ent.id)?;
                            canon_to_entity_id.insert(ent.canonical_name.clone(), ent.id.clone());
                            ent.id
                        };
                    self.store.insert_entity_link(
                        bank_id,
                        &src_id,
                        &tgt_id,
                        &link.relation,
                        &mem_id,
                        1.0,
                    )?;
                    total_links_created += 1;
                }

                created_units.push(unit);
            }
        }

        Ok(RetainResult {
            bank_id: bank_id.to_string(),
            memories_created: created_units.len(),
            entities_linked: total_entities_linked,
            links_created: total_links_created,
            facts: created_units,
        })
    }

    // -------------------------------------------------------------------------
    // Core Operation 2: RECALL (TEMPR + RRF + Rerank)
    // -------------------------------------------------------------------------

    pub fn recall(&self, req: RecallRequest) -> Result<RecallResult> {
        let _ = self.store.get_bank(&req.bank_id)?;
        execute_tempr_recall(&self.store, self.embedder.as_ref(), &req, Utc::now())
    }

    // -------------------------------------------------------------------------
    // Core Operation 3: CONSOLIDATE (Facts + Experiences -> Observations)
    // -------------------------------------------------------------------------

    pub fn consolidate(&self, bank_id: &str) -> Result<ConsolidateResult> {
        let bank = self.store.get_bank(bank_id)?;
        let facts = self.store.list_unconsolidated_facts(bank_id, 200)?;
        if facts.is_empty() {
            return Ok(ConsolidateResult {
                bank_id: bank_id.to_string(),
                facts_processed: 0,
                observations_created: 0,
                observations_updated: 0,
            });
        }

        let existing_observations =
            self.store
                .list_memories_by_kind(bank_id, MemoryKind::Observation, 200)?;
        let generated = self
            .llm
            .consolidate(&bank, &facts, &existing_observations)?;

        let mut observations_created = 0usize;
        let mut observations_updated = 0usize;

        if !generated.is_empty() {
            let texts: Vec<&str> = generated.iter().map(|o| o.content.as_str()).collect();
            let embeddings = self.embedder.embed(&texts)?;

            let fact_content: HashMap<&str, &str> = facts
                .iter()
                .map(|f| (f.id.as_str(), f.content.as_str()))
                .collect();

            for (obs, emb) in generated.into_iter().zip(embeddings) {
                // Resolve exact source quotes when the provider did not supply them.
                let quotes: Vec<String> = if obs.evidence_quotes.is_empty() {
                    obs.evidence_ids
                        .iter()
                        .filter_map(|id| fact_content.get(id.as_str()).map(|s| s.to_string()))
                        .collect()
                } else {
                    obs.evidence_quotes.clone()
                };

                // Refine-not-replace: prefer an existing observation on the same topic,
                // then fall back to a high-similarity embedding match.
                let mut existing_id: Option<String> = None;
                if let Some(topic) = &obs.topic {
                    existing_id = existing_observations
                        .iter()
                        .find(|o| {
                            o.metadata.get("topic").and_then(|v| v.as_str()) == Some(topic.as_str())
                        })
                        .map(|o| o.id.clone());
                }
                if existing_id.is_none() {
                    let hits = self.store.search_semantic(
                        bank_id,
                        &emb,
                        &[MemoryKind::Observation],
                        &[],
                        3,
                    )?;
                    if let Some((id, sim)) = hits.into_iter().next()
                        && sim >= 0.90
                    {
                        existing_id = Some(id);
                    }
                }

                if let Some(id) = existing_id {
                    self.store.refine_observation(
                        &id,
                        &obs.evidence_ids,
                        &quotes,
                        obs.confidence,
                    )?;
                    observations_updated += 1;
                    continue;
                }

                let mem_id = Uuid::new_v4().to_string();
                let now = Utc::now();
                let mut metadata = BTreeMap::new();
                if let Some(topic) = &obs.topic {
                    metadata.insert("topic".to_string(), json!(topic));
                }
                metadata.insert("proof_count".to_string(), json!(obs.evidence_ids.len()));
                metadata.insert("evidence_quotes".to_string(), json!(quotes));
                metadata.insert("last_refined_at".to_string(), json!(now.to_rfc3339()));

                let unit = MemoryUnit {
                    id: mem_id.clone(),
                    bank_id: bank_id.to_string(),
                    kind: MemoryKind::Observation,
                    content: obs.content,
                    context: Some("consolidated_observation".to_string()),
                    occurred_start: None,
                    occurred_end: None,
                    mentioned_at: now,
                    confidence: obs.confidence,
                    evidence_ids: obs.evidence_ids,
                    tags: Vec::new(),
                    metadata,
                    consolidated: true,
                    created_at: now,
                };
                self.store.insert_memory(&unit, Some(&emb))?;

                for ent in &obs.entities {
                    let stored_ent =
                        self.store
                            .upsert_entity(bank_id, &ent.name, &ent.entity_type)?;
                    self.store.link_memory_entity(&mem_id, &stored_ent.id)?;
                }
                observations_created += 1;
            }
        }

        let fact_ids: Vec<String> = facts.iter().map(|f| f.id.clone()).collect();
        self.store.mark_memories_consolidated(&fact_ids)?;

        Ok(ConsolidateResult {
            bank_id: bank_id.to_string(),
            facts_processed: fact_ids.len(),
            observations_created,
            observations_updated,
        })
    }

    // -------------------------------------------------------------------------
    // Core Operation 4: REFLECT (Hierarchical Synthesis with CARA Disposition)
    // -------------------------------------------------------------------------

    pub fn reflect(&self, req: ReflectRequest) -> Result<ReflectResult> {
        let bank = self.store.get_bank(&req.bank_id)?;
        let recall_req = RecallRequest {
            bank_id: req.bank_id.clone(),
            query: req.query.clone(),
            budget: req.budget,
            max_tokens: req.max_tokens,
            limit: None,
            kinds: Vec::new(),
            tags: req.tags.clone(),
            after: None,
            before: None,
            include_mental_models: true,
        };
        let recall =
            execute_tempr_recall(&self.store, self.embedder.as_ref(), &recall_req, Utc::now())?;

        let answer =
            self.llm
                .reflect(&bank, &req.query, &recall.mental_models, &recall.memories)?;

        let citations = recall
            .memories
            .iter()
            .map(|sm| Citation {
                memory_id: sm.memory.id.clone(),
                kind: sm.memory.kind,
                content: sm.memory.content.clone(),
                occurred_at: sm.memory.occurred_start.unwrap_or(sm.memory.mentioned_at),
                proof_count: sm.memory.proof_count(),
                evidence_quotes: sm.memory.evidence_quotes(),
            })
            .collect();

        Ok(ReflectResult {
            bank_id: req.bank_id,
            query: req.query,
            answer,
            mental_models_used: recall
                .mental_models
                .iter()
                .map(|m| m.name.clone())
                .collect(),
            citations,
            memories_consulted: recall.memories.len(),
            disposition_applied: bank.disposition,
        })
    }

    // -------------------------------------------------------------------------
    // Mental Models
    // -------------------------------------------------------------------------

    pub fn create_mental_model(
        &self,
        bank_id: &str,
        name: &str,
        source_query: &str,
        tags: Vec<String>,
    ) -> Result<MentalModel> {
        self.create_mental_model_with_kind(bank_id, name, source_query, tags, "summary")
    }

    /// Creates a mental model with an explicit kind: `summary`, `decision`, or `directive`.
    pub fn create_mental_model_with_kind(
        &self,
        bank_id: &str,
        name: &str,
        source_query: &str,
        tags: Vec<String>,
        kind: &str,
    ) -> Result<MentalModel> {
        let _ = self.store.ensure_bank(bank_id)?;
        let reflect = self.reflect(ReflectRequest {
            bank_id: bank_id.to_string(),
            query: source_query.to_string(),
            budget: crate::types::RecallBudget::High,
            max_tokens: 4096,
            context: None,
            tags: tags.clone(),
        })?;

        let now = Utc::now();
        let model = MentalModel {
            id: Uuid::new_v4().to_string(),
            bank_id: bank_id.to_string(),
            name: name.to_string(),
            source_query: source_query.to_string(),
            content: reflect.answer,
            kind: kind.to_string(),
            tags,
            last_refreshed_at: now,
            created_at: now,
        };
        self.store.upsert_mental_model(&model)
    }

    pub fn refresh_mental_model(&self, bank_id: &str, name: &str) -> Result<MentalModel> {
        let existing = self.store.get_mental_model(bank_id, name)?;
        let reflect = self.reflect(ReflectRequest {
            bank_id: bank_id.to_string(),
            query: existing.source_query.clone(),
            budget: crate::types::RecallBudget::High,
            max_tokens: 4096,
            context: None,
            tags: existing.tags.clone(),
        })?;
        let updated = MentalModel {
            content: reflect.answer,
            last_refreshed_at: Utc::now(),
            ..existing
        };
        self.store.upsert_mental_model(&updated)
    }

    pub fn list_mental_models(&self, bank_id: &str) -> Result<Vec<MentalModel>> {
        self.store.list_mental_models(bank_id)
    }

    pub fn get_mental_model(&self, bank_id: &str, name: &str) -> Result<MentalModel> {
        self.store.get_mental_model(bank_id, name)
    }

    pub fn delete_mental_model(&self, bank_id: &str, name: &str) -> Result<bool> {
        self.store.delete_mental_model(bank_id, name)
    }

    // -------------------------------------------------------------------------
    // Graph Inspection, Stats & Export/Import
    // -------------------------------------------------------------------------

    pub fn list_entities(&self, bank_id: &str, limit: usize) -> Result<Vec<Entity>> {
        self.store.list_entities(bank_id, limit)
    }

    pub fn entity_graph(
        &self,
        bank_id: &str,
        entity_name: &str,
        depth: usize,
    ) -> Result<EntityNeighborhood> {
        self.store
            .get_entity_neighborhood(bank_id, entity_name, depth)
    }

    pub fn stats(&self, bank_id: &str) -> Result<BankStats> {
        self.store.stats(bank_id)
    }

    pub fn export_bank(&self, bank_id: &str) -> Result<BankExport> {
        self.store.export_bank(bank_id)
    }

    /// Imports a `BankExport` snapshot into the SQLite store (re-embedding memories).
    pub fn import_bank(&self, export: BankExport) -> Result<BankStats> {
        let bank_id = export.bank.id.clone();
        self.store.create_bank(
            &bank_id,
            Some(&export.bank.name),
            Some(&export.bank.mission),
            export.bank.disposition,
        )?;

        for mem in &export.memories {
            let emb = self.embedder.embed_one(&mem.content)?;
            let _ = self.store.insert_memory(mem, Some(&emb));
        }

        let mut old_to_new_ent: HashMap<String, String> = HashMap::new();
        for ent in &export.entities {
            let stored = self
                .store
                .upsert_entity(&bank_id, &ent.name, &ent.entity_type)?;
            old_to_new_ent.insert(ent.id.clone(), stored.id);
        }

        for link in &export.links {
            if let (Some(src), Some(tgt)) = (
                old_to_new_ent.get(&link.source_entity_id),
                old_to_new_ent.get(&link.target_entity_id),
            ) {
                let _ = self.store.insert_entity_link(
                    &bank_id,
                    src,
                    tgt,
                    &link.relation,
                    &link.memory_id,
                    link.weight,
                );
            }
        }

        for mm in &export.mental_models {
            let _ = self.store.upsert_mental_model(mm);
        }

        self.store.stats(&bank_id)
    }
}
