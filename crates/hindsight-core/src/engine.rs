use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use chrono::Utc;
use serde_json::json;
use uuid::Uuid;

use crate::error::{HindsightError, Result};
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

    /// Builds an OpenAI-compatible provider pair when `HINDSIGHT_API_KEY` is set.
    ///
    /// `require_openai` makes a missing key an error instead of a silent fallback
    /// to local heuristics. Generic `OPENAI_*` variables are never consulted.
    pub fn open_auto(db_path: impl AsRef<Path>, require_openai: bool) -> Result<Self> {
        let store = SqliteStore::open(db_path)?;
        let api_key = std::env::var("HINDSIGHT_API_KEY")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
        let base_url = std::env::var("HINDSIGHT_BASE_URL")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
        // A base URL with no key is useful for local OpenAI-compatible servers
        // such as Ollama. Without either, fall back to the offline providers.
        if api_key.is_some() || base_url.is_some() {
            let api_key = api_key.unwrap_or_default();
            let base_url = base_url.unwrap_or_else(|| "https://api.openai.com/v1".to_string());
            let chat_model =
                std::env::var("HINDSIGHT_LLM_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_string());
            let embed_model = std::env::var("HINDSIGHT_EMBED_MODEL")
                .unwrap_or_else(|_| "text-embedding-3-small".to_string());
            let embed_dim = std::env::var("HINDSIGHT_EMBED_DIM")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|v| *v > 0)
                .unwrap_or(1536);

            return Ok(Self {
                store,
                embedder: Box::new(OpenAiEmbedder::new(
                    &base_url,
                    &api_key,
                    embed_model,
                    embed_dim,
                )),
                llm: Box::new(OpenAiLlm::new(&base_url, &api_key, chat_model)),
            });
        }

        if require_openai {
            return Err(HindsightError::Provider(
                "HINDSIGHT_API_KEY is not set; refusing to fall back to local providers".into(),
            ));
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

    /// Re-embeds every memory in a bank (or every bank when `bank_id` is
    /// `None`) with the current embedder. Returns the number of memories
    /// updated.
    pub fn reindex(&self, bank_id: Option<&str>, batch_size: usize) -> Result<usize> {
        if let Some(bank_id) = bank_id {
            let _ = self.store.get_bank(bank_id)?;
        }
        let memories = self.store.list_memory_contents(bank_id)?;
        if memories.is_empty() {
            return Ok(0);
        }
        let batch_size = batch_size.max(1);
        self.store.begin()?;
        let result = (|| -> Result<usize> {
            let mut updated = 0usize;
            for batch in memories.chunks(batch_size) {
                let texts: Vec<&str> = batch.iter().map(|(_, content)| content.as_str()).collect();
                let embeddings = self.embedder.embed(&texts)?;
                for ((id, _), embedding) in batch.iter().zip(embeddings) {
                    self.store
                        .update_memory_embedding(id, &embedding, self.embedder.name())?;
                    updated += 1;
                }
            }
            Ok(updated)
        })();
        match result {
            Ok(updated) => {
                self.store.commit()?;
                Ok(updated)
            }
            Err(err) => {
                self.store.rollback();
                Err(err)
            }
        }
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
        let embed_model = self.embedder.name();

        // One transaction for the whole batch. Per-statement autocommit made retain
        // fsync-bound (~130 facts/s); a single commit is hundreds of times cheaper.
        self.store.begin()?;
        let result = (|| -> Result<RetainResult> {
            let mut created_units = Vec::new();
            let mut memories_skipped = 0usize;
            let mut memories_replaced = 0usize;
            let mut total_entities_linked = 0usize;
            let mut total_links_created = 0usize;
            let mut replaced_docs: HashSet<String> = HashSet::new();

            for item in items {
                if item.content.trim().is_empty() {
                    continue;
                }
                let anchor = item.timestamp.unwrap_or_else(Utc::now);

                // Re-retaining a document replaces its earlier facts instead of
                // duplicating them. Delete once per document per batch.
                if let Some(doc) = item.document_id.as_deref()
                    && replaced_docs.insert(doc.to_string())
                {
                    memories_replaced += self.store.delete_memories_by_document(bank_id, doc)?;
                }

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
                    // Exact-content de-duplication within the bank: the same fact
                    // retained twice would otherwise be boosted twice by RRF.
                    if self
                        .store
                        .find_memory_id_by_content(bank_id, &fact.content)?
                        .is_some()
                    {
                        memories_skipped += 1;
                        continue;
                    }

                    let mem_id = Uuid::new_v4().to_string();
                    let unit = MemoryUnit {
                        id: mem_id.clone(),
                        bank_id: bank_id.to_string(),
                        kind: fact.kind,
                        content: fact.content.clone(),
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
                        document_id: item.document_id.clone(),
                    };

                    self.store
                        .insert_memory(&unit, Some(&emb), Some(embed_model))?;

                    // Upsert entities and link to memory
                    let mut canon_to_entity_id: HashMap<String, String> = HashMap::new();
                    for ent in &fact.entities {
                        let stored_ent =
                            self.store
                                .upsert_entity(bank_id, &ent.name, &ent.entity_type)?;
                        if self.store.link_memory_entity(&mem_id, &stored_ent.id)? {
                            total_entities_linked += 1;
                        }
                        canon_to_entity_id.insert(stored_ent.canonical_name.clone(), stored_ent.id);
                    }

                    // Insert relationship edges in entity graph
                    for link in &fact.links {
                        let src_id = if let Some(id) =
                            canon_to_entity_id.get(&canonicalize(&link.source))
                        {
                            id.clone()
                        } else {
                            let ent = self.store.upsert_entity(bank_id, &link.source, "entity")?;
                            if self.store.link_memory_entity(&mem_id, &ent.id)? {
                                total_entities_linked += 1;
                            }
                            canon_to_entity_id.insert(ent.canonical_name.clone(), ent.id.clone());
                            ent.id
                        };
                        let tgt_id = if let Some(id) =
                            canon_to_entity_id.get(&canonicalize(&link.target))
                        {
                            id.clone()
                        } else {
                            let ent = self.store.upsert_entity(bank_id, &link.target, "entity")?;
                            if self.store.link_memory_entity(&mem_id, &ent.id)? {
                                total_entities_linked += 1;
                            }
                            canon_to_entity_id.insert(ent.canonical_name.clone(), ent.id.clone());
                            ent.id
                        };
                        if self.store.insert_entity_link(
                            bank_id,
                            &src_id,
                            &tgt_id,
                            &link.relation,
                            &mem_id,
                            1.0,
                        )? {
                            total_links_created += 1;
                        }
                    }

                    created_units.push(unit);
                }
            }

            Ok(RetainResult {
                bank_id: bank_id.to_string(),
                memories_created: created_units.len(),
                memories_skipped,
                memories_replaced,
                entities_linked: total_entities_linked,
                links_created: total_links_created,
                facts: created_units,
            })
        })();

        match result {
            Ok(r) => {
                self.store.commit()?;
                Ok(r)
            }
            Err(e) => {
                self.store.rollback();
                Err(e)
            }
        }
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
        let embed_model = self.embedder.name();

        const PAGE: usize = 200;
        let mut facts_processed = 0usize;
        let mut observations_created = 0usize;
        let mut observations_updated = 0usize;
        let mut after: Option<(String, String)> = None;
        let mut pending: Vec<MemoryUnit> = Vec::new();
        let mut all_consumed: HashSet<String> = HashSet::new();

        // Page through every unconsolidated fact. Deferred facts are carried into
        // the next page so corroborating facts that straddle a page boundary can
        // still form one observation. Consumed facts are retired as we go.
        loop {
            let page = self.store.list_unconsolidated_facts_page(
                bank_id,
                after.as_ref().map(|(ts, id)| (ts.as_str(), id.as_str())),
                PAGE,
            )?;
            let had_page = !page.is_empty();
            if !had_page && pending.is_empty() {
                break;
            }
            let page_len = page.len();
            if let Some(last) = page.last() {
                after = Some((last.mentioned_at.to_rfc3339(), last.id.clone()));
            }
            let mut facts = std::mem::take(&mut pending);
            facts.extend(page);

            let existing_observations =
                self.store
                    .list_memories_by_kind(bank_id, MemoryKind::Observation, 200)?;
            let generated = self
                .llm
                .consolidate(&bank, &facts, &existing_observations)?;

            let fact_content: HashMap<String, String> = facts
                .iter()
                .map(|f| (f.id.clone(), f.content.clone()))
                .collect();
            let fact_ids: HashSet<String> = facts.iter().map(|f| f.id.clone()).collect();
            let fact_tags: HashMap<String, Vec<String>> = facts
                .iter()
                .map(|f| (f.id.clone(), f.tags.clone()))
                .collect();

            // Never trust provider-supplied ids or quotes. Keep only evidence
            // that came from this page, and drop observations with no valid
            // support instead of inflating proof_count.
            let mut clean = Vec::new();
            for mut obs in generated {
                obs.evidence_ids.retain(|id| fact_ids.contains(id));
                obs.evidence_ids.sort();
                obs.evidence_ids.dedup();
                if obs.evidence_ids.is_empty() {
                    continue;
                }
                if !obs.evidence_quotes.is_empty() {
                    obs.evidence_quotes.retain(|quote| {
                        let quote = quote.trim();
                        !quote.is_empty()
                            && fact_content.values().any(|content| content.contains(quote))
                    });
                }
                obs.confidence = obs.confidence.clamp(0.0, 0.99);
                clean.push(obs);
            }

            let texts: Vec<&str> = clean.iter().map(|o| o.content.as_str()).collect();
            let embeddings = if texts.is_empty() {
                Vec::new()
            } else {
                self.embedder.embed(&texts)?
            };

            let mut consumed: HashSet<String> = HashSet::new();
            let mut page_created = 0usize;
            let mut page_updated = 0usize;
            if !clean.is_empty() {
                self.store.begin()?;
                let page_result = (|| -> Result<()> {
                    for (obs, emb) in clean.into_iter().zip(embeddings) {
                        // Resolve exact source quotes when the provider did not
                        // supply them, and fall back to the fact text.
                        let quotes: Vec<String> = if obs.evidence_quotes.is_empty() {
                            obs.evidence_ids
                                .iter()
                                .filter_map(|id| fact_content.get(id).cloned())
                                .collect()
                        } else {
                            obs.evidence_quotes.clone()
                        };
                        let obs_tags: Vec<String> = {
                            let mut tags = Vec::new();
                            for id in &obs.evidence_ids {
                                if let Some(fact_tags) = fact_tags.get(id) {
                                    for tag in fact_tags {
                                        if !tags.contains(tag) {
                                            tags.push(tag.clone());
                                        }
                                    }
                                }
                            }
                            tags
                        };

                        // Refine-not-replace: prefer an existing observation on the same topic,
                        // then fall back to a high-similarity embedding match.
                        let mut existing_id: Option<String> = None;
                        if let Some(topic) = &obs.topic {
                            existing_id = existing_observations
                                .iter()
                                .find(|o| {
                                    o.metadata.get("topic").and_then(|v| v.as_str())
                                        == Some(topic.as_str())
                                })
                                .map(|o| o.id.clone());
                        }
                        if existing_id.is_none() {
                            let hits = self.store.search_semantic(
                                bank_id,
                                &emb,
                                embed_model,
                                &[MemoryKind::Observation],
                                &[],
                                3,
                            )?;
                            if let Some((id, sim)) = hits.hits.into_iter().next()
                                && sim >= 0.90
                            {
                                existing_id = Some(id);
                            }
                        }

                        if let Some(id) = existing_id {
                            self.store.refine_observation(
                                &id,
                                Some(&obs.content),
                                &obs.evidence_ids,
                                &quotes,
                                &obs_tags,
                                obs.confidence,
                            )?;
                            self.store.update_memory_embedding(&id, &emb, embed_model)?;
                            for ent in &obs.entities {
                                let stored_ent = self.store.upsert_entity(
                                    bank_id,
                                    &ent.name,
                                    &ent.entity_type,
                                )?;
                                self.store.link_memory_entity(&id, &stored_ent.id)?;
                            }
                            page_updated += 1;
                            consumed.extend(obs.evidence_ids.iter().cloned());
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
                            evidence_ids: obs.evidence_ids.clone(),
                            tags: obs_tags,
                            metadata,
                            consolidated: true,
                            created_at: now,
                            document_id: None,
                        };
                        self.store
                            .insert_memory(&unit, Some(&emb), Some(embed_model))?;

                        for ent in &obs.entities {
                            let stored_ent =
                                self.store
                                    .upsert_entity(bank_id, &ent.name, &ent.entity_type)?;
                            self.store.link_memory_entity(&mem_id, &stored_ent.id)?;
                        }
                        page_created += 1;
                        consumed.extend(obs.evidence_ids);
                    }

                    // Only facts actually used by an observation are retired. Facts that
                    // matched no sibling stay unconsolidated until corroboration arrives.
                    let consumed_ids: Vec<String> = consumed.iter().cloned().collect();
                    self.store.mark_memories_consolidated(&consumed_ids)
                })();

                match page_result {
                    Ok(()) => {
                        self.store.commit()?;
                        observations_created += page_created;
                        observations_updated += page_updated;
                    }
                    Err(err) => {
                        self.store.rollback();
                        return Err(err);
                    }
                }
            }

            facts_processed += page_len;
            all_consumed.extend(consumed.iter().cloned());
            pending = facts
                .into_iter()
                .filter(|f| !consumed.contains(&f.id))
                .collect();

            if !had_page {
                break;
            }
            if page_len < PAGE && pending.is_empty() {
                break;
            }
        }

        let unconsolidated_remaining = self.store.count_unconsolidated(bank_id)?;
        Ok(ConsolidateResult {
            bank_id: bank_id.to_string(),
            facts_processed,
            observations_created,
            observations_updated,
            facts_deferred: facts_processed.saturating_sub(all_consumed.len()),
            unconsolidated_remaining,
        })
    }

    // -------------------------------------------------------------------------
    // Core Operation 4: REFLECT (Hierarchical Synthesis with CARA Disposition)
    // -------------------------------------------------------------------------

    pub fn reflect(&self, req: ReflectRequest) -> Result<ReflectResult> {
        self.reflect_with_models(req, true)
    }

    /// Shared reflect path. Mental-model synthesis during `create`/`refresh` passes
    /// `include_mental_models = false`, so a model is derived from raw memories
    /// instead of nesting its own previous output on every refresh.
    fn reflect_with_models(
        &self,
        req: ReflectRequest,
        include_mental_models: bool,
    ) -> Result<ReflectResult> {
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
            include_mental_models,
        };
        let recall =
            execute_tempr_recall(&self.store, self.embedder.as_ref(), &recall_req, Utc::now())?;

        let answer = self.llm.reflect_with_context(
            &bank,
            &req.query,
            req.context.as_deref(),
            &recall.mental_models,
            &recall.memories,
        )?;

        // Only report memories the answer actually cites. Providers are asked
        // to cite short ids; accept either the short prefix or the full UUID.
        let citations = recall
            .memories
            .iter()
            .filter(|sm| {
                let short = &sm.memory.id[..sm.memory.id.len().min(8)];
                answer.contains(short) || answer.contains(&sm.memory.id)
            })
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
        let reflect = self.reflect_with_models(
            ReflectRequest {
                bank_id: bank_id.to_string(),
                query: source_query.to_string(),
                budget: crate::types::RecallBudget::High,
                max_tokens: 4096,
                context: None,
                tags: tags.clone(),
            },
            false,
        )?;

        let now = Utc::now();
        let model = MentalModel {
            id: Uuid::new_v4().to_string(),
            bank_id: bank_id.to_string(),
            name: name.to_string(),
            source_query: source_query.to_string(),
            content: reflect.answer,
            kind: kind.parse()?,
            tags,
            last_refreshed_at: now,
            created_at: now,
        };
        self.store.upsert_mental_model(&model)
    }

    pub fn refresh_mental_model(&self, bank_id: &str, name: &str) -> Result<MentalModel> {
        let existing = self.store.get_mental_model(bank_id, name)?;
        let reflect = self.reflect_with_models(
            ReflectRequest {
                bank_id: bank_id.to_string(),
                query: existing.source_query.clone(),
                budget: crate::types::RecallBudget::High,
                max_tokens: 4096,
                context: None,
                tags: existing.tags.clone(),
            },
            false,
        )?;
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
    /// The whole import is one transaction, so a partial failure leaves no half bank,
    /// and memory→entity memberships are restored so the graph arm survives a round trip.
    pub fn import_bank(&self, export: BankExport) -> Result<BankStats> {
        let bank_id = export.bank.id.clone();
        let embed_model = self.embedder.name();

        self.store.begin()?;
        let import = (|| -> Result<()> {
            // Importing into an existing bank replaces its contents so the
            // snapshot's preserved memory ids cannot collide with prior rows.
            self.store.delete_bank(&bank_id)?;
            self.store.create_bank(
                &bank_id,
                Some(&export.bank.name),
                Some(&export.bank.mission),
                export.bank.disposition,
            )?;

            for mem in &export.memories {
                let emb = self.embedder.embed_one(&mem.content)?;
                self.store
                    .insert_memory(mem, Some(&emb), Some(embed_model))?;
            }

            let mut old_to_new_ent: HashMap<String, String> = HashMap::new();
            for ent in &export.entities {
                let stored = self.store.import_entity(
                    &bank_id,
                    &ent.name,
                    &ent.entity_type,
                    ent.summary.as_deref(),
                    ent.mention_count,
                )?;
                old_to_new_ent.insert(ent.id.clone(), stored.id);
            }

            // Restore memory↔entity memberships (memory ids are preserved verbatim).
            for me in &export.memory_entities {
                if let Some(new_ent) = old_to_new_ent.get(&me.entity_id) {
                    self.store.link_memory_entity(&me.memory_id, new_ent)?;
                }
            }

            for link in &export.links {
                if let (Some(src), Some(tgt)) = (
                    old_to_new_ent.get(&link.source_entity_id),
                    old_to_new_ent.get(&link.target_entity_id),
                ) {
                    self.store.insert_entity_link(
                        &bank_id,
                        src,
                        tgt,
                        &link.relation,
                        &link.memory_id,
                        link.weight,
                    )?;
                }
            }

            for mm in &export.mental_models {
                self.store.upsert_mental_model(mm)?;
            }
            Ok(())
        })();

        match import {
            Ok(()) => self.store.commit()?,
            Err(e) => {
                self.store.rollback();
                return Err(e);
            }
        }

        self.store.stats(&bank_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScoredMemory;
    use crate::provider::{ConsolidatedObservation, ExtractedFact};
    use chrono::{DateTime, Utc};

    struct FabricatingLlm;

    impl LlmProvider for FabricatingLlm {
        fn name(&self) -> &str {
            "fabricating"
        }

        fn extract_facts(
            &self,
            content: &str,
            _context: Option<&str>,
            _mission: Option<&str>,
            _anchor: DateTime<Utc>,
            _kind_override: Option<MemoryKind>,
        ) -> Result<Vec<ExtractedFact>> {
            Ok(vec![ExtractedFact {
                content: content.to_string(),
                kind: MemoryKind::World,
                occurred_start: None,
                occurred_end: None,
                confidence: 1.0,
                entities: Vec::new(),
                links: Vec::new(),
            }])
        }

        fn consolidate(
            &self,
            _bank: &MemoryBank,
            _facts: &[MemoryUnit],
            _existing_observations: &[MemoryUnit],
        ) -> Result<Vec<ConsolidatedObservation>> {
            Ok(vec![ConsolidatedObservation {
                content: "fabricated observation".to_string(),
                confidence: 9.0,
                evidence_ids: vec!["not-a-real-fact-id".to_string()],
                entities: Vec::new(),
                topic: Some("fabricated".to_string()),
                evidence_quotes: vec!["quote not present in any fact".to_string()],
            }])
        }

        fn reflect(
            &self,
            _bank: &MemoryBank,
            _query: &str,
            _mental_models: &[MentalModel],
            _memories: &[ScoredMemory],
        ) -> Result<String> {
            Ok(String::new())
        }
    }

    #[test]
    fn consolidation_discards_fabricated_evidence_and_quotes() {
        let store = SqliteStore::open_in_memory().unwrap();
        let engine = HindsightEngine::with_providers(
            store,
            Box::new(LocalHashEmbedder::default()),
            Box::new(FabricatingLlm),
        );
        engine.retain("b", RetainItem::new("alpha")).unwrap();
        engine.retain("b", RetainItem::new("beta")).unwrap();

        let result = engine.consolidate("b").unwrap();
        assert_eq!(result.observations_created, 0);
        assert_eq!(result.facts_deferred, 2);
        assert_eq!(engine.stats("b").unwrap().unconsolidated_count, 2);
    }
}
