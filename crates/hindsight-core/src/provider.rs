use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::LazyLock;
use std::time::Duration;

use chrono::{DateTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::error::{HindsightError, Result};
use crate::temporal::extract_temporal_window;
use crate::types::{
    MemoryBank, MemoryKind, MemoryUnit, MentalModel, MentalModelKind, ScoredMemory,
};

const LLM_TIMEOUT: Duration = Duration::from_secs(60);
const LLM_RETRIES: usize = 2;

fn post_json(url: &str, api_key: &str, body: &serde_json::Value) -> Result<serde_json::Value> {
    for attempt in 0..=LLM_RETRIES {
        let response = ureq::post(url)
            .timeout(LLM_TIMEOUT)
            .set("Authorization", &format!("Bearer {api_key}"))
            .set("Content-Type", "application/json")
            .send_json(body.clone());
        match response {
            Ok(response) => {
                return response
                    .into_json()
                    .map_err(|e| HindsightError::Provider(format!("invalid provider JSON: {e}")));
            }
            Err(ureq::Error::Status(status, _))
                if (status == 429 || status >= 500) && attempt < LLM_RETRIES =>
            {
                std::thread::sleep(Duration::from_millis(250 * (1 << attempt)));
            }
            Err(err) => {
                return Err(HindsightError::Provider(format!(
                    "provider request failed: {err}"
                )));
            }
        }
    }
    Err(HindsightError::Provider(
        "provider request failed after retries".into(),
    ))
}

/// Embedding model abstraction for semantic vector retrieval.
pub trait Embedder: Send + Sync {
    fn dimensions(&self) -> usize;
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;

    /// Stable identity of this embedder. Recorded per memory so a later embedder
    /// change is detected instead of silently comparing vectors from two spaces.
    fn name(&self) -> &str;

    fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let mut out = self.embed(&[text])?;
        out.pop()
            .ok_or_else(|| HindsightError::Provider("embedder returned empty batch".into()))
    }
}

/// Deterministic, zero-dependency local feature-hashing embedder (384-dim).
/// Combines signed FNV-1a projections of unigrams, word bigrams, and character n-grams
/// so lexical, morphological, and phrase overlap map cleanly into cosine space.
#[derive(Debug, Clone)]
pub struct LocalHashEmbedder {
    dims: usize,
}

impl Default for LocalHashEmbedder {
    fn default() -> Self {
        Self { dims: 384 }
    }
}

impl LocalHashEmbedder {
    pub fn new(dims: usize) -> Self {
        Self { dims: dims.max(32) }
    }

    fn embed_single(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0_f32; self.dims];
        let tokens = tokenize_normalized(text);
        if tokens.is_empty() {
            return vec;
        }

        // Unigrams (weight 1.0)
        for tok in &tokens {
            project_feature(&mut vec, tok.as_bytes(), 1.0);
            // Character trigrams for subword/morphological robustness (weight 0.45)
            if tok.len() >= 4 {
                let padded = format!("^{tok}$");
                let bytes = padded.as_bytes();
                for win in bytes.windows(3) {
                    project_feature(&mut vec, win, 0.45);
                }
            }
        }

        // Word bigrams (weight 0.8)
        for pair in tokens.windows(2) {
            let bigram = format!("{}_{}", pair[0], pair[1]);
            project_feature(&mut vec, bigram.as_bytes(), 0.8);
        }

        l2_normalize(&mut vec);
        vec
    }
}

impl Embedder for LocalHashEmbedder {
    fn dimensions(&self) -> usize {
        self.dims
    }

    fn name(&self) -> &str {
        "local-hash"
    }

    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.embed_single(t)).collect())
    }
}

/// OpenAI-compatible embeddings client (`/v1/embeddings`).
#[derive(Debug, Clone)]
pub struct OpenAiEmbedder {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub dims: usize,
}

impl OpenAiEmbedder {
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
        dims: usize,
    ) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            model: model.into(),
            dims,
        }
    }
}

impl Embedder for OpenAiEmbedder {
    fn dimensions(&self) -> usize {
        self.dims
    }

    fn name(&self) -> &str {
        &self.model
    }

    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let url = format!("{}/embeddings", self.base_url);
        let body = serde_json::json!({
            "model": self.model,
            "input": texts,
        });

        let parsed = post_json(&url, &self.api_key, &body)
            .map_err(|e| HindsightError::Provider(format!("embedding request failed: {e}")))?;

        let data = parsed["data"].as_array().ok_or_else(|| {
            HindsightError::Provider("missing 'data' in embedding response".into())
        })?;

        let mut embeddings = Vec::with_capacity(data.len());
        for item in data {
            let arr = item["embedding"]
                .as_array()
                .ok_or_else(|| HindsightError::Provider("missing embedding vector".into()))?;
            let mut vec: Vec<f32> = arr
                .iter()
                .filter_map(|v| v.as_f64().map(|x| x as f32))
                .collect();
            l2_normalize(&mut vec);
            embeddings.push(vec);
        }
        Ok(embeddings)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedEntity {
    pub name: String,
    pub entity_type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedLinkSpec {
    pub source: String,
    pub target: String,
    pub relation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedFact {
    pub content: String,
    pub kind: MemoryKind,
    pub occurred_start: Option<DateTime<Utc>>,
    pub occurred_end: Option<DateTime<Utc>>,
    pub confidence: f32,
    pub entities: Vec<ExtractedEntity>,
    pub links: Vec<ExtractedLinkSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidatedObservation {
    pub content: String,
    pub confidence: f32,
    pub evidence_ids: Vec<String>,
    pub entities: Vec<ExtractedEntity>,
    /// Cluster topic used to refine an existing observation instead of duplicating it.
    #[serde(default)]
    pub topic: Option<String>,
    /// Exact source snippets backing this observation.
    #[serde(default)]
    pub evidence_quotes: Vec<String>,
}

/// LLM / reasoning backend for `retain`, `consolidate`, and `reflect`.
pub trait LlmProvider: Send + Sync {
    fn name(&self) -> &str;

    fn extract_facts(
        &self,
        content: &str,
        context: Option<&str>,
        mission: Option<&str>,
        anchor: DateTime<Utc>,
        kind_override: Option<MemoryKind>,
    ) -> Result<Vec<ExtractedFact>>;

    fn consolidate(
        &self,
        bank: &MemoryBank,
        facts: &[MemoryUnit],
        existing_observations: &[MemoryUnit],
    ) -> Result<Vec<ConsolidatedObservation>>;

    fn reflect(
        &self,
        bank: &MemoryBank,
        query: &str,
        mental_models: &[MentalModel],
        memories: &[ScoredMemory],
    ) -> Result<String>;

    /// Context-aware reflection. The default implementation preserves the
    /// pre-existing behavior for third-party providers.
    fn reflect_with_context(
        &self,
        bank: &MemoryBank,
        query: &str,
        _context: Option<&str>,
        mental_models: &[MentalModel],
        memories: &[ScoredMemory],
    ) -> Result<String> {
        self.reflect(bank, query, mental_models, memories)
    }
}

/// Fast, offline deterministic extraction, consolidation, and CARA-aware reflection.
#[derive(Debug, Default, Clone)]
pub struct HeuristicLlm;

impl LlmProvider for HeuristicLlm {
    fn name(&self) -> &str {
        "local-heuristic"
    }

    fn extract_facts(
        &self,
        content: &str,
        context: Option<&str>,
        _mission: Option<&str>,
        anchor: DateTime<Utc>,
        kind_override: Option<MemoryKind>,
    ) -> Result<Vec<ExtractedFact>> {
        let sentences = split_into_facts(content);
        let mut out = Vec::with_capacity(sentences.len());

        for sentence in sentences {
            let trimmed = sentence.trim();
            if trimmed.is_empty() {
                continue;
            }
            let kind = kind_override.unwrap_or_else(|| classify_memory_kind(trimmed, context));
            let window = extract_temporal_window(trimmed, anchor);
            let entities = extract_entities_from_text(trimmed);
            let links = infer_entity_links(trimmed, &entities);

            out.push(ExtractedFact {
                content: trimmed.to_string(),
                kind,
                occurred_start: window.as_ref().and_then(|w| w.start),
                occurred_end: window.as_ref().and_then(|w| w.end),
                confidence: if kind == MemoryKind::Observation {
                    0.8
                } else {
                    0.9
                },
                entities,
                links,
            });
        }

        if out.is_empty() && !content.trim().is_empty() {
            let trimmed = content.trim();
            let kind = kind_override.unwrap_or_else(|| classify_memory_kind(trimmed, context));
            let entities = extract_entities_from_text(trimmed);
            let links = infer_entity_links(trimmed, &entities);
            out.push(ExtractedFact {
                content: trimmed.to_string(),
                kind,
                occurred_start: None,
                occurred_end: None,
                confidence: 0.9,
                entities,
                links,
            });
        }

        Ok(out)
    }

    fn consolidate(
        &self,
        _bank: &MemoryBank,
        facts: &[MemoryUnit],
        existing_observations: &[MemoryUnit],
    ) -> Result<Vec<ConsolidatedObservation>> {
        if facts.is_empty() {
            return Ok(Vec::new());
        }

        // Cluster unconsolidated facts by their most salient entity / keyword.
        let mut clusters: HashMap<String, Vec<&MemoryUnit>> = HashMap::new();
        for fact in facts {
            let entities = extract_entities_from_text(&fact.content);
            let key = entities
                .first()
                .map(|e| canonicalize(&e.name))
                .or_else(|| {
                    tokenize_normalized(&fact.content)
                        .into_iter()
                        .find(|t| !is_stopword(t) && t.len() >= 4)
                })
                .unwrap_or_else(|| "general".to_string());
            clusters.entry(key).or_default().push(fact);
        }

        let existing_norm: HashSet<String> = existing_observations
            .iter()
            .map(|o| o.content.to_ascii_lowercase())
            .collect();

        let mut observations = Vec::new();
        for (topic, mut group) in clusters {
            if group.len() < 2 {
                // A lone fact is only worth consolidating when it refines an existing
                // observation on the same topic; otherwise it waits for corroboration.
                let refines_existing = existing_observations.iter().any(|o| {
                    o.metadata.get("topic").and_then(|v| v.as_str()) == Some(topic.as_str())
                });
                if !refines_existing {
                    continue;
                }
            }
            group.sort_by_key(|m| m.mentioned_at);

            let mut exp_count = 0usize;
            let mut world_count = 0usize;
            let mut snippets = Vec::new();
            let mut evidence_ids = Vec::new();
            let mut merged_entities = BTreeSet::new();

            for m in &group {
                match m.kind {
                    MemoryKind::Experience => exp_count += 1,
                    MemoryKind::World => world_count += 1,
                    MemoryKind::Observation => {}
                }
                evidence_ids.push(m.id.clone());
                snippets.push(m.content.trim_end_matches('.').to_string());
                for ent in extract_entities_from_text(&m.content) {
                    merged_entities.insert((ent.name, ent.entity_type));
                }
            }

            let summary = format!(
                "Consolidated observation on '{topic}' (from {world_count} world facts, {exp_count} experiences): {}.",
                snippets.join("; ")
            );
            if existing_norm.contains(&summary.to_ascii_lowercase()) {
                continue;
            }

            let confidence = (0.65 + (group.len() as f32 * 0.08)).min(0.98);
            observations.push(ConsolidatedObservation {
                content: summary,
                confidence,
                evidence_ids,
                entities: merged_entities
                    .into_iter()
                    .map(|(name, entity_type)| ExtractedEntity { name, entity_type })
                    .collect(),
                topic: Some(topic),
                evidence_quotes: snippets,
            });
        }

        Ok(observations)
    }

    fn reflect(
        &self,
        bank: &MemoryBank,
        query: &str,
        mental_models: &[MentalModel],
        memories: &[ScoredMemory],
    ) -> Result<String> {
        let mut sections = Vec::new();
        let disp = bank.disposition;

        // 1. Hierarchical lookup: check Mental Models first.
        if !mental_models.is_empty() {
            let render = |mm: &MentalModel| {
                let single_line = mm
                    .content
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && !l.starts_with('#'))
                    .collect::<Vec<_>>()
                    .join(" ");
                format!("- **{}**: {}", mm.name, single_line)
            };
            let is_decision = |mm: &&MentalModel| {
                matches!(
                    mm.kind,
                    MentalModelKind::Decision | MentalModelKind::Directive
                )
            };
            let decisions: Vec<String> = mental_models
                .iter()
                .filter(is_decision)
                .map(render)
                .collect();
            let summaries: Vec<String> = mental_models
                .iter()
                .filter(|mm| !is_decision(mm))
                .map(render)
                .collect();
            if !decisions.is_empty() {
                sections.push(format!("### Decision Models\n{}", decisions.join("\n")));
            }
            if !summaries.is_empty() {
                sections.push(format!("### Mental Models\n{}", summaries.join("\n")));
            }
        }

        if memories.is_empty() && mental_models.is_empty() {
            return Ok(format!(
                "No relevant memories found in bank '{}' for query: \"{}\".",
                bank.id, query
            ));
        }

        // Partition by memory kind and apply CARA disposition weighting.
        let mut observations = Vec::new();
        let mut experiences = Vec::new();
        let mut world_facts = Vec::new();

        for sm in memories {
            let date_str = sm
                .memory
                .occurred_start
                .unwrap_or(sm.memory.mentioned_at)
                .format("%Y-%m-%d")
                .to_string();
            let short_id = &sm.memory.id[..sm.memory.id.len().min(8)];
            let line = format!(
                "- [{} | {} | conf {:.2}] {}",
                short_id, date_str, sm.memory.confidence, sm.memory.content
            );
            match sm.memory.kind {
                MemoryKind::Observation => observations.push(line),
                MemoryKind::Experience => experiences.push(line),
                MemoryKind::World => world_facts.push(line),
            }
        }

        // Disposition-guided ordering and framing
        if disp.empathy >= 4 {
            if !experiences.is_empty() {
                sections.push(format!(
                    "### Relevant Experiences (Prioritized)\n{}",
                    experiences.join("\n")
                ));
            }
            if !observations.is_empty() {
                sections.push(format!(
                    "### Consolidated Observations\n{}",
                    observations.join("\n")
                ));
            }
            if !world_facts.is_empty() {
                sections.push(format!(
                    "### Supporting World Facts\n{}",
                    world_facts.join("\n")
                ));
            }
        } else {
            if !observations.is_empty() {
                sections.push(format!(
                    "### Consolidated Observations\n{}",
                    observations.join("\n")
                ));
            }
            if !world_facts.is_empty() {
                sections.push(format!("### World Facts\n{}", world_facts.join("\n")));
            }
            if !experiences.is_empty() {
                sections.push(format!("### Experiences\n{}", experiences.join("\n")));
            }
        }

        let mut notes = Vec::new();
        if disp.skepticism >= 4 {
            let uncorroborated = memories
                .iter()
                .filter(|m| m.memory.kind != MemoryKind::Observation && m.memory.confidence < 0.92)
                .count();
            notes.push(format!(
                "Skepticism={}/5: verify {} raw un-consolidated memories against primary sources before acting.",
                disp.skepticism, uncorroborated
            ));
        }
        if disp.literalism >= 4 {
            notes.push(format!(
                "Literalism={}/5: statements above are grounded directly in retrieved memory records without extrapolation.",
                disp.literalism
            ));
        }
        if disp.empathy >= 4 {
            notes.push(format!(
                "Empathy={}/5: first-person agent/user experiences were prioritized in synthesis.",
                disp.empathy
            ));
        }

        if !notes.is_empty() {
            sections.push(format!("### Disposition Notes\n{}", notes.join("\n")));
        }

        Ok(sections.join("\n\n"))
    }

    fn reflect_with_context(
        &self,
        bank: &MemoryBank,
        query: &str,
        context: Option<&str>,
        mental_models: &[MentalModel],
        memories: &[ScoredMemory],
    ) -> Result<String> {
        let answer = self.reflect(bank, query, mental_models, memories)?;
        Ok(match context.map(str::trim).filter(|c| !c.is_empty()) {
            Some(context) => format!("Context: {context}\n\n{answer}"),
            None => answer,
        })
    }
}

/// OpenAI-compatible chat completions backend for LLM-powered `retain`, `consolidate`, and `reflect`.
#[derive(Debug, Clone)]
pub struct OpenAiLlm {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

impl OpenAiLlm {
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            model: model.into(),
        }
    }

    fn chat(&self, system: &str, user: &str, json_mode: bool) -> Result<String> {
        let url = format!("{}/chat/completions", self.base_url);
        let mut body = serde_json::json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ]
        });
        if json_mode {
            body["response_format"] = serde_json::json!({"type": "json_object"});
        }

        let parsed = post_json(&url, &self.api_key, &body)
            .map_err(|e| HindsightError::Provider(format!("chat request failed: {e}")))?;

        parsed["choices"][0]["message"]["content"]
            .as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| {
                HindsightError::Provider("missing message content in LLM response".into())
            })
    }
}

#[derive(Deserialize)]
struct LlmFactsPayload {
    facts: Vec<LlmFactItem>,
}

#[derive(Deserialize)]
struct LlmFactItem {
    content: String,
    kind: String,
    confidence: Option<f32>,
    entities: Option<Vec<ExtractedEntity>>,
    links: Option<Vec<ExtractedLinkSpec>>,
    #[serde(default)]
    occurred_start: Option<String>,
    #[serde(default)]
    occurred_end: Option<String>,
}

fn parse_rfc3339(value: Option<&str>) -> Option<DateTime<Utc>> {
    value.and_then(|value| {
        DateTime::parse_from_rfc3339(value)
            .ok()
            .map(|dt| dt.with_timezone(&Utc))
    })
}

fn split_content_chunks(content: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(512);
    let mut chunks = Vec::new();
    let mut current = String::new();
    for word in content.split_whitespace() {
        if !current.is_empty() && current.chars().count() + word.chars().count() + 1 > max_chars {
            chunks.push(current.trim().to_string());
            current.clear();
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(word);
    }
    if !current.trim().is_empty() {
        chunks.push(current.trim().to_string());
    }
    chunks
}

fn extract_facts_once(
    llm: &OpenAiLlm,
    content: &str,
    context: Option<&str>,
    mission: Option<&str>,
    anchor: DateTime<Utc>,
    kind_override: Option<MemoryKind>,
) -> Result<Vec<ExtractedFact>> {
    let system = "You are Hindsight's memory extraction engine. Decompose the input into atomic, self-contained facts. Classify each fact as 'world' (objective fact) or 'experience' (first-person event/action/preference). Extract named entities and links. Resolve relative dates against the anchor and return them as RFC3339 when possible. Return JSON: {\"facts\": [{\"content\": str, \"kind\": \"world\"|\"experience\", \"confidence\": 0.9, \"occurred_start\": \"RFC3339|null\", \"occurred_end\": \"RFC3339|null\", \"entities\": [{\"name\": str, \"entity_type\": str}], \"links\": [{\"source\": str, \"target\": str, \"relation\": str}]}]}.";
    let user = format!(
        "Anchor UTC: {}\nBank mission: {}\nContext: {}\nInput:\n{}",
        anchor.to_rfc3339(),
        mission.unwrap_or("general memory"),
        context.unwrap_or("none"),
        content
    );

    let raw = llm.chat(system, &user, true)?;
    let parsed: LlmFactsPayload = serde_json::from_str(&raw).map_err(|e| {
        HindsightError::Provider(format!("failed to parse extracted facts JSON: {e}"))
    })?;

    let mut out = Vec::with_capacity(parsed.facts.len());
    for item in parsed.facts {
        let kind = kind_override
            .unwrap_or_else(|| item.kind.parse::<MemoryKind>().unwrap_or(MemoryKind::World));
        let window = extract_temporal_window(&item.content, anchor);
        out.push(ExtractedFact {
            content: item.content,
            kind,
            occurred_start: parse_rfc3339(item.occurred_start.as_deref())
                .or_else(|| window.as_ref().and_then(|w| w.start)),
            occurred_end: parse_rfc3339(item.occurred_end.as_deref())
                .or_else(|| window.as_ref().and_then(|w| w.end)),
            confidence: item.confidence.unwrap_or(0.9).clamp(0.0, 1.0),
            entities: item.entities.unwrap_or_default(),
            links: item.links.unwrap_or_default(),
        });
    }
    Ok(out)
}

impl LlmProvider for OpenAiLlm {
    fn name(&self) -> &str {
        "openai-compatible"
    }

    fn extract_facts(
        &self,
        content: &str,
        context: Option<&str>,
        mission: Option<&str>,
        anchor: DateTime<Utc>,
        kind_override: Option<MemoryKind>,
    ) -> Result<Vec<ExtractedFact>> {
        const MAX_EXTRACT_CHARS: usize = 12_000;

        let chunks = split_content_chunks(content, MAX_EXTRACT_CHARS);
        if chunks.is_empty() {
            return Ok(Vec::new());
        }

        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for chunk in chunks {
            for fact in extract_facts_once(self, &chunk, context, mission, anchor, kind_override)? {
                if seen.insert(fact.content.clone()) {
                    out.push(fact);
                }
            }
        }
        Ok(out)
    }

    fn consolidate(
        &self,
        bank: &MemoryBank,
        facts: &[MemoryUnit],
        existing_observations: &[MemoryUnit],
    ) -> Result<Vec<ConsolidatedObservation>> {
        if facts.is_empty() {
            return Ok(Vec::new());
        }
        #[derive(Deserialize)]
        struct Payload {
            observations: Vec<ConsolidatedObservation>,
        }

        let system = "You are Hindsight's memory consolidation engine. Synthesize related raw world facts and experiences into concise, evidence-backed observations. Every evidence id MUST be copied exactly from the supplied facts; never invent ids. Include short verbatim evidence_quotes when possible. Return JSON: {\"observations\": [{\"content\": str, \"confidence\": 0.85, \"evidence_ids\": [str], \"topic\": str, \"evidence_quotes\": [str], \"entities\": [{\"name\": str, \"entity_type\": str}]}]}.";
        let facts_json = serde_json::to_string(
            &facts
                .iter()
                .map(|f| serde_json::json!({"id": f.id, "kind": f.kind, "content": f.content, "mentioned_at": f.mentioned_at}))
                .collect::<Vec<_>>(),
        )?;
        let obs_json = serde_json::to_string(
            &existing_observations
                .iter()
                .map(|o| {
                    serde_json::json!({
                        "id": o.id,
                        "content": o.content,
                        "topic": o.metadata.get("topic"),
                    })
                })
                .collect::<Vec<_>>(),
        )?;
        let user = format!(
            "Bank mission: {}\nExisting observations: {}\nNew facts to consolidate: {}",
            bank.mission, obs_json, facts_json
        );

        let raw = self.chat(system, &user, true)?;
        let parsed: Payload = serde_json::from_str(&raw).map_err(|e| {
            HindsightError::Provider(format!("failed to parse consolidation JSON: {e}"))
        })?;
        Ok(parsed.observations)
    }

    fn reflect(
        &self,
        bank: &MemoryBank,
        query: &str,
        mental_models: &[MentalModel],
        memories: &[ScoredMemory],
    ) -> Result<String> {
        self.reflect_with_context(bank, query, None, mental_models, memories)
    }

    fn reflect_with_context(
        &self,
        bank: &MemoryBank,
        query: &str,
        context: Option<&str>,
        mental_models: &[MentalModel],
        memories: &[ScoredMemory],
    ) -> Result<String> {
        let system = format!(
            "You are Hindsight's reflection engine for bank '{}'. Mission: {}. Disposition (1-5): skepticism={}, literalism={}, empathy={}. Synthesize an accurate, well-cited answer using [memory_id] citations. Prefer mental models and consolidated observations when sufficient; note contradictions if skepticism is high.",
            bank.id,
            bank.mission,
            bank.disposition.skepticism,
            bank.disposition.literalism,
            bank.disposition.empathy
        );
        let mm_text: Vec<String> = mental_models
            .iter()
            .map(|m| {
                format!(
                    "[MentalModel kind={} name={}] {}",
                    m.kind, m.name, m.content
                )
            })
            .collect();
        let mem_text: Vec<String> = memories
            .iter()
            .map(|m| {
                format!(
                    "[{} | {} | {} | conf={:.2}] {}",
                    &m.memory.id[..m.memory.id.len().min(8)],
                    m.memory.kind,
                    m.memory
                        .occurred_start
                        .unwrap_or(m.memory.mentioned_at)
                        .format("%Y-%m-%d"),
                    m.memory.confidence,
                    m.memory.content
                )
            })
            .collect();

        let user = format!(
            "Query: {}\nContext: {}\n\nMental Models:\n{}\n\nRetrieved Memories:\n{}",
            query,
            context.unwrap_or("none"),
            if mm_text.is_empty() {
                "None".into()
            } else {
                mm_text.join("\n")
            },
            if mem_text.is_empty() {
                "None".into()
            } else {
                mem_text.join("\n")
            }
        );

        self.chat(&system, &user, false)
    }
}

/// Normalizes an entity name for canonical graph matching.
pub fn canonicalize(name: &str) -> String {
    name.trim()
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Extracts candidate named entities and technical identifiers from free text.
pub fn extract_entities_from_text(text: &str) -> Vec<ExtractedEntity> {
    static CAPITALIZED_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"\b([A-Z][a-zA-Z0-9_-]*(?:\s+[A-Z][a-zA-Z0-9_-]*)*)\b").unwrap()
    });
    static TECH_IDENTIFIER_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\b([a-zA-Z][a-zA-Z0-9]*(?:[_-][a-zA-Z0-9]+)+)\b").unwrap());
    static MENTION_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"@([a-zA-Z0-9_.-]+)").unwrap());

    let mut seen = HashSet::new();
    let mut entities = Vec::new();

    let mut push_entity = |name: String, entity_type: &str| {
        let clean = name
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '.')
            .to_string();
        if clean.len() < 2 {
            return;
        }
        let canon = canonicalize(&clean);
        if canon.is_empty() || is_stopword(&canon) {
            return;
        }
        if seen.insert(canon) {
            entities.push(ExtractedEntity {
                name: clean,
                entity_type: entity_type.to_string(),
            });
        }
    };

    // 1. Capitalized multi-word phrases or proper nouns (e.g., "PostgreSQL", "Vectorize Hindsight", "Alice")
    for cap in CAPITALIZED_RE.captures_iter(text) {
        let mut words: Vec<&str> = cap[1].split_whitespace().collect();
        while let Some(first) = words.first() {
            if is_sentence_starter_stopword(&first.to_ascii_lowercase()) {
                words.remove(0);
            } else {
                break;
            }
        }
        if words.is_empty() {
            continue;
        }
        let phrase = words.join(" ");
        let etype = if phrase
            .chars()
            .all(|c| c.is_uppercase() || c.is_ascii_digit() || c == '_')
        {
            "acronym"
        } else {
            "entity"
        };
        push_entity(phrase, etype);
    }

    // 2. Technical snake_case / kebab-case / dotted identifiers (e.g., `pgvector`, `memory_bank`, `cargo-test`)
    for cap in TECH_IDENTIFIER_RE.captures_iter(text) {
        push_entity(cap[1].to_string(), "identifier");
    }

    // 3. @mentions
    for cap in MENTION_RE.captures_iter(text) {
        push_entity(cap[1].to_string(), "person");
    }

    entities
}

fn infer_entity_links(text: &str, entities: &[ExtractedEntity]) -> Vec<ExtractedLinkSpec> {
    if entities.len() < 2 {
        return Vec::new();
    }
    let lower = text.to_ascii_lowercase();
    let relation = [
        ("because of", "caused_by"),
        ("because", "caused_by"),
        ("due to", "caused_by"),
        ("caused", "caused"),
        ("led to", "led_to"),
        ("resulted in", "led_to"),
        ("enables", "enables"),
        ("blocks", "blocks"),
        ("depends on", "depends_on"),
        ("requires", "requires"),
        ("followed by", "followed_by"),
        ("before", "precedes"),
        ("after", "preceded_by"),
        ("then", "followed_by"),
        ("uses", "uses"),
        ("using", "uses"),
        ("migrated", "migrated_to"),
        ("replaced", "replaced"),
        ("fixed", "fixed"),
        ("prefers", "prefers"),
        ("built", "built"),
        ("deployed", "deployed"),
        ("integrates", "integrates_with"),
        ("related to", "related_to"),
    ]
    .iter()
    .find(|(kw, _)| contains_keyword(&lower, kw))
    .map(|(_, rel)| *rel)
    .unwrap_or("co_occurs_with");

    let mut links = Vec::new();
    let anchor = &entities[0].name;
    for other in &entities[1..] {
        links.push(ExtractedLinkSpec {
            source: anchor.clone(),
            target: other.name.clone(),
            relation: relation.to_string(),
        });
    }
    links
}

fn contains_keyword(haystack: &str, needle: &str) -> bool {
    haystack.match_indices(needle).any(|(index, _)| {
        let before = haystack[..index].chars().next_back();
        let after = haystack[index + needle.len()..].chars().next();
        before.is_none_or(|c| !c.is_alphanumeric()) && after.is_none_or(|c| !c.is_alphanumeric())
    })
}

fn classify_memory_kind(text: &str, context: Option<&str>) -> MemoryKind {
    let lower = format!(
        " {} {} ",
        text.to_ascii_lowercase(),
        context.unwrap_or("").to_ascii_lowercase()
    );
    let exp_cues = [
        " i ",
        " i'm ",
        " i've ",
        " i'd ",
        " my ",
        " we ",
        " we've ",
        " our ",
        " tried ",
        " noticed ",
        " encountered ",
        " learned ",
        " fixed ",
        " deployed ",
        " ran ",
        " crashed ",
        " preferred ",
        " prefer ",
    ];
    if exp_cues.iter().any(|cue| lower.contains(cue)) {
        MemoryKind::Experience
    } else {
        MemoryKind::World
    }
}

fn split_into_facts(content: &str) -> Vec<String> {
    let mut facts = Vec::new();
    for line in content.lines() {
        let trimmed_line = line.trim().trim_start_matches(['-', '*', '•']).trim();
        if trimmed_line.is_empty() {
            continue;
        }
        // Split sentences on `. `, `! `, `? ` when not inside obvious abbreviations/numbers
        let mut current = String::new();
        let chars: Vec<char> = trimmed_line.chars().collect();
        for i in 0..chars.len() {
            current.push(chars[i]);
            let is_end_punct = matches!(chars[i], '.' | '!' | '?');
            let next_is_space = chars.get(i + 1).is_some_and(|c| c.is_whitespace());
            let prev_is_digit = i > 0 && chars[i - 1].is_ascii_digit();
            let next_is_digit = chars.get(i + 1).is_some_and(|c| c.is_ascii_digit());
            if is_end_punct && next_is_space && !(chars[i] == '.' && prev_is_digit && next_is_digit)
            {
                let s = current.trim().to_string();
                if !s.is_empty() {
                    facts.push(s);
                }
                current.clear();
            }
        }
        let rem = current.trim().to_string();
        if !rem.is_empty() {
            facts.push(rem);
        }
    }
    facts
}

pub fn tokenize_normalized(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(|s| {
            s.trim_matches(|c: char| c == '_' || c == '-')
                .to_ascii_lowercase()
        })
        .filter(|s| s.len() >= 2)
        .collect()
}

fn project_feature(vec: &mut [f32], bytes: &[u8], weight: f32) {
    let h1 = fnv1a_64(bytes);
    let h2 = fnv1a_64_salted(bytes, 0x9E37_79B9_7F4A_7C15);
    let idx = (h1 as usize) % vec.len();
    let sign = if (h2 & 1) == 0 { 1.0 } else { -1.0 };
    vec[idx] += sign * weight;
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn fnv1a_64_salted(bytes: &[u8], seed: u64) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ seed;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

pub fn l2_normalize(vec: &mut [f32]) {
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn is_sentence_starter_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "a"
            | "an"
            | "this"
            | "that"
            | "these"
            | "those"
            | "when"
            | "where"
            | "why"
            | "what"
            | "which"
            | "who"
            | "how"
            | "after"
            | "before"
            | "during"
            | "while"
            | "if"
            | "in"
            | "on"
            | "at"
            | "for"
            | "to"
            | "from"
            | "with"
            | "by"
            | "as"
            | "however"
            | "also"
            | "note"
            | "we"
            | "our"
            | "i"
            | "it"
            | "they"
            | "he"
            | "she"
            | "you"
            | "there"
            | "here"
            | "today"
            | "yesterday"
            | "last"
            | "dr"
            | "mr"
            | "mrs"
            | "ms"
            | "prof"
    )
}

fn is_stopword(w: &str) -> bool {
    is_sentence_starter_stopword(w)
        || matches!(
            w,
            "is" | "are"
                | "was"
                | "were"
                | "be"
                | "been"
                | "have"
                | "has"
                | "had"
                | "do"
                | "does"
                | "did"
                | "and"
                | "or"
                | "but"
                | "not"
                | "of"
                | "into"
                | "about"
                | "over"
                | "under"
                | "using"
                | "used"
                | "tried"
                | "made"
                | "make"
                | "went"
                | "said"
                | "found"
                | "know"
                | "want"
                | "need"
                | "work"
                | "worked"
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_embedder_ranks_similar_texts_higher() {
        let emb = LocalHashEmbedder::default();
        let vecs = emb
            .embed(&[
                "PostgreSQL connection pool deadlock during migration",
                "Database migration hit a PostgreSQL pool deadlock",
                "Sunny beach vacation in Hawaii with surfboards",
            ])
            .unwrap();

        let sim_related = cosine_similarity(&vecs[0], &vecs[1]);
        let sim_unrelated = cosine_similarity(&vecs[0], &vecs[2]);
        assert!(sim_related > sim_unrelated + 0.25);
    }

    #[test]
    fn long_content_is_chunked_without_losing_words() {
        let text = std::iter::repeat_n("alpha", 5000)
            .collect::<Vec<_>>()
            .join(" ");
        let chunks = split_content_chunks(&text, 1000);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 1000));
        let words: usize = chunks
            .iter()
            .map(|chunk| chunk.split_whitespace().count())
            .sum();
        assert_eq!(words, 5000);
    }

    #[test]
    fn entity_extraction_skips_common_titles_and_possessives() {
        let entities = extract_entities_from_text("Our team met Dr. Smith.");
        assert!(!entities.iter().any(|e| e.name.eq_ignore_ascii_case("our")));
        assert!(!entities.iter().any(|e| e.name.eq_ignore_ascii_case("dr")));
        assert!(entities.iter().any(|e| e.name == "Smith"));
    }

    #[test]
    fn relation_keywords_require_word_boundaries() {
        assert!(!contains_keyword("authentication service", "then"));
        assert!(contains_keyword("we deployed then restarted", "then"));
    }

    #[test]
    fn rfc3339_parsing_rejects_non_dates() {
        assert!(parse_rfc3339(Some("2025-01-02T03:04:05Z")).is_some());
        assert!(parse_rfc3339(Some("yesterday")).is_none());
    }

    #[test]
    fn heuristic_extracts_world_vs_experience_and_entities() {
        let llm = HeuristicLlm;
        let facts = llm
            .extract_facts(
                "PostgreSQL uses MVCC for concurrency. I tried running alembic_migration yesterday and hit a deadlock.",
                None,
                None,
                Utc::now(),
                None,
            )
            .unwrap();

        assert_eq!(facts.len(), 2);
        assert_eq!(facts[0].kind, MemoryKind::World);
        assert_eq!(facts[1].kind, MemoryKind::Experience);
        assert!(facts[0].entities.iter().any(|e| e.name == "PostgreSQL"));
        assert!(
            facts[1]
                .entities
                .iter()
                .any(|e| e.name == "alembic_migration")
        );
    }
}
