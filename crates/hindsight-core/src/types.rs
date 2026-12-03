use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::error::{HindsightError, Result};

/// CARA-style disposition parameters (1 = low, 3 = neutral, 5 = high)
/// controlling how a memory bank evaluates evidence during `reflect`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Disposition {
    /// Higher values require stronger corroboration and highlight contradictions.
    pub skepticism: u8,
    /// Higher values favor exact facts and literal readings over loose inference.
    pub literalism: u8,
    /// Higher values weight first-person experiences and emotional/user context more strongly.
    pub empathy: u8,
}

impl Default for Disposition {
    fn default() -> Self {
        Self {
            skepticism: 3,
            literalism: 3,
            empathy: 3,
        }
    }
}

impl Disposition {
    /// Creates a new `Disposition`, clamping each axis to `[1, 5]`.
    pub fn new(skepticism: u8, literalism: u8, empathy: u8) -> Self {
        Self {
            skepticism: skepticism.clamp(1, 5),
            literalism: literalism.clamp(1, 5),
            empathy: empathy.clamp(1, 5),
        }
    }
}

/// Logical memory network within a memory bank.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    /// Objective, general truths about the world or domain.
    World,
    /// First-person records of the agent's or user's actions and outcomes.
    Experience,
    /// Consolidated, evidence-backed beliefs synthesized from multiple facts.
    Observation,
}

impl MemoryKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::World => "world",
            Self::Experience => "experience",
            Self::Observation => "observation",
        }
    }
}

impl fmt::Display for MemoryKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MemoryKind {
    type Err = HindsightError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "world" | "fact" | "facts" => Ok(Self::World),
            "experience" | "experiences" => Ok(Self::Experience),
            "observation" | "observations" | "opinion" => Ok(Self::Observation),
            other => Err(HindsightError::InvalidInput(format!(
                "unknown memory kind '{other}', expected world, experience, or observation"
            ))),
        }
    }
}

/// An isolated memory container with its own mission and CARA disposition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryBank {
    pub id: String,
    pub name: String,
    pub mission: String,
    pub disposition: Disposition,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// An atomic memory unit stored in SQLite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryUnit {
    pub id: String,
    pub bank_id: String,
    pub kind: MemoryKind,
    pub content: String,
    pub context: Option<String>,
    pub occurred_start: Option<DateTime<Utc>>,
    pub occurred_end: Option<DateTime<Utc>>,
    pub mentioned_at: DateTime<Utc>,
    pub confidence: f32,
    pub evidence_ids: Vec<String>,
    pub tags: Vec<String>,
    pub metadata: BTreeMap<String, serde_json::Value>,
    pub consolidated: bool,
    pub created_at: DateTime<Utc>,
    /// Source document this fact was extracted from. Retaining the same
    /// `document_id` again replaces its earlier facts instead of duplicating them.
    #[serde(default)]
    pub document_id: Option<String>,
}

impl MemoryUnit {
    /// Number of supporting facts behind a consolidated observation.
    /// Falls back to the evidence-id count when no explicit proof count is stored.
    pub fn proof_count(&self) -> usize {
        self.metadata
            .get("proof_count")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(self.evidence_ids.len())
    }

    /// Exact source snippets that back a consolidated observation.
    pub fn evidence_quotes(&self) -> Vec<String> {
        self.metadata
            .get("evidence_quotes")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// A named entity node in a bank's knowledge graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entity {
    pub id: String,
    pub bank_id: String,
    pub name: String,
    pub canonical_name: String,
    pub entity_type: String,
    pub summary: Option<String>,
    pub mention_count: u64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// A directed/labeled relationship edge between two entities backed by a memory unit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityLink {
    pub id: String,
    pub bank_id: String,
    pub source_entity_id: String,
    pub target_entity_id: String,
    pub relation: String,
    pub memory_id: String,
    pub weight: f32,
    pub created_at: DateTime<Utc>,
}

/// Resolved edge tuple `(source_entity, relation, target_entity, memory_id)`.
pub type GraphEdge = (Entity, String, Entity, String);

/// Seed entity and its connected neighborhood edges.
pub type EntityNeighborhood = (Entity, Vec<GraphEdge>);

/// Kind of standing summary a [`MentalModel`] holds.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum MentalModelKind {
    /// A refreshed overview of a topic.
    #[default]
    Summary,
    /// A recorded decision and its rationale.
    Decision,
    /// A standing instruction.
    Directive,
}

impl MentalModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Summary => "summary",
            Self::Decision => "decision",
            Self::Directive => "directive",
        }
    }
}

impl fmt::Display for MentalModelKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MentalModelKind {
    type Err = HindsightError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "summary" => Ok(Self::Summary),
            "decision" => Ok(Self::Decision),
            "directive" => Ok(Self::Directive),
            other => Err(HindsightError::InvalidInput(format!(
                "unknown mental model kind '{other}', expected summary, decision, or directive"
            ))),
        }
    }
}

/// A high-level standing summary refreshed over a bank's memories.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MentalModel {
    pub id: String,
    pub bank_id: String,
    pub name: String,
    pub source_query: String,
    pub content: String,
    #[serde(default)]
    pub kind: MentalModelKind,
    pub tags: Vec<String>,
    pub last_refreshed_at: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

/// Input payload for `retain`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetainItem {
    pub content: String,
    pub context: Option<String>,
    pub timestamp: Option<DateTime<Utc>>,
    pub kind_override: Option<MemoryKind>,
    pub tags: Vec<String>,
    pub metadata: BTreeMap<String, serde_json::Value>,
    /// Retain everything in this call as one document; a later retain with the same
    /// `document_id` replaces these facts.
    #[serde(default)]
    pub document_id: Option<String>,
}

impl RetainItem {
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            context: None,
            timestamp: None,
            kind_override: None,
            tags: Vec::new(),
            metadata: BTreeMap::new(),
            document_id: None,
        }
    }
}

/// Summary returned after retaining content into a memory bank.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetainResult {
    pub bank_id: String,
    pub memories_created: usize,
    /// Facts dropped because byte-identical content already exists in this bank.
    #[serde(default)]
    pub memories_skipped: usize,
    /// Facts removed because they belonged to an earlier retain of the same document.
    #[serde(default)]
    pub memories_replaced: usize,
    pub entities_linked: usize,
    pub links_created: usize,
    pub facts: Vec<MemoryUnit>,
}

/// Retrieval depth preset matching Hindsight's `low` / `mid` / `high` budgets.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum RecallBudget {
    Low,
    #[default]
    Mid,
    High,
}

impl RecallBudget {
    /// Candidate pool size fetched per retrieval arm.
    pub fn candidate_limit(self) -> usize {
        match self {
            Self::Low => 15,
            Self::Mid => 40,
            Self::High => 100,
        }
    }

    /// Maximum graph traversal hops.
    pub fn graph_depth(self) -> usize {
        match self {
            Self::Low => 1,
            Self::Mid => 2,
            Self::High => 3,
        }
    }
}

impl FromStr for RecallBudget {
    type Err = HindsightError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "mid" | "medium" => Ok(Self::Mid),
            "high" => Ok(Self::High),
            other => Err(HindsightError::InvalidInput(format!(
                "unknown recall budget '{other}', expected low, mid, or high"
            ))),
        }
    }
}

/// Parameters for TEMPR multi-strategy recall.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallRequest {
    pub bank_id: String,
    pub query: String,
    pub budget: RecallBudget,
    pub max_tokens: usize,
    pub limit: Option<usize>,
    pub kinds: Vec<MemoryKind>,
    pub tags: Vec<String>,
    pub after: Option<DateTime<Utc>>,
    pub before: Option<DateTime<Utc>>,
    pub include_mental_models: bool,
}

impl RecallRequest {
    pub fn new(bank_id: impl Into<String>, query: impl Into<String>) -> Self {
        Self {
            bank_id: bank_id.into(),
            query: query.into(),
            budget: RecallBudget::Mid,
            max_tokens: 4096,
            limit: None,
            kinds: Vec::new(),
            tags: Vec::new(),
            after: None,
            before: None,
            include_mental_models: true,
        }
    }
}

/// Detected or explicit temporal search window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalWindow {
    pub start: Option<DateTime<Utc>>,
    pub end: Option<DateTime<Utc>>,
    pub matched_phrase: Option<String>,
}

/// Breakdown of per-arm and fused scores for explainability.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RetrievalScores {
    pub semantic: f32,
    pub bm25: f32,
    pub graph: f32,
    pub temporal: f32,
    pub rrf: f32,
    pub rerank: f32,
    pub final_score: f32,
}

/// A retrieved memory unit with its linked entities and score breakdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredMemory {
    pub memory: MemoryUnit,
    pub entities: Vec<String>,
    pub scores: RetrievalScores,
}

/// Output of `recall`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallResult {
    pub bank_id: String,
    pub query: String,
    pub mental_models: Vec<MentalModel>,
    pub memories: Vec<ScoredMemory>,
    pub total_tokens: usize,
    pub temporal_window: Option<TemporalWindow>,
    /// Non-fatal problems noticed while answering, such as memories embedded by a
    /// different model than the one now configured.
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Parameters for `reflect`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectRequest {
    pub bank_id: String,
    pub query: String,
    pub budget: RecallBudget,
    pub max_tokens: usize,
    pub context: Option<String>,
    pub tags: Vec<String>,
}

impl ReflectRequest {
    pub fn new(bank_id: impl Into<String>, query: impl Into<String>) -> Self {
        Self {
            bank_id: bank_id.into(),
            query: query.into(),
            budget: RecallBudget::Mid,
            max_tokens: 4096,
            context: None,
            tags: Vec::new(),
        }
    }
}

/// Evidence citation attached to a `ReflectResult`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Citation {
    pub memory_id: String,
    pub kind: MemoryKind,
    pub content: String,
    pub occurred_at: DateTime<Utc>,
    /// Number of supporting facts for consolidated observations.
    #[serde(default)]
    pub proof_count: usize,
    /// Exact source snippets backing a consolidated observation.
    #[serde(default)]
    pub evidence_quotes: Vec<String>,
}

/// Output of `reflect`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflectResult {
    pub bank_id: String,
    pub query: String,
    pub answer: String,
    pub mental_models_used: Vec<String>,
    pub citations: Vec<Citation>,
    pub memories_consulted: usize,
    pub disposition_applied: Disposition,
}

/// Output of `consolidate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidateResult {
    pub bank_id: String,
    pub facts_processed: usize,
    pub observations_created: usize,
    pub observations_updated: usize,
    /// Facts that matched no other fact yet and stay unconsolidated until
    /// corroborating evidence arrives.
    #[serde(default)]
    pub facts_deferred: usize,
    /// Unconsolidated facts still in the bank after this run.
    #[serde(default)]
    pub unconsolidated_remaining: u64,
}

/// Aggregate counts for a memory bank.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BankStats {
    pub bank_id: String,
    pub world_count: u64,
    pub experience_count: u64,
    pub observation_count: u64,
    pub unconsolidated_count: u64,
    pub entity_count: u64,
    pub link_count: u64,
    pub mental_model_count: u64,
}

/// Memory-to-entity membership, exported so a bank's graph survives a round trip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEntityLink {
    pub memory_id: String,
    pub entity_id: String,
}

/// Complete JSON export of a memory bank.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BankExport {
    pub version: u32,
    pub exported_at: DateTime<Utc>,
    pub bank: MemoryBank,
    pub memories: Vec<MemoryUnit>,
    pub entities: Vec<Entity>,
    #[serde(default)]
    pub memory_entities: Vec<MemoryEntityLink>,
    pub links: Vec<EntityLink>,
    pub mental_models: Vec<MentalModel>,
}

/// Rough token estimate (~4 UTF-8 bytes per token, minimum 1).
pub fn estimate_tokens(text: &str) -> usize {
    (text.len() / 4).max(1)
}
