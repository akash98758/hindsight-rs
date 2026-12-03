//! `hindsight-core` — A local-first Rust alternative to Vectorize Hindsight.
//!
//! Provides a biomimetic long-term memory engine for AI agents with:
//! - Isolated **Memory Banks** (`world`, `experience`, `observation`, `mental_models`)
//! - **Retain**: fact decomposition, entity extraction, and graph link construction
//! - **Recall (TEMPR)**: 4-way retrieval (Semantic, BM25 FTS5, Entity Graph, Temporal)
//!   fused with Reciprocal Rank Fusion (RRF) and cross-feature reranking
//! - **Consolidate**: synthesizes raw facts & experiences into observations
//! - **Reflect**: hierarchical synthesis respecting CARA disposition parameters

pub mod engine;
pub mod error;
pub mod http;
pub mod mcp;
pub mod provider;
pub mod retrieval;
pub mod store;
pub mod temporal;
pub mod types;

pub use engine::HindsightEngine;
pub use error::{HindsightError, Result};
pub use provider::{
    Embedder, HeuristicLlm, LlmProvider, LocalHashEmbedder, OpenAiEmbedder, OpenAiLlm,
};
pub use store::SqliteStore;
pub use types::{
    BankExport, BankStats, Citation, ConsolidateResult, Disposition, Entity, EntityLink,
    EntityNeighborhood, GraphEdge, MemoryBank, MemoryEntityLink, MemoryKind, MemoryUnit,
    MentalModel, MentalModelKind, RecallBudget, RecallRequest, RecallResult, ReflectRequest,
    ReflectResult, RetainItem, RetainResult, RetrievalScores, ScoredMemory, TemporalWindow,
};
