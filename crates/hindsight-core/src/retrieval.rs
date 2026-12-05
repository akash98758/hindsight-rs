use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Utc};

use crate::error::Result;
use crate::provider::{Embedder, canonicalize, extract_entities_from_text, tokenize_normalized};
use crate::store::{GraphSearchParams, SqliteStore};
use crate::temporal::extract_temporal_window;
use crate::types::{
    MemoryKind, MentalModel, RecallRequest, RecallResult, RetrievalScores, ScoredMemory,
    TemporalWindow, estimate_tokens,
};

const RRF_K: f32 = 60.0;

/// Executes Hindsight's TEMPR 4-way retrieval (Semantic, BM25, Entity Graph, Temporal),
/// fuses rankings via Reciprocal Rank Fusion (RRF), applies cross-feature reranking,
/// and trims results to the requested token budget.
pub fn execute_tempr_recall(
    store: &SqliteStore,
    embedder: &dyn Embedder,
    req: &RecallRequest,
    anchor: DateTime<Utc>,
) -> Result<RecallResult> {
    let candidate_limit = req.budget.candidate_limit();
    let graph_depth = req.budget.graph_depth();

    // Determine temporal window (explicit after/before overrides or complements natural language)
    let nl_window = extract_temporal_window(&req.query, anchor);
    let effective_window = merge_temporal_windows(req.after, req.before, nl_window.as_ref());
    let has_explicit_time = effective_window.is_some();

    // Extract seed entities from the query for graph activation
    let seed_entities: Vec<String> = extract_entities_from_text(&req.query)
        .into_iter()
        .map(|e| e.name)
        .collect();

    // Arm 1: Dense Semantic Vector Similarity
    let query_vec = embedder.embed_one(&req.query)?;
    let semantic = store.search_semantic(
        &req.bank_id,
        &query_vec,
        embedder.name(),
        &req.kinds,
        &req.tags,
        candidate_limit,
    )?;
    let sem_hits = semantic.hits;
    let mut warnings = Vec::new();
    if semantic.mismatched > 0 {
        warnings.push(format!(
            "{} memor{} in this bank were embedded with a different model or dimension than the current embedder ({}); re-run `reindex` to rebuild them.",
            semantic.mismatched,
            if semantic.mismatched == 1 { "y" } else { "ies" },
            embedder.name()
        ));
    }

    // Arm 2: Sparse Keyword Search (FTS5 BM25)
    let bm25_hits = store.search_bm25(
        &req.bank_id,
        &req.query,
        &req.kinds,
        &req.tags,
        candidate_limit,
    )?;

    // Arm 3: Entity-Graph Spreading Activation
    let graph_hits = store.search_graph(&GraphSearchParams {
        bank_id: &req.bank_id,
        seed_names: &seed_entities,
        query: &req.query,
        max_depth: graph_depth,
        kinds: &req.kinds,
        tags: &req.tags,
        limit: candidate_limit,
    })?;

    // Arm 4: Temporal Window & Recency Search
    let temporal_hits = store.search_temporal(
        &req.bank_id,
        effective_window.as_ref(),
        anchor,
        &req.kinds,
        &req.tags,
        candidate_limit,
    )?;

    // Reciprocal Rank Fusion (RRF)
    let mut scores_by_id: HashMap<String, RetrievalScores> = HashMap::new();
    let mut arm_hits_count: HashMap<String, usize> = HashMap::new();

    let mut apply_arm =
        |hits: &[(String, f32)], weight: f32, setter: fn(&mut RetrievalScores, f32)| {
            for (rank, (id, raw_score)) in hits.iter().enumerate() {
                let entry = scores_by_id.entry(id.clone()).or_default();
                setter(entry, *raw_score);
                entry.rrf += weight / (RRF_K + (rank as f32 + 1.0));
                *arm_hits_count.entry(id.clone()).or_insert(0) += 1;
            }
        };

    apply_arm(&sem_hits, 1.0, |s, v| s.semantic = v);
    apply_arm(&bm25_hits, 1.0, |s, v| s.bm25 = v);
    apply_arm(&graph_hits, 0.9, |s, v| s.graph = v);
    let temporal_weight = if has_explicit_time { 1.15 } else { 0.7 };
    apply_arm(&temporal_hits, temporal_weight, |s, v| s.temporal = v);

    // Filter out items that ONLY matched via passive recency (no semantic, bm25, or graph signal)
    // unless the query explicitly asked for a time window.
    if !has_explicit_time {
        scores_by_id.retain(|_, s| s.semantic > 0.0 || s.bm25 > 0.0 || s.graph > 0.0);
    }

    // Apply hard time bounds before normalizing RRF, otherwise out-of-window
    // memories can set max_rrf and distort every surviving score.
    if req.after.is_some() || req.before.is_some() {
        scores_by_id.retain(|id, _| {
            let Ok(mem) = store.get_memory(id) else {
                return false;
            };
            if let Some(after) = req.after {
                let t = mem
                    .occurred_end
                    .or(mem.occurred_start)
                    .unwrap_or(mem.mentioned_at);
                if t < after {
                    return false;
                }
            }
            if let Some(before) = req.before {
                let t = mem.occurred_start.unwrap_or(mem.mentioned_at);
                if t > before {
                    return false;
                }
            }
            true
        });
    }

    let max_rrf = scores_by_id
        .values()
        .map(|s| s.rrf)
        .fold(0.0_f32, f32::max)
        .max(1e-6);

    let query_tokens: HashSet<String> = tokenize_normalized(&req.query).into_iter().collect();
    let seed_canons: HashSet<String> = seed_entities.iter().map(|s| canonicalize(s)).collect();

    let mut candidates: Vec<ScoredMemory> = Vec::with_capacity(scores_by_id.len());
    for (id, mut scores) in scores_by_id {
        let Ok(mem) = store.get_memory(&id) else {
            continue;
        };

        // Hard filter if explicit after/before bounds were given
        if let Some(after) = req.after {
            let t = mem
                .occurred_end
                .or(mem.occurred_start)
                .unwrap_or(mem.mentioned_at);
            if t < after {
                continue;
            }
        }
        if let Some(before) = req.before {
            let t = mem.occurred_start.unwrap_or(mem.mentioned_at);
            if t > before {
                continue;
            }
        }

        let entities = store.get_entities_for_memory(&id)?;
        let entity_overlap = if seed_canons.is_empty() {
            0.0
        } else {
            let matched = entities
                .iter()
                .filter(|e| seed_canons.contains(&canonicalize(e)))
                .count();
            matched as f32 / seed_canons.len() as f32
        };

        let mem_tokens: HashSet<String> = tokenize_normalized(&mem.content).into_iter().collect();
        let token_overlap = if query_tokens.is_empty() {
            0.0
        } else {
            let matched = query_tokens.intersection(&mem_tokens).count();
            matched as f32 / query_tokens.len() as f32
        };

        let multi_arm_bonus =
            ((arm_hits_count.get(&id).copied().unwrap_or(1) as f32 - 1.0) * 0.12).min(0.36);
        let kind_bonus = match mem.kind {
            MemoryKind::Observation => 0.08,
            MemoryKind::Experience | MemoryKind::World => 0.0,
        };

        let rerank = (0.35 * scores.semantic
            + 0.25 * scores.bm25
            + 0.20 * entity_overlap
            + 0.15 * token_overlap
            + 0.10 * scores.temporal
            + multi_arm_bonus
            + kind_bonus)
            * mem.confidence.clamp(0.5, 1.0);

        let norm_rrf = scores.rrf / max_rrf;
        scores.rerank = rerank;
        scores.final_score = 0.60 * norm_rrf + 0.40 * rerank.min(1.5);

        candidates.push(ScoredMemory {
            memory: mem,
            entities,
            scores,
        });
    }

    candidates.sort_by(|a, b| b.scores.final_score.total_cmp(&a.scores.final_score));

    // Check Mental Models first (hierarchical memory ladder)
    let mental_models = if req.include_mental_models {
        select_relevant_mental_models(store, &req.bank_id, &req.query, &req.tags)?
    } else {
        Vec::new()
    };

    // Pack memories up to token budget and optional item limit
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

    Ok(RecallResult {
        bank_id: req.bank_id.clone(),
        query: req.query.clone(),
        mental_models,
        memories: selected,
        total_tokens: used_tokens,
        temporal_window: effective_window,
        warnings,
    })
}

fn merge_temporal_windows(
    after: Option<DateTime<Utc>>,
    before: Option<DateTime<Utc>>,
    nl: Option<&TemporalWindow>,
) -> Option<TemporalWindow> {
    if after.is_none() && before.is_none() {
        return nl.cloned();
    }
    Some(TemporalWindow {
        start: after.or_else(|| nl.and_then(|w| w.start)),
        end: before.or_else(|| nl.and_then(|w| w.end)),
        matched_phrase: nl.and_then(|w| w.matched_phrase.clone()),
    })
}

/// Picks mental models whose name or source query genuinely overlaps the query.
/// Content tokens are excluded from the match so models do not surface for every
/// question ("What is the capital of France?" used to pull in unrelated models via
/// "what" and "is"), and a minimum content-bearing overlap is required.
fn select_relevant_mental_models(
    store: &SqliteStore,
    bank_id: &str,
    query: &str,
    tags: &[String],
) -> Result<Vec<MentalModel>> {
    let models = store.list_mental_models(bank_id)?;
    if models.is_empty() {
        return Ok(Vec::new());
    }

    let q_tokens = identity_words(query);
    if q_tokens.is_empty() {
        return Ok(Vec::new());
    }
    let mut scored: Vec<(f32, MentalModel)> = Vec::new();

    for mm in models {
        if !tags.is_empty() && !tags.iter().any(|t| mm.tags.contains(t)) {
            continue;
        }
        let identity = format!("{} {}", mm.name, mm.source_query);
        let identity_tokens = identity_words(&identity);
        let overlap = q_tokens.intersection(&identity_tokens).count();
        if overlap > 0 {
            scored.push((overlap as f32 / q_tokens.len().max(1) as f32, mm));
        }
    }

    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    Ok(scored.into_iter().take(3).map(|(_, m)| m).collect())
}

/// Content-bearing identity tokens. Unlike `tokenize_normalized`, this splits on
/// `_` and `-` too, so `billing_db` matches a `billing-db-overview` model, while
/// common words are dropped so unrelated models do not surface for every question.
fn identity_words(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| s.len() >= 2)
        .filter(|t| !is_common_word(t))
        .collect()
}

/// Content-bearing-word test shared with the provider's stopword list.
fn is_common_word(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "a"
            | "an"
            | "and"
            | "or"
            | "but"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "do"
            | "does"
            | "did"
            | "have"
            | "has"
            | "had"
            | "will"
            | "would"
            | "can"
            | "could"
            | "should"
            | "of"
            | "in"
            | "on"
            | "at"
            | "to"
            | "for"
            | "with"
            | "from"
            | "by"
            | "as"
            | "it"
            | "its"
            | "this"
            | "that"
            | "these"
            | "those"
            | "there"
            | "here"
            | "what"
            | "which"
            | "who"
            | "whom"
            | "whose"
            | "when"
            | "where"
            | "why"
            | "how"
            | "not"
            | "no"
    )
}

#[cfg(test)]
mod temporal_window_tests {
    use super::*;
    use chrono::{Datelike, TimeZone, Utc};

    #[test]
    fn test_merge_temporal_windows() {
        let anchor = Utc.with_ymd_and_hms(2026, 4, 15, 12, 0, 0).unwrap();
        let nl_window = extract_temporal_window("this month", anchor);

        // Test that explicit params override NL window
        let explicit_after = Utc.with_ymd_and_hms(2026, 3, 1, 0, 0, 0).unwrap();
        let merged = merge_temporal_windows(Some(explicit_after), None, nl_window.as_ref());

        assert_eq!(merged.unwrap().start, Some(explicit_after));

        // Test combining explicit and NL
        let nl_window2 = extract_temporal_window("March 2026", anchor);
        let explicit_before = Utc.with_ymd_and_hms(2026, 3, 15, 0, 0, 0).unwrap();
        let merged2 =
            merge_temporal_windows(None, Some(explicit_before), nl_window2.as_ref()).unwrap();

        assert_eq!(merged2.start.unwrap().day(), 1); // From NL
        assert_eq!(merged2.end, Some(explicit_before)); // From explicit

        // Test no explicit params, just NL
        let merged3 = merge_temporal_windows(None, None, nl_window.as_ref());
        assert!(merged3.is_some());

        // Test no NL, just explicit
        let merged4 = merge_temporal_windows(
            Some(Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap()),
            Some(Utc.with_ymd_and_hms(2026, 12, 31, 0, 0, 0).unwrap()),
            None,
        )
        .unwrap();

        assert_eq!(merged4.matched_phrase, None);
    }
}
