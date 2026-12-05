//! Regression tests for the v0.2.0 pre-launch review fixes.

use hindsight_core::store::GraphSearchParams;
use hindsight_core::{Disposition, HindsightEngine, RecallRequest, RetainItem};

fn engine() -> HindsightEngine {
    let e = HindsightEngine::open_in_memory().unwrap();
    e.create_bank("b", None, None, Disposition::default())
        .unwrap();
    e
}

#[test]
fn retain_dedupes_identical_content_within_a_bank() {
    let e = engine();
    let first = e.retain("b", RetainItem::new("The sky is blue.")).unwrap();
    assert_eq!(first.memories_created, 1);

    let second = e.retain("b", RetainItem::new("The sky is blue.")).unwrap();
    assert_eq!(second.memories_created, 0);
    assert_eq!(second.memories_skipped, 1);

    let stats = e.stats("b").unwrap();
    assert_eq!(stats.world_count + stats.experience_count, 1);
}

#[test]
fn reindex_reembeds_all_memories_in_a_bank() {
    let e = engine();
    e.retain("b", RetainItem::new("PostgreSQL uses MVCC."))
        .unwrap();
    e.retain("b", RetainItem::new("Redis stores cache entries."))
        .unwrap();

    let updated = e.reindex(Some("b"), 1).unwrap();
    assert_eq!(updated, 2);
}

#[test]
fn re_retaining_a_document_replaces_its_prior_facts() {
    let e = engine();

    let mut doc = RetainItem::new("Alpha service uses Redis for caching.");
    doc.document_id = Some("doc-1".to_string());
    let first = e.retain("b", doc).unwrap();
    assert_eq!(first.memories_created, 1);

    let mut doc = RetainItem::new("Alpha service uses Memcached for caching.");
    doc.document_id = Some("doc-1".to_string());
    let second = e.retain("b", doc).unwrap();
    assert_eq!(second.memories_replaced, 1);
    assert_eq!(second.memories_created, 1);

    let stats = e.stats("b").unwrap();
    assert_eq!(stats.world_count + stats.experience_count, 1);
}

#[test]
fn consolidate_defers_a_lone_fact_instead_of_destroying_it() {
    let e = engine();
    e.retain("b", RetainItem::new("Neptune has the strongest winds."))
        .unwrap();

    let cons = e.consolidate("b").unwrap();
    assert_eq!(cons.facts_processed, 1);
    assert_eq!(cons.observations_created, 0);
    assert_eq!(cons.facts_deferred, 1);
    assert_eq!(cons.unconsolidated_remaining, 1);

    // The fact is still there to corroborate later.
    let stats = e.stats("b").unwrap();
    assert_eq!(stats.world_count + stats.experience_count, 1);
}

#[test]
fn consolidate_pages_through_a_large_bank() {
    let e = engine();
    for i in 0..250 {
        e.retain("b", RetainItem::new(format!("Node{i} stores shard{i}.")))
            .unwrap();
    }

    let cons = e.consolidate("b").unwrap();
    assert_eq!(cons.facts_processed, 250);
    assert_eq!(cons.facts_deferred, 250);
    assert_eq!(cons.unconsolidated_remaining, 250);
}

#[test]
fn hyphenated_query_does_not_break_bm25() {
    let e = engine();
    e.retain(
        "b",
        RetainItem::new("The on-call rotation is weekly and escalates to the lead."),
    )
    .unwrap();

    // Unquoted `on-cal*` used to be parsed as an FTS5 column filter and panic.
    let res = e
        .recall(RecallRequest::new("b", "Who is on-call this week?"))
        .unwrap();
    assert!(res.query.contains("on-call"));
}

#[test]
fn graph_seed_does_not_partial_match_shorter_names() {
    let e = engine();
    for svc in ["Service1", "Service12", "Service123"] {
        e.retain("b", RetainItem::new(format!("{svc} handles payments.")))
            .unwrap();
    }

    let store = e.store();
    let seed = ["Service123".to_string()];
    let hits = store
        .search_graph(&GraphSearchParams {
            bank_id: "b",
            seed_names: &seed,
            query: "",
            max_depth: 1,
            kinds: &[],
            tags: &[],
            limit: 40,
        })
        .unwrap();

    assert_eq!(hits.len(), 1, "only Service123's memory should activate");
    let mem = store.get_memory(&hits[0].0).unwrap();
    assert!(mem.content.contains("Service123"));
}

#[test]
fn export_import_preserves_memory_entity_links() {
    let e = engine();
    e.retain(
        "b",
        RetainItem::new("Kafka streams events into Flink for processing."),
    )
    .unwrap();

    let export = e.export_bank("b").unwrap();
    assert!(
        !export.memory_entities.is_empty(),
        "export must carry memory↔entity memberships"
    );

    let e2 = HindsightEngine::open_in_memory().unwrap();
    e2.import_bank(export).unwrap();

    // The graph arm only works if memberships were restored.
    let store = e2.store();
    let seed = ["Kafka".to_string()];
    let hits = store
        .search_graph(&GraphSearchParams {
            bank_id: "b",
            seed_names: &seed,
            query: "",
            max_depth: 1,
            kinds: &[],
            tags: &[],
            limit: 10,
        })
        .unwrap();
    assert!(!hits.is_empty(), "imported graph must still activate");
}

#[test]
fn huge_relative_offset_does_not_panic() {
    let e = engine();
    e.retain("b", RetainItem::new("A deployment happened recently."))
        .unwrap();

    // `anchor - Duration::days(n)` used to panic on overflow for huge n.
    let res = e
        .recall(RecallRequest::new(
            "b",
            "what happened 999999999999 days ago?",
        ))
        .unwrap();
    assert!(res.temporal_window.is_none());
}

#[test]
fn mental_model_refresh_does_not_accumulate_its_own_output() {
    let e = engine();
    e.retain(
        "b",
        RetainItem::new("PostgreSQL uses MVCC for concurrency control."),
    )
    .unwrap();
    e.create_mental_model("b", "pg", "How does PostgreSQL handle concurrency?", vec![])
        .unwrap();

    let first = e.get_mental_model("b", "pg").unwrap().content.len();
    for _ in 0..4 {
        e.refresh_mental_model("b", "pg").unwrap();
    }
    let last = e.get_mental_model("b", "pg").unwrap().content.len();

    assert!(
        last <= first + 100,
        "content grew from {first} to {last} across refreshes (nesting)"
    );
}
