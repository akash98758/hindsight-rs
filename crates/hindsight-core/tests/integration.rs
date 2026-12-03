use chrono::{TimeZone, Utc};
use hindsight_core::{
    Disposition, HindsightEngine, MemoryKind, MentalModelKind, RecallBudget, RecallRequest,
    ReflectRequest, RetainItem,
};

#[test]
fn full_retain_recall_consolidate_reflect_lifecycle() {
    let engine = HindsightEngine::open_in_memory().unwrap();

    // 1. Create a bank with custom mission and CARA disposition
    let bank = engine
        .create_bank(
            "eng-agent",
            Some("Engineering Agent"),
            Some("Track database architecture, outages, and deployment lessons"),
            Disposition::new(4, 4, 4),
        )
        .unwrap();
    assert_eq!(bank.id, "eng-agent");
    assert_eq!(bank.disposition.skepticism, 4);

    // 2. Retain world facts and experiences across distinct dates
    let march = Utc.with_ymd_and_hms(2026, 3, 12, 10, 0, 0).unwrap();
    let april = Utc.with_ymd_and_hms(2026, 4, 10, 14, 0, 0).unwrap();

    let mut item1 = RetainItem::new(
        "The billing service uses PostgreSQL with pgvector for embeddings. Alice migrated billing_db to PostgreSQL 16.",
    );
    item1.timestamp = Some(march);
    item1.tags = vec!["infra".into()];

    let mut item2 = RetainItem::new(
        "I tried running alembic_migration without a lock_timeout and PostgreSQL hit a deadlock on billing_db.",
    );
    item2.timestamp = Some(april);
    item2.tags = vec!["incident".into()];

    let r1 = engine.retain("eng-agent", item1).unwrap();
    let r2 = engine.retain("eng-agent", item2).unwrap();
    assert_eq!(r1.memories_created, 2);
    assert_eq!(r2.memories_created, 1);
    assert_eq!(r2.facts[0].kind, MemoryKind::Experience);

    // 3. Recall via TEMPR (BM25 + Semantic + Entity Graph + Temporal)
    let mut recall_req =
        RecallRequest::new("eng-agent", "Why did PostgreSQL deadlock in billing_db?");
    recall_req.budget = RecallBudget::High;
    let recalled = engine.recall(recall_req).unwrap();
    assert!(!recalled.memories.is_empty());
    assert!(recalled.memories[0].memory.content.contains("deadlock"));
    // Multi-arm scores should be populated
    assert!(recalled.memories[0].scores.rrf > 0.0);

    // 4. Temporal query filtering
    let mut time_req = RecallRequest::new("eng-agent", "billing migration in March 2026");
    time_req.after = Some(Utc.with_ymd_and_hms(2026, 3, 1, 0, 0, 0).unwrap());
    time_req.before = Some(Utc.with_ymd_and_hms(2026, 3, 31, 23, 59, 59).unwrap());
    let march_res = engine.recall(time_req).unwrap();
    assert!(!march_res.memories.is_empty());
    assert!(
        march_res
            .memories
            .iter()
            .all(|m| !m.memory.content.contains("deadlock"))
    );

    // 5. Consolidate facts + experiences into Observations
    let cons = engine.consolidate("eng-agent").unwrap();
    assert_eq!(cons.facts_processed, 3);
    assert!(cons.observations_created >= 1);

    let stats = engine.stats("eng-agent").unwrap();
    assert_eq!(stats.world_count, 2);
    assert_eq!(stats.experience_count, 1);
    assert!(stats.observation_count >= 1);
    // Facts with no corroborating sibling are deferred, not silently retired.
    assert_eq!(stats.unconsolidated_count, cons.facts_deferred as u64);

    // 6. Mental Model + Reflect
    let mm = engine
        .create_mental_model(
            "eng-agent",
            "billing-db-overview",
            "What database does billing use and what risks exist?",
            vec![],
        )
        .unwrap();
    assert!(!mm.content.is_empty());

    let refl = engine
        .reflect(ReflectRequest::new(
            "eng-agent",
            "What happened with PostgreSQL and billing_db?",
        ))
        .unwrap();
    assert!(refl.answer.contains("Mental Models"));
    assert!(refl.answer.contains("Disposition Notes"));
    assert!(!refl.citations.is_empty());

    // 7. Export & roundtrip import into a second in-memory engine
    let final_stats = engine.stats("eng-agent").unwrap();
    let exported = engine.export_bank("eng-agent").unwrap();
    let engine2 = HindsightEngine::open_in_memory().unwrap();
    let imported_stats = engine2.import_bank(exported).unwrap();
    assert_eq!(imported_stats.world_count, final_stats.world_count);
    assert_eq!(
        imported_stats.experience_count,
        final_stats.experience_count
    );
    assert_eq!(
        imported_stats.observation_count,
        final_stats.observation_count
    );
    assert_eq!(
        imported_stats.mental_model_count,
        final_stats.mental_model_count
    );
    assert_eq!(imported_stats.mental_model_count, 1);
}

#[test]
fn graph_traversal_connects_multi_hop_entities() {
    let engine = HindsightEngine::open_in_memory().unwrap();
    engine
        .create_bank("graph-test", None, None, Disposition::default())
        .unwrap();

    engine
        .retain(
            "graph-test",
            RetainItem::new("ServiceAlpha depends on AuthBroker for JWT verification."),
        )
        .unwrap();
    engine
        .retain(
            "graph-test",
            RetainItem::new("AuthBroker uses RedisCluster for token revocation."),
        )
        .unwrap();

    let (seed, edges) = engine
        .entity_graph("graph-test", "ServiceAlpha", 2)
        .unwrap();
    assert_eq!(seed.name, "ServiceAlpha");
    assert!(edges.len() >= 2);
}

fn observations(engine: &HindsightEngine, bank: &str) -> Vec<hindsight_core::MemoryUnit> {
    engine
        .export_bank(bank)
        .unwrap()
        .memories
        .into_iter()
        .filter(|m| m.kind == MemoryKind::Observation)
        .collect()
}

#[test]
fn consolidation_refines_existing_observation_instead_of_duplicating() {
    let engine = HindsightEngine::open_in_memory().unwrap();
    engine
        .create_bank("refine", None, None, Disposition::default())
        .unwrap();

    engine
        .retain(
            "refine",
            RetainItem::new("PostgreSQL uses MVCC. PostgreSQL uses WAL for durability."),
        )
        .unwrap();
    let first = engine.consolidate("refine").unwrap();
    assert!(first.observations_created >= 1);

    let stats_before = engine.stats("refine").unwrap();
    let obs_before = observations(&engine, "refine");
    assert_eq!(obs_before.len(), stats_before.observation_count as usize);
    let proof_before = obs_before
        .iter()
        .map(|o| o.proof_count())
        .max()
        .unwrap_or(0);
    assert!(obs_before.iter().any(|o| !o.evidence_quotes().is_empty()));

    engine
        .retain(
            "refine",
            RetainItem::new("PostgreSQL supports JSONB. PostgreSQL added partitioning."),
        )
        .unwrap();
    let second = engine.consolidate("refine").unwrap();
    assert!(second.observations_updated >= 1);

    let stats_after = engine.stats("refine").unwrap();
    assert_eq!(
        stats_after.observation_count,
        stats_before.observation_count
    );

    let obs_after = observations(&engine, "refine");
    let proof_after = obs_after.iter().map(|o| o.proof_count()).max().unwrap_or(0);
    assert!(proof_after > proof_before);
}

#[test]
fn decision_mental_model_kind_is_persisted_and_reflected() {
    let engine = HindsightEngine::open_in_memory().unwrap();
    engine
        .create_bank("mm", None, None, Disposition::default())
        .unwrap();
    engine
        .retain(
            "mm",
            RetainItem::new("We decided to use PostgreSQL for the billing database."),
        )
        .unwrap();

    let created = engine
        .create_mental_model_with_kind(
            "mm",
            "db-choice",
            "What database did we choose?",
            vec![],
            "decision",
        )
        .unwrap();
    assert_eq!(created.kind, MentalModelKind::Decision);

    let fetched = engine.get_mental_model("mm", "db-choice").unwrap();
    assert_eq!(fetched.kind, MentalModelKind::Decision);
    assert!(
        engine
            .list_mental_models("mm")
            .unwrap()
            .iter()
            .any(|m| m.kind == MentalModelKind::Decision)
    );

    let reflected = engine
        .reflect(ReflectRequest::new("mm", "database choice"))
        .unwrap();
    assert!(reflected.answer.contains("Decision Models"));
}

#[test]
fn http_dispatch_covers_retain_recall_and_stats() {
    let engine = HindsightEngine::open_in_memory().unwrap();

    let (status, _) = hindsight_core::http::dispatch(
        &engine,
        "POST",
        "/banks",
        br#"{"id":"http","mission":"REST parity"}"#,
    );
    assert_eq!(status, 200);

    let (status, _) = hindsight_core::http::dispatch(
        &engine,
        "POST",
        "/banks/http/retain",
        br#"{"content":"Alice deployed PostgreSQL to production."}"#,
    );
    assert_eq!(status, 200);

    let (status, body) = hindsight_core::http::dispatch(
        &engine,
        "POST",
        "/banks/http/recall",
        br#"{"query":"PostgreSQL deployment"}"#,
    );
    assert_eq!(status, 200);
    assert!(
        body["memories"]
            .as_array()
            .map(|a| !a.is_empty())
            .unwrap_or(false)
    );
    let (status, stats) = hindsight_core::http::dispatch(&engine, "GET", "/banks/http/stats", b"");
    assert_eq!(status, 200);
    let total_facts =
        stats["world_count"].as_u64().unwrap() + stats["experience_count"].as_u64().unwrap();
    assert!(total_facts >= 1);

    let (status, _) = hindsight_core::http::dispatch(&engine, "GET", "/health", b"");
    assert_eq!(status, 200);
}
