use chrono::{TimeZone, Utc};
use hindsight_core::{
    Disposition, HindsightEngine, MemoryKind, MentalModelKind, RecallBudget, RecallRequest,
    ReflectRequest, RetainItem,
    provider::{
        Embedder, HeuristicLlm, LocalHashEmbedder, canonicalize, extract_entities_from_text,
        l2_normalize, tokenize_normalized,
    },
};
use serde_json::{Value, json};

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
fn test_local_embedder_integration() {
    // Create an in-memory engine with the local hash embedder
    let engine = HindsightEngine::open_in_memory().unwrap();

    // Create a test bank
    let bank = engine
        .create_bank("embed-test", None, None, Disposition::default())
        .unwrap();
    assert_eq!(bank.id, "embed-test");

    // Use a document with distinct technical content
    let text = "PostgreSQL with pgvector extension for vector embeddings and similarity search.";

    // Retain some content
    let item = RetainItem::new(text);
    let result = engine.retain("embed-test", item).unwrap();
    assert!(result.memories_created > 0);

    // Recall by semantic similarity
    let mut recall_req = RecallRequest::new("embed-test", "How do we handle vector search?");
    recall_req.budget = RecallBudget::High;
    let recalled = engine.recall(recall_req).unwrap();

    // Should find relevant content based on semantic similarity
    assert!(!recalled.memories.is_empty());
    assert!(
        recalled.memories[0].memory.content.contains("pgvector")
            || recalled.memories[0].memory.content.contains("PostgreSQL")
    );

    // Test a different query
    let recall_req2 = RecallRequest::new("embed-test", "relational database storage");
    let recalled2 = engine.recall(recall_req2).unwrap();
    assert!(!recalled2.memories.is_empty());

    // Verify the scores are populated
    assert!(recalled.memories[0].scores.semantic > 0.0);
    assert!(recalled.memories[0].scores.bm25 > 0.0);
    assert!(recalled.memories[0].scores.rrf > 0.0);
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

    let (status, body) =
        hindsight_core::http::dispatch(&engine, "POST", "/banks/http/reindex", b"");
    assert_eq!(status, 200);
    assert!(body["reindexed"].as_u64().unwrap() >= 1);

    let (status, _) = hindsight_core::http::dispatch(&engine, "GET", "/health", b"");
    assert_eq!(status, 200);
}

#[test]
fn http_dispatch_end_to_end_all_routes() {
    let engine = HindsightEngine::open_in_memory().unwrap();

    // Service metadata & OPTIONS preflight
    let (status, root) = hindsight_core::http::dispatch(&engine, "GET", "/", b"");
    assert_eq!(status, 200);
    assert_eq!(root["name"], "hindsight-rs");

    let (status, _) = hindsight_core::http::dispatch(&engine, "OPTIONS", "/banks", b"");
    assert_eq!(status, 204);

    // Invalid JSON body -> 400
    let (status, _) = hindsight_core::http::dispatch(&engine, "POST", "/banks", b"{not-json");
    assert_eq!(status, 400);

    // Create, list, and show bank
    let (status, _) = hindsight_core::http::dispatch(
        &engine,
        "POST",
        "/banks",
        br#"{"id":"e2e","name":"E2E","mission":"End-to-end REST test","skepticism":4,"literalism":4,"empathy":4}"#,
    );
    assert_eq!(status, 200);

    let (status, banks) = hindsight_core::http::dispatch(&engine, "GET", "/banks", b"");
    assert_eq!(status, 200);
    assert_eq!(banks.as_array().unwrap().len(), 1);

    let (status, bank) = hindsight_core::http::dispatch(&engine, "GET", "/banks/e2e", b"");
    assert_eq!(status, 200);
    assert_eq!(bank["name"], "E2E");

    // Batch retain
    let (status, retained) = hindsight_core::http::dispatch(
        &engine,
        "POST",
        "/banks/e2e/retain",
        br#"{"items":[{"content":"Kafka streams events into Flink.","tags":["streaming"]},{"content":"Kafka partitions scale throughput.","tags":["streaming"]}]}"#,
    );
    assert_eq!(status, 200);
    assert_eq!(retained["memories_created"], 2);

    // Entities & graph
    let (status, entities) =
        hindsight_core::http::dispatch(&engine, "GET", "/banks/e2e/entities?limit=10", b"");
    assert_eq!(status, 200);
    assert!(!entities.as_array().unwrap().is_empty());

    let (status, graph) =
        hindsight_core::http::dispatch(&engine, "GET", "/banks/e2e/graph/Kafka?depth=2", b"");
    assert_eq!(status, 200);
    assert_eq!(graph["seed"]["name"], "Kafka");

    // Consolidate & reflect
    let (status, cons) =
        hindsight_core::http::dispatch(&engine, "POST", "/banks/e2e/consolidate", b"");
    assert_eq!(status, 200);
    assert_eq!(cons["observations_created"], 1);

    let (status, refl) = hindsight_core::http::dispatch(
        &engine,
        "POST",
        "/banks/e2e/reflect",
        br#"{"query":"How does Kafka work with Flink?","budget":"high"}"#,
    );
    assert_eq!(status, 200);
    assert!(refl["answer"].as_str().unwrap().contains("Kafka"));

    // Mental models CRUD + refresh
    let (status, mm) = hindsight_core::http::dispatch(
        &engine,
        "POST",
        "/banks/e2e/models",
        br#"{"name":"streaming-arch","query":"How does streaming work?","kind":"directive"}"#,
    );
    assert_eq!(status, 200);
    assert_eq!(mm["kind"], "directive");

    let (status, models) = hindsight_core::http::dispatch(&engine, "GET", "/banks/e2e/models", b"");
    assert_eq!(status, 200);
    assert_eq!(models.as_array().unwrap().len(), 1);

    let (status, fetched_mm) =
        hindsight_core::http::dispatch(&engine, "GET", "/banks/e2e/models/streaming-arch", b"");
    assert_eq!(status, 200);
    assert_eq!(fetched_mm["name"], "streaming-arch");

    let (status, _) = hindsight_core::http::dispatch(
        &engine,
        "POST",
        "/banks/e2e/models/streaming-arch/refresh",
        b"",
    );
    assert_eq!(status, 200);

    let (status, del_mm) =
        hindsight_core::http::dispatch(&engine, "DELETE", "/banks/e2e/models/streaming-arch", b"");
    assert_eq!(status, 200);
    assert_eq!(del_mm["deleted"], true);

    // Export, delete, and re-import bank
    let (status, exported) =
        hindsight_core::http::dispatch(&engine, "GET", "/banks/e2e/export", b"");
    assert_eq!(status, 200);

    let (status, deleted) = hindsight_core::http::dispatch(&engine, "DELETE", "/banks/e2e", b"");
    assert_eq!(status, 200);
    assert_eq!(deleted["deleted"], true);

    let (status, _) = hindsight_core::http::dispatch(&engine, "GET", "/banks/e2e", b"");
    assert_eq!(status, 404);

    let export_bytes = serde_json::to_vec(&exported).unwrap();
    let (status, imported) =
        hindsight_core::http::dispatch(&engine, "POST", "/banks/import", &export_bytes);
    assert_eq!(status, 200);
    assert_eq!(imported["bank_id"], "e2e");
}

#[test]
fn mcp_end_to_end_all_tools_and_error_handling() {
    let engine = HindsightEngine::open_in_memory().unwrap();

    // Parse error returns -32700
    let bad = hindsight_core::mcp::handle_line(&engine, "{invalid json").unwrap();
    let bad_val: Value = serde_json::from_str(&bad).unwrap();
    assert_eq!(bad_val["error"]["code"], -32700);

    // Notifications produce None
    let notif = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
    assert!(hindsight_core::mcp::handle_line(&engine, &notif.to_string()).is_none());

    // Ping
    let ping = hindsight_core::mcp::dispatch(&engine, "ping", &Value::Null).unwrap();
    assert!(ping.is_object());

    // Call tools end-to-end
    let call = |name: &str, arguments: Value| -> Value {
        let params = json!({"name": name, "arguments": arguments});
        let res = hindsight_core::mcp::dispatch(&engine, "tools/call", &params).unwrap();
        assert_eq!(res["isError"], false, "tool {name} failed: {res}");
        let text = res["content"][0]["text"].as_str().unwrap();
        serde_json::from_str(text).unwrap()
    };

    let created = call(
        "hindsight_create_bank",
        json!({"bank_id": "mcp-e2e", "name": "MCP E2E", "mission": "MCP test", "skepticism": 4}),
    );
    assert_eq!(created["id"], "mcp-e2e");

    let banks = call("hindsight_list_banks", json!({}));
    assert_eq!(banks.as_array().unwrap().len(), 1);

    let retained = call(
        "hindsight_retain",
        json!({
            "bank_id": "mcp-e2e",
            "content": "Redis caches auth tokens. Redis supports pubsub.",
            "tags": ["cache"],
            "auto_consolidate": true
        }),
    );
    assert_eq!(retained["retain"]["memories_created"], 2);
    assert_eq!(retained["consolidate"]["observations_created"], 1);

    let recalled = call(
        "hindsight_recall",
        json!({"bank_id": "mcp-e2e", "query": "Redis cache", "budget": "high"}),
    );
    assert!(!recalled["memories"].as_array().unwrap().is_empty());

    let stats = call("hindsight_stats", json!({"bank_id": "mcp-e2e"}));
    assert_eq!(stats["world_count"], 2);
    assert_eq!(stats["observation_count"], 1);

    let entities = call(
        "hindsight_entities",
        json!({"bank_id": "mcp-e2e", "limit": 5}),
    );
    assert!(!entities.as_array().unwrap().is_empty());

    let mm = call(
        "hindsight_create_mental_model",
        json!({"bank_id": "mcp-e2e", "name": "redis-overview", "query": "What does Redis do?", "kind": "summary"}),
    );
    assert_eq!(mm["name"], "redis-overview");

    let mm_list = call(
        "hindsight_list_mental_models",
        json!({"bank_id": "mcp-e2e"}),
    );
    assert_eq!(mm_list.as_array().unwrap().len(), 1);

    let mm_get = call(
        "hindsight_get_mental_model",
        json!({"bank_id": "mcp-e2e", "name": "redis-overview"}),
    );
    assert_eq!(mm_get["name"], "redis-overview");

    let mm_refreshed = call(
        "hindsight_refresh_mental_model",
        json!({"bank_id": "mcp-e2e", "name": "redis-overview"}),
    );
    assert_eq!(mm_refreshed["name"], "redis-overview");

    let reflected = call(
        "hindsight_reflect",
        json!({"bank_id": "mcp-e2e", "query": "How is Redis used?"}),
    );
    assert!(reflected["answer"].as_str().unwrap().contains("Redis"));

    let mm_del = call(
        "hindsight_delete_mental_model",
        json!({"bank_id": "mcp-e2e", "name": "redis-overview"}),
    );
    assert_eq!(mm_del["deleted"], true);

    // Unknown tool sets isError = true
    let bad_tool = hindsight_core::mcp::dispatch(
        &engine,
        "tools/call",
        &json!({"name": "nonexistent_tool", "arguments": {}}),
    )
    .unwrap();
    assert_eq!(bad_tool["isError"], true);
}

#[test]
fn embedder_dimension_mismatch_emits_recall_warning() {
    let store = hindsight_core::SqliteStore::open_in_memory().unwrap();
    let engine_384 = HindsightEngine::with_providers(
        store,
        Box::new(LocalHashEmbedder::new(384)),
        Box::new(HeuristicLlm),
    );
    engine_384
        .retain("warn-bank", RetainItem::new("PostgreSQL stores vectors."))
        .unwrap();

    // Search with a 64-dim embedder against the same store
    let small_embedder = LocalHashEmbedder::new(64);
    let qvec = small_embedder.embed_one("PostgreSQL").unwrap();
    let sem = engine_384
        .store()
        .search_semantic("warn-bank", &qvec, small_embedder.name(), &[], &[], 10)
        .unwrap();
    assert_eq!(sem.mismatched, 1);
    assert!(sem.hits.is_empty());
}

// Helper function to calculate dot product (cosine similarity for normalized vectors)
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }

    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[test]
fn test_local_hash_embedding() {
    let embedder = LocalHashEmbedder::default();

    // Test single embedding
    let vector = embedder.embed_one("This is a test sentence.").unwrap();
    assert_eq!(vector.len(), embedder.dimensions());

    // Test that similar sentences have similar vectors
    let vec1 = embedder.embed_one("database migration").unwrap();
    let vec2 = embedder.embed_one("migrating databases").unwrap();
    let vec3 = embedder.embed_one("completely unrelated topic").unwrap();

    // Simple cosine similarity check (dot product since vectors are normalized)
    let sim1 = dot_product(&vec1, &vec2);
    let sim2 = dot_product(&vec1, &vec3);

    // Similar sentences should have higher similarity
    assert!(sim1 > sim2);

    // Test that the vector is different from a zero vector
    let zero_vec = vec![0.0; embedder.dimensions()];
    let sim_zero = dot_product(&vec1, &zero_vec);
    assert!(sim_zero < 0.5);

    // Test batch embedding
    let texts = ["test one", "test two"];
    let vectors = embedder.embed(&texts).unwrap();
    assert_eq!(vectors.len(), 2);
    assert_eq!(vectors[0].len(), embedder.dimensions());
    assert_eq!(vectors[1].len(), embedder.dimensions());
}

#[test]
fn test_tokenize_normalized() {
    // Internal hyphens and underscores are preserved, 1-char tokens ("a") are filtered out
    assert_eq!(
        tokenize_normalized("This is a test-sentence_with symbols!"),
        vec!["this", "is", "test-sentence_with", "symbols"]
    );

    // Test filtering of short tokens (< 2 bytes)
    assert_eq!(
        tokenize_normalized("a b i"),
        Vec::<String>::new() // All tokens are too short
    );

    // Test trimming of special characters
    assert_eq!(
        tokenize_normalized("~~hello!! **world** --test--"),
        vec!["hello", "world", "test"]
    );

    // Test that underscores and hyphens are preserved inside tokens
    assert_eq!(
        tokenize_normalized("test_value with-hyphen"),
        vec!["test_value", "with-hyphen"]
    );
}

#[test]
fn test_canonicalize() {
    // Basic canonicalization
    assert_eq!(canonicalize("  PostgreSQL  "), "postgresql");

    // Multiple words
    assert_eq!(canonicalize("Vectorize Hindsight"), "vectorize hindsight");

    // Internal hyphens and underscores are lowercased and preserved
    assert_eq!(
        canonicalize("Test-Value_With_Symbols"),
        "test-value_with_symbols"
    );
}

#[test]
fn test_extract_entities_from_text() {
    // Test basic entity and snake_case identifier extraction
    let text =
        "PostgreSQL uses pg_vector for vector embeddings. The database migration was successful.";
    let entities = extract_entities_from_text(text);

    assert!(
        entities
            .iter()
            .any(|e| e.name == "PostgreSQL" && e.entity_type == "entity")
    );
    assert!(
        entities
            .iter()
            .any(|e| e.name == "pg_vector" && e.entity_type == "identifier")
    );

    // Test entity type detection (acronym)
    let text = "AI and DB operations";
    let entities = extract_entities_from_text(text);

    for entity in entities {
        if entity.name == "AI" {
            assert_eq!(entity.entity_type, "acronym");
        }
        if entity.name == "DB" {
            assert_eq!(entity.entity_type, "acronym");
        }
    }

    // Test technical identifiers
    let text = "The deployment used release_v2 of cargo-test package.";
    let entities = extract_entities_from_text(text);

    assert!(
        entities
            .iter()
            .any(|e| e.name == "cargo-test" && e.entity_type == "identifier")
    );
    assert!(
        entities
            .iter()
            .any(|e| e.name == "release_v2" && e.entity_type == "identifier")
    );

    // Test mentions
    let text = "Please contact @alice.bob for help.";
    let entities = extract_entities_from_text(text);

    assert!(
        entities
            .iter()
            .any(|e| e.name == "alice.bob" && e.entity_type == "person")
    );

    // Test deduplication
    let text = "PostgreSQL is great. PostgreSQL has good performance.";
    let entities = extract_entities_from_text(text);

    let postgres_count = entities.iter().filter(|e| e.name == "PostgreSQL").count();
    assert_eq!(postgres_count, 1);
}

#[test]
fn test_l2_normalization() {
    let mut vec1 = vec![1.0, 2.0, 3.0];
    l2_normalize(&mut vec1);

    // Check that norm is close to 1.0
    let norm = (vec1[0].powi(2) + vec1[1].powi(2) + vec1[2].powi(2)).sqrt();
    assert!((norm - 1.0).abs() < 1e-6);

    // Check empty vector
    let mut vec2 = vec![];
    l2_normalize(&mut vec2);
    assert!(vec2.is_empty());

    // Check zero vector
    let mut vec3 = vec![0.0, 0.0, 0.0];
    l2_normalize(&mut vec3);
    // Should stay zeros
    assert_eq!(vec3, vec![0.0, 0.0, 0.0]);
}
