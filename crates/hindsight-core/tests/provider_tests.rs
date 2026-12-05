//! Test the LocalHashEmbedder, HeuristicLlm, and associated text processing functionality.

use chrono::{TimeZone, Utc};
use hindsight_core::{
    Disposition, MemoryBank, MemoryKind, MentalModel, MentalModelKind,
    provider::{
        Embedder, HeuristicLlm, LlmProvider, LocalHashEmbedder, canonicalize, cosine_similarity,
        extract_entities_from_text, l2_normalize, tokenize_normalized,
    },
};

#[test]
fn test_local_hash_embedding() {
    let embedder = LocalHashEmbedder::default();

    // Test single embedding
    let vector = embedder.embed_one("This is a test sentence.").unwrap();
    assert_eq!(vector.len(), embedder.dimensions());
    assert_eq!(embedder.name(), "local-hash");

    // Minimum dimension clamping
    let small = LocalHashEmbedder::new(8);
    assert_eq!(small.dimensions(), 32);

    // Empty input produces a zero vector
    let empty_vec = embedder.embed_one("").unwrap();
    assert!(empty_vec.iter().all(|&x| x == 0.0));

    // Test that similar sentences have similar vectors
    let vec1 = embedder.embed_one("database migration").unwrap();
    let vec2 = embedder.embed_one("migrating databases").unwrap();
    let vec3 = embedder.embed_one("completely unrelated topic").unwrap();

    // Cosine similarity check (dot product since vectors are normalized)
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
    // Tokens preserve internal hyphens/underscores and drop 1-char tokens ("a")
    assert_eq!(
        tokenize_normalized("This is a test-sentence_with symbols!"),
        vec!["this", "is", "test-sentence_with", "symbols"]
    );

    // Test filtering of short tokens (< 2 bytes)
    assert_eq!(tokenize_normalized("a b i"), Vec::<String>::new());

    // Test trimming of special characters and leading/trailing hyphens/underscores
    assert_eq!(
        tokenize_normalized("~~hello!! **world** --test-- __item__"),
        vec!["hello", "world", "test", "item"]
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

    // Multiple words with repeated whitespace
    assert_eq!(canonicalize("Vectorize   Hindsight"), "vectorize hindsight");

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

    // Test technical kebab-case and snake_case identifiers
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

    // Test @mentions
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
fn test_l2_normalization_and_cosine() {
    let mut vec1 = vec![1.0, 2.0, 3.0];
    l2_normalize(&mut vec1);

    // Check that norm is close to 1.0
    let norm = (vec1[0].powi(2) + vec1[1].powi(2) + vec1[2].powi(2)).sqrt();
    assert!((norm - 1.0).abs() < 1e-6);
    assert!((cosine_similarity(&vec1, &vec1) - 1.0).abs() < 1e-6);

    // Check empty and mismatched vectors
    let mut vec2 = vec![];
    l2_normalize(&mut vec2);
    assert!(vec2.is_empty());
    assert_eq!(cosine_similarity(&vec2, &vec2), 0.0);
    assert_eq!(cosine_similarity(&vec1, &[1.0, 0.0]), 0.0);

    // Check zero vector
    let mut vec3 = vec![0.0, 0.0, 0.0];
    l2_normalize(&mut vec3);
    assert_eq!(vec3, vec![0.0, 0.0, 0.0]);
}

#[test]
fn test_heuristic_llm_fact_extraction_and_reflection() {
    let llm = HeuristicLlm;
    assert_eq!(llm.name(), "local-heuristic");

    let anchor = Utc.with_ymd_and_hms(2026, 4, 15, 12, 0, 0).unwrap();
    let facts = llm
        .extract_facts(
            "- GatewayService depends on AuthService for v2.1 routing.\n- We deployed GatewayService on 2026-04-10.",
            None,
            None,
            anchor,
            None,
        )
        .unwrap();

    // v2.1 decimal must not split the first bullet into two sentences
    assert_eq!(facts.len(), 2);
    assert_eq!(facts[0].kind, MemoryKind::World);
    assert_eq!(facts[0].links.len(), 1);
    assert_eq!(facts[0].links[0].relation, "depends_on");
    assert_eq!(facts[1].kind, MemoryKind::Experience);
    assert!(facts[1].occurred_start.is_some());

    // Empty bank reflection message
    let bank = MemoryBank {
        id: "test-bank".into(),
        name: "Test Bank".into(),
        mission: "Verify reflection".into(),
        disposition: Disposition::new(5, 5, 5),
        created_at: anchor,
        updated_at: anchor,
    };
    let empty_ans = llm.reflect(&bank, "What happened?", &[], &[]).unwrap();
    assert!(empty_ans.contains("No relevant memories found"));

    // Reflection with decision and summary mental models
    let models = vec![
        MentalModel {
            id: "m1".into(),
            bank_id: "test-bank".into(),
            name: "routing-decision".into(),
            source_query: "routing".into(),
            content: "Use GatewayService for v2.1.".into(),
            kind: MentalModelKind::Decision,
            tags: vec![],
            last_refreshed_at: anchor,
            created_at: anchor,
        },
        MentalModel {
            id: "m2".into(),
            bank_id: "test-bank".into(),
            name: "arch-summary".into(),
            source_query: "architecture".into(),
            content: "GatewayService calls AuthService.".into(),
            kind: MentalModelKind::Summary,
            tags: vec![],
            last_refreshed_at: anchor,
            created_at: anchor,
        },
    ];
    let model_ans = llm.reflect(&bank, "What happened?", &models, &[]).unwrap();
    assert!(model_ans.contains("### Decision Models"));
    assert!(model_ans.contains("### Mental Models"));
    assert!(model_ans.contains("### Disposition Notes"));
}

// Helper function to calculate dot product (cosine similarity for normalized vectors)
fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }

    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}
