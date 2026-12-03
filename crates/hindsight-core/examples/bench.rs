use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use chrono::{DateTime, Duration, TimeZone, Utc};
use hindsight_core::{
    Disposition, HindsightEngine, RecallBudget, RecallRequest, RetainItem, ScoredMemory,
};

#[derive(Debug)]
struct Args {
    facts: usize,
    queries: usize,
    db: Option<PathBuf>,
    keep: bool,
    json: bool,
}

fn parse_args() -> Args {
    let mut args = Args {
        facts: 2000,
        queries: 100,
        db: None,
        keep: false,
        json: false,
    };
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--facts" => {
                if let Some(v) = it.next().and_then(|v| v.parse().ok()) {
                    args.facts = v;
                }
            }
            "--queries" => {
                if let Some(v) = it.next().and_then(|v| v.parse().ok()) {
                    args.queries = v;
                }
            }
            "--db" => args.db = it.next().map(PathBuf::from),
            "--keep" => args.keep = true,
            "--json" => args.json = true,
            "--help" | "-h" => {
                println!(
                    "usage: bench [--facts N] [--queries N] [--db PATH] [--keep] [--json]\n\
                     --facts    number of entity pairs (2 facts each), default 2000\n\
                     --queries  sampled queries per mode, default 100\n\
                     --db       SQLite path (default: temp file)\n\
                     --keep     keep the SQLite database\n\
                     --json     print a JSON summary instead of text"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    args.facts = args.facts.max(10);
    args.queries = args.queries.max(1).min(args.facts);
    args
}

#[derive(Default)]
struct RankStats {
    n: usize,
    hits1: usize,
    hits5: usize,
    hits10: usize,
    mrr: f64,
}

impl RankStats {
    fn add(&mut self, rank: Option<usize>) {
        self.n += 1;
        if let Some(r) = rank {
            if r <= 1 {
                self.hits1 += 1;
            }
            if r <= 5 {
                self.hits5 += 1;
            }
            if r <= 10 {
                self.hits10 += 1;
            }
            self.mrr += 1.0 / r as f64;
        }
    }

    fn at(&self, k: usize) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        let hits = match k {
            1 => self.hits1,
            5 => self.hits5,
            _ => self.hits10,
        };
        hits as f64 / self.n as f64
    }

    fn mrr(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.mrr / self.n as f64
        }
    }
}

fn rank_of(memories: &[ScoredMemory], target: &str) -> Option<usize> {
    memories
        .iter()
        .position(|m| m.memory.content == target)
        .map(|p| p + 1)
}

fn ts_for(i: usize) -> DateTime<Utc> {
    let day = (i % 28) as u32 + 1;
    let month = ((i / 28) % 12) as u32 + 1;
    Utc.with_ymd_and_hms(2026, month, day, 12, 0, 0).unwrap()
}

fn percentile(sorted: &[u128], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx] as f64 / 1000.0
}

fn file_len(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn db_footprint(base: &Path) -> u64 {
    let mut total = file_len(base);
    for suffix in ["-wal", "-shm"] {
        total += file_len(Path::new(&format!("{}{}", base.to_string_lossy(), suffix)));
    }
    total
}

fn recall(
    label: &str,
    engine: &HindsightEngine,
    bank: &str,
    query: &str,
    budget: RecallBudget,
    after: Option<DateTime<Utc>>,
    before: Option<DateTime<Utc>>,
) -> (Vec<ScoredMemory>, f64) {
    let req = RecallRequest {
        bank_id: bank.to_string(),
        query: query.to_string(),
        budget,
        max_tokens: 100_000,
        limit: Some(10),
        kinds: Vec::new(),
        tags: Vec::new(),
        after,
        before,
        include_mental_models: false,
    };
    let start = Instant::now();
    let result = engine
        .recall(req)
        .unwrap_or_else(|e| panic!("recall {label} failed: {e}"));
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    (result.memories, ms)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args();
    let db_path = args.db.clone().unwrap_or_else(|| {
        env::temp_dir().join(format!("hindsight-bench-{}.db", std::process::id()))
    });
    for suffix in ["", "-wal", "-shm"] {
        let _ = fs::remove_file(Path::new(&format!(
            "{}{}",
            db_path.to_string_lossy(),
            suffix
        )));
    }

    let open_start = Instant::now();
    let engine = HindsightEngine::open_local(&db_path)?;
    let open_ms = open_start.elapsed().as_secs_f64() * 1000.0;

    engine.create_bank("scale", None, None, Disposition::default())?;
    engine.create_bank("consolidate", None, None, Disposition::default())?;
    engine.create_bank("paraphrase", None, None, Disposition::default())?;

    let n = args.facts;
    let mut items = Vec::with_capacity(n * 2);
    for i in 0..n {
        let ts = ts_for(i);
        let mut a = RetainItem::new(format!("Service{i} depends on Database{i} for storage."));
        a.timestamp = Some(ts);
        let mut b = RetainItem::new(format!("Database{i} runs on Cluster{i}."));
        b.timestamp = Some(ts);
        items.push(a);
        items.push(b);
    }

    let seed_start = Instant::now();
    let retained = engine.retain_batch("scale", items)?;
    let seed_secs = seed_start.elapsed().as_secs_f64();
    let seed_facts = retained.memories_created;
    let facts_per_sec = if seed_secs > 0.0 {
        seed_facts as f64 / seed_secs
    } else {
        0.0
    };
    let db_open_bytes = db_footprint(&db_path);

    let mut lexical = RankStats::default();
    let mut graph = RankStats::default();
    let mut temporal_include = RankStats::default();
    let mut temporal_excluded = 0usize;
    let mut lat_low = Vec::new();
    let mut lat_mid = Vec::new();
    let mut lat_high = Vec::new();

    for q in 0..args.queries {
        let i = q * n / args.queries;
        let ts = ts_for(i);
        let target_a = format!("Service{i} depends on Database{i} for storage.");
        let target_b = format!("Database{i} runs on Cluster{i}.");

        let (memories, ms) = recall(
            "lex-low",
            &engine,
            "scale",
            &format!("Service{i}"),
            RecallBudget::Low,
            None,
            None,
        );
        lat_low.push((ms * 1000.0) as u128);

        let (memories_mid, ms_mid) = recall(
            "lex-mid",
            &engine,
            "scale",
            &format!("Service{i}"),
            RecallBudget::Mid,
            None,
            None,
        );
        lat_mid.push((ms_mid * 1000.0) as u128);
        lexical.add(rank_of(&memories_mid, &target_a));
        let _ = memories;

        let (memories_high, ms_high) = recall(
            "lex-high",
            &engine,
            "scale",
            &format!("Service{i}"),
            RecallBudget::High,
            None,
            None,
        );
        lat_high.push((ms_high * 1000.0) as u128);
        let _ = memories_high;

        let (memories, _) = recall(
            "graph",
            &engine,
            "scale",
            &format!("What backs Service{i}?"),
            RecallBudget::Mid,
            None,
            None,
        );
        graph.add(rank_of(&memories, &target_b));

        let (memories, _) = recall(
            "temporal-include",
            &engine,
            "scale",
            &format!("Service{i}"),
            RecallBudget::Mid,
            Some(ts - Duration::days(1)),
            Some(ts + Duration::days(1)),
        );
        temporal_include.add(rank_of(&memories, &target_a));

        let month = ((i / 28) % 12) as u32 + 1;
        let other_month = (month % 12) + 1;
        let after = Utc.with_ymd_and_hms(2026, other_month, 1, 0, 0, 0).unwrap();
        let before = after + Duration::days(27);
        let (memories, _) = recall(
            "temporal-exclude",
            &engine,
            "scale",
            &format!("Service{i}"),
            RecallBudget::Mid,
            Some(after),
            Some(before),
        );
        if rank_of(&memories, &target_a).is_none() {
            temporal_excluded += 1;
        }
    }

    lat_low.sort_unstable();
    lat_mid.sort_unstable();
    lat_high.sort_unstable();

    let topics = [
        "PostgreSQL",
        "Redis",
        "Kafka",
        "Kubernetes",
        "Nginx",
        "Elasticsearch",
        "Cassandra",
        "RabbitMQ",
        "Prometheus",
        "Grafana",
    ];
    let mut cons_items = Vec::new();
    for (t, topic) in topics.iter().enumerate() {
        for j in 0..50 {
            cons_items.push(RetainItem::new(format!(
                "{topic} handles workload {t}-{j}."
            )));
        }
    }
    engine.retain_batch("consolidate", cons_items)?;
    let cons_start = Instant::now();
    let cons_first = engine.consolidate("consolidate")?;
    let cons_first_ms = cons_start.elapsed().as_secs_f64() * 1000.0;

    let mut cons_items2 = Vec::new();
    for (t, topic) in topics.iter().enumerate() {
        for j in 0..10 {
            cons_items2.push(RetainItem::new(format!(
                "{topic} handles extra workload {t}-{j}."
            )));
        }
    }
    engine.retain_batch("consolidate", cons_items2)?;
    let cons_start = Instant::now();
    let cons_second = engine.consolidate("consolidate")?;
    let cons_second_ms = cons_start.elapsed().as_secs_f64() * 1000.0;

    let cons_export = engine.export_bank("consolidate")?;
    let max_proof = cons_export
        .memories
        .iter()
        .filter(|m| m.kind == hindsight_core::MemoryKind::Observation)
        .map(|m| m.proof_count())
        .max()
        .unwrap_or(0);

    let paraphrase: [(&str, &str, &str); 10] = [
        (
            "The billing service stores invoices in PostgreSQL.",
            "Where are billing invoices stored?",
            "Where is financial data persisted?",
        ),
        (
            "Alice leads the platform engineering team.",
            "Who leads platform engineering?",
            "Who manages infrastructure staff?",
        ),
        (
            "The API gateway rate-limits requests per tenant.",
            "How does the API gateway rate limit requests?",
            "How is traffic throttled for customers?",
        ),
        (
            "Redis caches session tokens with a 15-minute TTL.",
            "How long does Redis cache session tokens?",
            "Where are login sessions kept temporarily?",
        ),
        (
            "Deployments run through GitHub Actions every weekday.",
            "When do deployments run through GitHub Actions?",
            "When does the release pipeline execute?",
        ),
        (
            "The mobile app crashes on Android 14 when offline.",
            "When does the mobile app crash on Android 14?",
            "Which client has a stability bug without connectivity?",
        ),
        (
            "Finance reconciles Stripe payouts every Friday.",
            "When does Finance reconcile Stripe payouts?",
            "When are payment settlements audited?",
        ),
        (
            "The search index rebuild takes four hours.",
            "How long does the search index rebuild take?",
            "How long does reindexing last?",
        ),
        (
            "EU customers require data residency in Frankfurt.",
            "Where do EU customers require data residency?",
            "Where must European user data be stored?",
        ),
        (
            "The on-call rotation changes every Monday.",
            "When does the on-call rotation change?",
            "Who is paged after the weekend?",
        ),
    ];
    let mut p_items = Vec::new();
    for (fact, _, _) in paraphrase {
        p_items.push(RetainItem::new(fact));
    }
    engine.retain_batch("paraphrase", p_items)?;
    let mut morph = RankStats::default();
    let mut synonym = RankStats::default();
    for (fact, morph_query, synonym_query) in paraphrase {
        let (memories, _) = recall(
            "morph",
            &engine,
            "paraphrase",
            morph_query,
            RecallBudget::Mid,
            None,
            None,
        );
        morph.add(rank_of(&memories, fact));
        let (memories, _) = recall(
            "synonym",
            &engine,
            "paraphrase",
            synonym_query,
            RecallBudget::Mid,
            None,
            None,
        );
        synonym.add(rank_of(&memories, fact));
    }

    let reflect_start = Instant::now();
    let reflected = engine.reflect(hindsight_core::ReflectRequest::new(
        "scale",
        "What does Service7 depend on?",
    ))?;
    let reflect_ms = reflect_start.elapsed().as_secs_f64() * 1000.0;
    let _ = reflected;

    drop(engine);
    let db_final_bytes = file_len(&db_path);
    if !args.keep {
        for suffix in ["", "-wal", "-shm"] {
            let _ = fs::remove_file(Path::new(&format!(
                "{}{}",
                db_path.to_string_lossy(),
                suffix
            )));
        }
    }

    let summary = serde_json::json!({
        "provider": "local-heuristic",
        "facts": seed_facts,
        "seed_secs": seed_secs,
        "facts_per_sec": facts_per_sec,
        "open_ms": open_ms,
        "db_bytes_open": db_open_bytes,
        "db_bytes_final": db_final_bytes,
        "lexical": {
            "n": lexical.n,
            "recall_at_1": lexical.at(1),
            "recall_at_5": lexical.at(5),
            "recall_at_10": lexical.at(10),
            "mrr": lexical.mrr(),
        },
        "graph": {
            "n": graph.n,
            "recall_at_1": graph.at(1),
            "recall_at_5": graph.at(5),
            "recall_at_10": graph.at(10),
            "mrr": graph.mrr(),
        },
        "temporal_include": {
            "n": temporal_include.n,
            "recall_at_1": temporal_include.at(1),
            "recall_at_5": temporal_include.at(5),
            "recall_at_10": temporal_include.at(10),
            "mrr": temporal_include.mrr(),
        },
        "temporal_exclusion_accuracy": if args.queries == 0 { 0.0 } else { temporal_excluded as f64 / args.queries as f64 },
        "latency_ms": {
            "low": {
                "p50": percentile(&lat_low, 0.50),
                "p95": percentile(&lat_low, 0.95),
                "p99": percentile(&lat_low, 0.99),
            },
            "mid": {
                "p50": percentile(&lat_mid, 0.50),
                "p95": percentile(&lat_mid, 0.95),
                "p99": percentile(&lat_mid, 0.99),
            },
            "high": {
                "p50": percentile(&lat_high, 0.50),
                "p95": percentile(&lat_high, 0.95),
                "p99": percentile(&lat_high, 0.99),
            },
        },
        "consolidation": {
            "first_facts": cons_first.facts_processed,
            "first_created": cons_first.observations_created,
            "first_ms": cons_first_ms,
            "second_facts": cons_second.facts_processed,
            "second_created": cons_second.observations_created,
            "second_updated": cons_second.observations_updated,
            "second_ms": cons_second_ms,
            "max_proof_count": max_proof,
        },
        "paraphrase_smoke": {
            "n": morph.n,
            "morphological_recall_at_1": morph.at(1),
            "morphological_mrr": morph.mrr(),
            "synonym_recall_at_1": synonym.at(1),
            "synonym_mrr": synonym.mrr(),
        },
        "reflect_ms": reflect_ms,
    });

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }

    println!("hindsight-rs benchmark (local-heuristic, 384-d hash embeddings)");
    println!("  corpus: {seed_facts} facts from {n} entity pairs");
    println!("  seed: {seed_secs:.2}s ({facts_per_sec:.0} facts/s), open {open_ms:.2} ms");
    println!(
        "  db: {:.2} MB open, {:.2} MB final",
        db_open_bytes as f64 / 1_048_576.0,
        db_final_bytes as f64 / 1_048_576.0
    );
    println!(
        "  lexical (n={}): R@1 {:.2} R@5 {:.2} R@10 {:.2} MRR {:.3}",
        lexical.n,
        lexical.at(1),
        lexical.at(5),
        lexical.at(10),
        lexical.mrr()
    );
    println!(
        "  graph   (n={}): R@1 {:.2} R@5 {:.2} R@10 {:.2} MRR {:.3}",
        graph.n,
        graph.at(1),
        graph.at(5),
        graph.at(10),
        graph.mrr()
    );
    println!(
        "  temporal include (n={}): R@1 {:.2} R@5 {:.2} R@10 {:.2} MRR {:.3}",
        temporal_include.n,
        temporal_include.at(1),
        temporal_include.at(5),
        temporal_include.at(10),
        temporal_include.mrr()
    );
    println!(
        "  temporal exclusion accuracy: {:.2}",
        temporal_excluded as f64 / args.queries as f64
    );
    println!(
        "  latency mid: p50 {:.2} ms p95 {:.2} ms p99 {:.2} ms",
        percentile(&lat_mid, 0.50),
        percentile(&lat_mid, 0.95),
        percentile(&lat_mid, 0.99)
    );
    println!(
        "  latency low: p50 {:.2} ms p95 {:.2} ms p99 {:.2} ms",
        percentile(&lat_low, 0.50),
        percentile(&lat_low, 0.95),
        percentile(&lat_low, 0.99)
    );
    println!(
        "  latency high: p50 {:.2} ms p95 {:.2} ms p99 {:.2} ms",
        percentile(&lat_high, 0.50),
        percentile(&lat_high, 0.95),
        percentile(&lat_high, 0.99)
    );
    println!(
        "  consolidation: {} facts -> {} obs in {:.2} ms; +{} facts -> {} updated, {} new in {:.2} ms; max proof {}",
        cons_first.facts_processed,
        cons_first.observations_created,
        cons_first_ms,
        cons_second.facts_processed,
        cons_second.observations_updated,
        cons_second.observations_created,
        cons_second_ms,
        max_proof
    );
    println!(
        "  paraphrase smoke (n={}): morphological R@1 {:.2} MRR {:.3}; synonym R@1 {:.2} MRR {:.3}",
        morph.n,
        morph.at(1),
        morph.mrr(),
        synonym.at(1),
        synonym.mrr()
    );
    println!("  reflect: {reflect_ms:.2} ms");

    Ok(())
}
