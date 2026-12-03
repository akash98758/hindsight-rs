# Benchmarks

Measured numbers for `hindsight-core` v0.2.0, produced by the in-repo harness
[`crates/hindsight-core/examples/bench.rs`](crates/hindsight-core/examples/bench.rs).

These are **offline-floor** numbers: the run uses the zero-dependency
`local-heuristic` provider (`LocalHashEmbedder` + `HeuristicLlm`) with no API
keys and no network. An OpenAI-compatible backend changes extraction and dense
embedding quality; it does not change the storage or retrieval code paths
measured here.

## Environment

| | |
|---|---|
| OS | Windows (win32) |
| Profile | `cargo run --release` |
| Storage | single-file SQLite (WAL), file-backed (not `:memory:`) |
| Provider | `local-heuristic` (offline) |
| Date | 2026-12 |

Re-run on your machine:

```sh
cargo run --release --example bench -- --facts 5000 --json
```

`--facts N` means **N entity pairs, 2 facts each** (`2N` facts total). Facts are
spread across calendar year 2026 so temporal ranking is exercised.

## Throughput (batch retain)

`retain_batch` inserts the whole corpus in **one transaction** with per-bank
exact-content de-duplication.

| Entity pairs | Facts | Seed time | Facts/sec | DB on disk (after close) |
| ---:|---:|---:|---:|---:|
| 500 | 1,000 | 0.24 s | **4,254** | 5.4 MB |
| 5,000 | 10,000 | 4.34 s | **2,306** | 38.7 MB |
| 25,000 | 50,000 | 28.3 s | **1,766** | 186.7 MB |

The 50,000-fact run completes; earlier builds failed at the 25k-pair scale.

## Recall latency

`RecallRequest` with `limit = 10`, 100 queries per budget. p50 / p95 / p99 in ms.

| Facts | Low budget | Mid budget | High budget |
| ---:|---:|---:|---:|
| 1,000 | 4.0 / 7.4 / 7.7 | 6.8 / 11.7 / 17.8 | 10.6 / 16.5 / 21.1 |
| 10,000 | 33.6 / 46.2 / 51.9 | 35.4 / 49.4 / 61.3 | 42.8 / 63.1 / 72.3 |
| 50,000 | 158.1 / 255.2 / 428.0 | 162.3 / 270.3 / 379.5 | 173.1 / 277.4 / 396.9 |

Recall stays sub-second through 50k facts on this machine. The High budget adds
graph expansion and reranking, hence the higher tail; the 50k p99 spread reflects
page-cache variance on a ~187 MB file.

## Optimization pass (before → after)

Two hot paths were reworked after the baseline above; retrieval weights, floors,
and ranking were not touched.

1. **Semantic arm — flat arena + parallel scan.** Embeddings were stored as a
   `Vec` of per-row structs (each with its own `Vec<f32>` + `String`s) and scanned
   with an O(N·384) loop that cloned per hit. They are now one contiguous `f32`
   arena per bank with parallel offsets, scanned by `std::thread::scope` (up to 16
   workers, single-thread below 2,048 rows) with per-worker top-k truncation.
2. **Temporal arm — indexed recency key.** Passive recency did
   `ORDER BY COALESCE(occurred_end, occurred_start, mentioned_at)` over every
   in-range row, which SQLite cannot index, so it sorted tens of thousands of rows
   per recall. A persisted `effective_at` column plus
   `(bank_id, effective_at)` index turns that into a bounded index scan.

| Metric (p50) | Baseline | Optimized | Speedup |
|---|---:|---:|---:|
| Recall, 10k facts | 98.1 ms | 33.6 ms | 2.9× |
| Recall, 50k facts | 462.6 ms | 158.1 ms | 2.9× |
| Reflect, 50k facts | 511 ms | 175 ms | 2.9× |

Seeding also reads faster (1,514 → 2,306 facts/s at 10k; 1,206 → 1,766 at 50k),
though this pass did not change the ingest code — treat that part as run-to-run
variance rather than a claimed ingest optimization.

## Retrieval quality

| Suite | Metric | 1k facts | 10k facts | 50k facts |
|---|---|---:|---:|---:|
| Lexical | MRR | 1.00 | 1.00 | 1.00 |
| Lexical | Recall@1 | 1.00 | 1.00 | 1.00 |
| Temporal (include) | MRR / Recall@1 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Temporal (exclude) | accuracy | 1.00 | 1.00 | 1.00 |
| Entity graph | MRR | 0.039 | 0.030 | 0.010 |
| Entity graph | Recall@1 | 0.00 | 0.00 | 0.00 |
| Paraphrase (morphological) | Recall@1 | 1.00 | 1.00 | 1.00 |
| Paraphrase (synonym) | MRR / Recall@1 | 0.41 / 0.20 | 0.41 / 0.20 | 0.41 / 0.20 |

Reading these honestly:

- **Lexical and temporal retrieval are exact** on this corpus by construction
  (query tokens appear verbatim, dates are explicit).
- **The entity-graph arm is a weak standalone ranker** here (low MRR). It
  contributes recall, not top-1 precision, and the lexical arm dominates the
  fused result. Do not read the graph MRR as end-to-end recall quality.
- **Synonym paraphrase is the real gap**: the local hash embedder has no true
  semantics, so `synonym_recall_at_1 = 0.20`. This is the offline floor; an
  embedding backend is expected to lift it, and that is not measured here.

## Consolidation

Separate bank: 10 topics x 50 facts, then +100 facts.

| Facts in DB | First pass | Second pass | Max proof_count |
| ---:|---|---|---:|
| 1,000 | 500 facts -> 10 observations in 24.3 ms | +100 facts -> 10 updated, 0 new in 4.1 ms | 60 |
| 10,000 | 500 facts -> 10 observations in 59.6 ms | +100 facts -> 10 updated, 0 new in 4.7 ms | 60 |
| 50,000 | 500 facts -> 10 observations in 26.5 ms | +100 facts -> 10 updated, 0 new in 46.2 ms | 60 |

The second pass **refines** the existing observations (`proof_count` grows) and
creates no duplicates — the refine-not-replace contract.

## Reflect

Single reflect call (`"What does Service7 depend on?"`) including recall +
synthesis: **6.5 ms** at 1k facts, **45.2 ms** at 10k, **174.7 ms** at 50k.

## Notes and limitations

- Numbers are single-run on one Windows host; treat them as order-of-magnitude,
  not a controlled multi-host benchmark.
- `db_bytes_open` (reported by the harness) includes the WAL; the table above
  reports the checkpointed main file after the engine is dropped.
- Quality suites are small and synthetic (100 lexical/temporal/graph queries,
  10 paraphrase pairs). They verify wiring and catch regressions; they are not a
  public retrieval benchmark.
- No retrieval weights or semantic floors were tuned to these numbers.
