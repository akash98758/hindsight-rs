# Contributing to hindsight-rs

Thanks for taking the time to contribute. This project is a Rust workspace with
two crates: `hindsight-core` (library, storage, retrieval, REST, MCP) and
`hindsight-cli` (the `hindsight-rs` binary).

## Setup

```sh
git clone https://github.com/akash98758/hindsight-rs.git
cd hindsight-rs
cargo build --workspace
```

The default provider runs offline with no API keys, so the test suite and the
benchmark harness work without network access.

## Before opening a pull request

Run the same checks as CI:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
```

For retrieval or storage changes, also run the release-mode suite:

```sh
cargo test --workspace --release
```

If you touch retrieval, consolidation, or storage, add or update a regression
test under `crates/hindsight-core/tests/`. The existing `regressions.rs` covers
deduplication, document replacement, pagination, temporal overflow, graph
seeding, export/import links, and mental-model refresh.

## Code style

- Rust 2024 edition; `rustfmt` defaults are authoritative.
- Keep public APIs documented with `///` comments.
- Prefer explicit error types from `HindsightError` over panics.
- Do not change retrieval weights or semantic floors without benchmark evidence;
  include before/after numbers from `BENCHMARKS.md`'s harness.

## Commits and pull requests

- Keep commits focused and use an imperative subject line.
- Describe behavior changes and link the relevant issue or benchmark run.
- Update `README.md`, `BENCHMARKS.md`, or `docs/` when user-facing behavior
  changes.

## Reporting bugs

Open an issue with:

- the `hindsight-rs --version` output and platform,
- the command or API request that failed,
- expected vs. actual behavior,
- a minimal reproduction when possible.

For security issues, follow [SECURITY.md](SECURITY.md) instead of opening a
public issue.
