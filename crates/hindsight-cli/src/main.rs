use std::io::Read;
use std::path::PathBuf;

use chrono::{DateTime, Utc};
use clap::{Args, Parser, Subcommand, ValueEnum};
use hindsight_core::{
    BankExport, Disposition, HindsightEngine, MemoryKind, RecallBudget, RecallRequest,
    ReflectRequest, RetainItem,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ProviderMode {
    Auto,
    Local,
    Openai,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum KindArg {
    Auto,
    World,
    Experience,
    Observation,
}

#[derive(Debug, Parser)]
#[command(
    name = "hindsight-rs",
    version,
    about = "Local-first Rust alternative to Hindsight — biomimetic long-term memory for AI agents"
)]
struct Cli {
    /// Path to SQLite database file
    #[arg(long, env = "HINDSIGHT_DB", global = true)]
    db: Option<PathBuf>,

    /// Target memory bank ID
    #[arg(
        long,
        short = 'b',
        env = "HINDSIGHT_BANK",
        default_value = "default",
        global = true
    )]
    bank: String,

    /// Output JSON instead of human-readable text
    #[arg(long, global = true)]
    json: bool,

    /// Provider backend (local offline heuristics or OpenAI-compatible API)
    #[arg(long, env = "HINDSIGHT_PROVIDER", value_enum, default_value_t = ProviderMode::Auto, global = true)]
    provider: ProviderMode,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Manage isolated memory banks
    Bank {
        #[command(subcommand)]
        action: BankAction,
    },
    /// Ingest content into a memory bank (Retain)
    Retain(RetainArgs),
    /// Multi-strategy TEMPR memory retrieval (Recall)
    Recall(RecallArgs),
    /// Synthesize a disposition-aware answer with citations (Reflect)
    Reflect(ReflectArgs),
    /// Consolidate raw world/experience facts into higher-level observations
    Consolidate(ConsolidateArgs),
    /// Manage standing Mental Models
    Model {
        #[command(subcommand)]
        action: ModelAction,
    },
    /// List entities discovered in the memory bank
    Entities {
        #[arg(long, default_value_t = 25)]
        limit: usize,
    },
    /// Inspect entity neighborhood links in the knowledge graph
    Graph {
        entity: String,
        #[arg(long, default_value_t = 2)]
        depth: usize,
    },
    /// Re-embed every memory in the selected bank with the configured embedder
    Reindex {
        #[arg(long, default_value_t = 256)]
        batch_size: usize,
    },
    /// Show memory bank counts and statistics
    Stats,
    /// Export a memory bank to JSON
    Export {
        #[arg(long, short = 'o')]
        output: Option<PathBuf>,
    },
    /// Import a memory bank JSON snapshot
    Import { input: PathBuf },
    /// Run the local REST API server
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, short = 'p', default_value_t = 8080)]
        port: u16,
    },
    /// Run the MCP (Model Context Protocol) stdio server
    Mcp,
}

#[derive(Debug, Subcommand)]
enum BankAction {
    /// Create or update a memory bank
    Create {
        id: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        mission: Option<String>,
        #[arg(long, default_value_t = 3)]
        skepticism: u8,
        #[arg(long, default_value_t = 3)]
        literalism: u8,
        #[arg(long, default_value_t = 3)]
        empathy: u8,
    },
    /// List all memory banks
    List,
    /// Show details of a memory bank
    Show { id: String },
    /// Delete a memory bank and all its memories
    Delete { id: String },
}

#[derive(Debug, Args)]
struct RetainArgs {
    /// Text content to retain (or pass --stdin / '-' to read from stdin)
    content: Option<String>,
    /// Read content from standard input
    #[arg(long)]
    stdin: bool,
    /// Optional situational context
    #[arg(long, short = 'c')]
    context: Option<String>,
    /// Override memory classification
    #[arg(long, value_enum, default_value_t = KindArg::Auto)]
    kind: KindArg,
    /// Attach tags (repeatable)
    #[arg(long = "tag", short = 't')]
    tags: Vec<String>,
    /// Explicit RFC3339 timestamp for the event/mention
    #[arg(long)]
    timestamp: Option<String>,
    /// Immediately consolidate newly retained facts into observations
    #[arg(long)]
    auto_consolidate: bool,
}

#[derive(Debug, Args)]
struct ConsolidateArgs {
    /// Continuously consolidate on an interval until interrupted
    #[arg(long)]
    watch: bool,
    /// Seconds between watch iterations
    #[arg(long, default_value_t = 30)]
    interval_secs: u64,
}

#[derive(Debug, Args)]
struct RecallArgs {
    /// Natural-language search query
    query: String,
    /// Search depth preset (low, mid, high)
    #[arg(long, default_value = "mid")]
    budget: String,
    /// Maximum token budget for packed memories
    #[arg(long, default_value_t = 4096)]
    max_tokens: usize,
    /// Optional cap on number of memories returned
    #[arg(long, short = 'n')]
    limit: Option<usize>,
    /// Filter by memory kind (world, experience, observation)
    #[arg(long = "kind")]
    kinds: Vec<String>,
    /// Filter by tag (repeatable)
    #[arg(long = "tag", short = 't')]
    tags: Vec<String>,
    /// Lower time bound (RFC3339)
    #[arg(long)]
    after: Option<String>,
    /// Upper time bound (RFC3339)
    #[arg(long)]
    before: Option<String>,
    /// Show detailed per-arm TEMPR + RRF scores
    #[arg(long)]
    explain: bool,
}

#[derive(Debug, Args)]
struct ReflectArgs {
    /// Question or reasoning prompt over the memory bank
    query: String,
    /// Search depth preset (low, mid, high)
    #[arg(long, default_value = "mid")]
    budget: String,
    /// Maximum token budget for context retrieval
    #[arg(long, default_value_t = 4096)]
    max_tokens: usize,
    /// Filter by tag (repeatable)
    #[arg(long = "tag", short = 't')]
    tags: Vec<String>,
}

#[derive(Debug, Subcommand)]
enum ModelAction {
    /// Create and synthesize a new Mental Model
    Create {
        name: String,
        #[arg(long, short = 'q')]
        query: String,
        #[arg(long = "tag", short = 't')]
        tags: Vec<String>,
        /// Model kind: summary, decision, or directive
        #[arg(long, default_value = "summary")]
        kind: String,
    },
    /// List Mental Models in the bank
    List,
    /// Show a Mental Model
    Show { name: String },
    /// Refresh a Mental Model from latest memories
    Refresh { name: String },
    /// Delete a Mental Model
    Delete { name: String },
}

fn default_db_path() -> PathBuf {
    if let Some(home) = dirs::home_dir() {
        home.join(".hindsight").join("hindsight.db")
    } else {
        PathBuf::from("hindsight.db")
    }
}

fn parse_rfc3339(s: &str) -> Result<DateTime<Utc>, String> {
    DateTime::parse_from_rfc3339(s)
        .map(|d| d.with_timezone(&Utc))
        .map_err(|e| format!("invalid RFC3339 timestamp '{s}': {e}"))
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let db_path = cli.db.unwrap_or_else(default_db_path);
    let engine = match cli.provider {
        ProviderMode::Local => HindsightEngine::open_local(&db_path)?,
        ProviderMode::Auto => HindsightEngine::open_auto(&db_path, false)?,
        ProviderMode::Openai => HindsightEngine::open_auto(&db_path, true)?,
    };

    match cli.command {
        Commands::Bank { action } => match action {
            BankAction::Create {
                id,
                name,
                mission,
                skepticism,
                literalism,
                empathy,
            } => {
                let bank = engine.create_bank(
                    &id,
                    name.as_deref(),
                    mission.as_deref(),
                    Disposition::new(skepticism, literalism, empathy),
                )?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&bank)?);
                } else {
                    println!(
                        "Bank '{}' ready (name: {}, disposition: S={} L={} E={})",
                        bank.id,
                        bank.name,
                        bank.disposition.skepticism,
                        bank.disposition.literalism,
                        bank.disposition.empathy
                    );
                }
            }
            BankAction::List => {
                let banks = engine.list_banks()?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&banks)?);
                } else if banks.is_empty() {
                    println!("No memory banks found.");
                } else {
                    for b in banks {
                        println!(
                            "{}\t{}\t[S={} L={} E={}]\t{}",
                            b.id,
                            b.name,
                            b.disposition.skepticism,
                            b.disposition.literalism,
                            b.disposition.empathy,
                            b.mission
                        );
                    }
                }
            }
            BankAction::Show { id } => {
                let bank = engine.get_bank(&id)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&bank)?);
                } else {
                    println!("ID:          {}", bank.id);
                    println!("Name:        {}", bank.name);
                    println!("Mission:     {}", bank.mission);
                    println!(
                        "Disposition: skepticism={}, literalism={}, empathy={}",
                        bank.disposition.skepticism,
                        bank.disposition.literalism,
                        bank.disposition.empathy
                    );
                    println!("Updated:     {}", bank.updated_at.to_rfc3339());
                }
            }
            BankAction::Delete { id } => {
                let deleted = engine.delete_bank(&id)?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({ "deleted": deleted, "bank_id": id })
                    );
                } else if deleted {
                    println!("Deleted bank '{id}'.");
                } else {
                    println!("Bank '{id}' did not exist.");
                }
            }
        },

        Commands::Retain(args) => {
            let content = if args.stdin || args.content.as_deref() == Some("-") {
                let mut buf = String::new();
                std::io::stdin().read_to_string(&mut buf)?;
                buf
            } else {
                args.content.ok_or("provide content text or --stdin")?
            };

            let kind_override = match args.kind {
                KindArg::Auto => None,
                KindArg::World => Some(MemoryKind::World),
                KindArg::Experience => Some(MemoryKind::Experience),
                KindArg::Observation => Some(MemoryKind::Observation),
            };
            let timestamp = args.timestamp.as_deref().map(parse_rfc3339).transpose()?;

            let mut item = RetainItem::new(content);
            item.context = args.context;
            item.kind_override = kind_override;
            item.tags = args.tags;
            item.timestamp = timestamp;

            let res = engine.retain(&cli.bank, item)?;
            let consolidation = if args.auto_consolidate {
                Some(engine.consolidate(&cli.bank)?)
            } else {
                None
            };
            if cli.json {
                if let Some(consolidation) = consolidation {
                    let payload = serde_json::json!({
                        "retain": res,
                        "consolidate": consolidation,
                    });
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                } else {
                    println!("{}", serde_json::to_string_pretty(&res)?);
                }
            } else {
                println!(
                    "Retained {} memory unit(s) into '{}' ({} entities linked, {} graph edges):",
                    res.memories_created, res.bank_id, res.entities_linked, res.links_created
                );
                for f in &res.facts {
                    println!(
                        "  - [{} | {}] {}",
                        f.id.get(..8).unwrap_or(&f.id),
                        f.kind,
                        f.content
                    );
                }
                if let Some(c) = &consolidation {
                    println!(
                        "Auto-consolidated {} facts -> {} new, {} refined observations.",
                        c.facts_processed, c.observations_created, c.observations_updated
                    );
                }
            }
        }

        Commands::Recall(args) => {
            let budget: RecallBudget = args.budget.parse()?;
            let kinds: Vec<MemoryKind> = args
                .kinds
                .iter()
                .map(|k| k.parse::<MemoryKind>())
                .collect::<Result<Vec<_>, _>>()?;
            let after = args.after.as_deref().map(parse_rfc3339).transpose()?;
            let before = args.before.as_deref().map(parse_rfc3339).transpose()?;

            let req = RecallRequest {
                bank_id: cli.bank.clone(),
                query: args.query,
                budget,
                max_tokens: args.max_tokens,
                limit: args.limit,
                kinds,
                tags: args.tags,
                after,
                before,
                include_mental_models: true,
            };
            let res = engine.recall(req)?;

            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                if let Some(tw) = &res.temporal_window
                    && let Some(phrase) = &tw.matched_phrase
                {
                    println!("Temporal window detected: '{phrase}'");
                }
                if !res.mental_models.is_empty() {
                    println!("Mental Models:");
                    for mm in &res.mental_models {
                        println!("  * {}: {}", mm.name, mm.content);
                    }
                    println!();
                }
                println!(
                    "Recalled {} memories (~{} tokens) from '{}':",
                    res.memories.len(),
                    res.total_tokens,
                    res.bank_id
                );
                for (i, sm) in res.memories.iter().enumerate() {
                    let dt = sm
                        .memory
                        .occurred_start
                        .unwrap_or(sm.memory.mentioned_at)
                        .format("%Y-%m-%d");
                    println!(
                        "{}. [{} | {} | score={:.3}] {}",
                        i + 1,
                        sm.memory.kind,
                        dt,
                        sm.scores.final_score,
                        sm.memory.content
                    );
                    if args.explain {
                        println!(
                            "   entities={:?} | sem={:.3} bm25={:.3} graph={:.3} temp={:.3} rrf={:.4} rerank={:.3}",
                            sm.entities,
                            sm.scores.semantic,
                            sm.scores.bm25,
                            sm.scores.graph,
                            sm.scores.temporal,
                            sm.scores.rrf,
                            sm.scores.rerank
                        );
                    }
                }
            }
        }

        Commands::Reflect(args) => {
            let budget: RecallBudget = args.budget.parse()?;
            let res = engine.reflect(ReflectRequest {
                bank_id: cli.bank.clone(),
                query: args.query,
                budget,
                max_tokens: args.max_tokens,
                context: None,
                tags: args.tags,
            })?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                println!("{}", res.answer);
                println!(
                    "\n[Consulted {} memories | Mental models: {} | Disposition S={} L={} E={}]",
                    res.memories_consulted,
                    res.mental_models_used.len(),
                    res.disposition_applied.skepticism,
                    res.disposition_applied.literalism,
                    res.disposition_applied.empathy
                );
            }
        }

        Commands::Consolidate(args) => loop {
            let res = engine.consolidate(&cli.bank)?;
            if cli.json {
                println!("{}", serde_json::to_string(&res)?);
            } else {
                println!(
                    "Consolidated {} facts in '{}' -> {} new, {} refined observation(s).",
                    res.facts_processed,
                    res.bank_id,
                    res.observations_created,
                    res.observations_updated
                );
            }
            if !args.watch {
                break;
            }
            std::thread::sleep(std::time::Duration::from_secs(args.interval_secs.max(1)));
        },

        Commands::Model { action } => match action {
            ModelAction::Create {
                name,
                query,
                tags,
                kind,
            } => {
                if !matches!(kind.as_str(), "summary" | "decision" | "directive") {
                    return Err(format!(
                        "invalid model kind '{kind}', expected summary, decision, or directive"
                    )
                    .into());
                }
                let mm =
                    engine.create_mental_model_with_kind(&cli.bank, &name, &query, tags, &kind)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&mm)?);
                } else {
                    println!(
                        "Mental model '{}' (kind: {}) created:\n{}",
                        mm.name, mm.kind, mm.content
                    );
                }
            }
            ModelAction::List => {
                let models = engine.list_mental_models(&cli.bank)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&models)?);
                } else if models.is_empty() {
                    println!("No mental models in '{}'.", cli.bank);
                } else {
                    for mm in models {
                        println!(
                            "{}\t[{}]\t(query: \"{}\")\trefreshed {}",
                            mm.name,
                            mm.kind,
                            mm.source_query,
                            mm.last_refreshed_at.format("%Y-%m-%d %H:%M")
                        );
                    }
                }
            }
            ModelAction::Show { name } => {
                let mm = engine.get_mental_model(&cli.bank, &name)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&mm)?);
                } else {
                    println!("Name:      {}", mm.name);
                    println!("Kind:      {}", mm.kind);
                    println!("Query:     {}", mm.source_query);
                    println!("Refreshed: {}", mm.last_refreshed_at.to_rfc3339());
                    println!("\n{}", mm.content);
                }
            }
            ModelAction::Refresh { name } => {
                let mm = engine.refresh_mental_model(&cli.bank, &name)?;
                if cli.json {
                    println!("{}", serde_json::to_string_pretty(&mm)?);
                } else {
                    println!("Refreshed mental model '{}':\n{}", mm.name, mm.content);
                }
            }
            ModelAction::Delete { name } => {
                let deleted = engine.delete_mental_model(&cli.bank, &name)?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({ "deleted": deleted, "name": name })
                    );
                } else {
                    println!("Deleted mental model '{name}': {deleted}");
                }
            }
        },

        Commands::Entities { limit } => {
            let entities = engine.list_entities(&cli.bank, limit)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&entities)?);
            } else if entities.is_empty() {
                println!("No entities in '{}'.", cli.bank);
            } else {
                for e in entities {
                    println!(
                        "{} ({})\tmentions={}",
                        e.name, e.entity_type, e.mention_count
                    );
                }
            }
        }

        Commands::Graph { entity, depth } => {
            let (seed, edges) = engine.entity_graph(&cli.bank, &entity, depth)?;
            if cli.json {
                let payload = serde_json::json!({
                    "seed": seed,
                    "edges": edges.iter().map(|(s, r, t, m)| serde_json::json!({
                        "source": s.name,
                        "relation": r,
                        "target": t.name,
                        "memory_id": m
                    })).collect::<Vec<_>>()
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!(
                    "Entity: {} ({}, mentions={})",
                    seed.name, seed.entity_type, seed.mention_count
                );
                for (src, rel, tgt, mem_id) in edges {
                    println!(
                        "  {} --[{}]--> {}  (mem {})",
                        src.name,
                        rel,
                        tgt.name,
                        mem_id.get(..8).unwrap_or(&mem_id)
                    );
                }
            }
        }

        Commands::Reindex { batch_size } => {
            let updated = engine.reindex(Some(&cli.bank), batch_size)?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::json!({"bank_id": cli.bank, "reindexed": updated})
                );
            } else {
                println!("Re-embedded {updated} memories in bank '{}'.", cli.bank);
            }
        }

        Commands::Stats => {
            let stats = engine.stats(&cli.bank)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
            } else {
                println!("Bank:          {}", stats.bank_id);
                println!("World facts:   {}", stats.world_count);
                println!("Experiences:   {}", stats.experience_count);
                println!("Observations:  {}", stats.observation_count);
                println!("Unconsolidated:{}", stats.unconsolidated_count);
                println!("Entities:      {}", stats.entity_count);
                println!("Graph links:   {}", stats.link_count);
                println!("Mental models: {}", stats.mental_model_count);
            }
        }

        Commands::Export { output } => {
            let export = engine.export_bank(&cli.bank)?;
            let json = serde_json::to_string_pretty(&export)?;
            if let Some(path) = output {
                std::fs::write(&path, &json)?;
                println!("Exported bank '{}' to {}", cli.bank, path.display());
            } else {
                println!("{json}");
            }
        }

        Commands::Import { input } => {
            let raw = std::fs::read_to_string(&input)?;
            let export: BankExport = serde_json::from_str(&raw)?;
            let stats = engine.import_bank(export)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
            } else {
                println!(
                    "Imported bank '{}' ({} world, {} experience, {} observation, {} entities).",
                    stats.bank_id,
                    stats.world_count,
                    stats.experience_count,
                    stats.observation_count,
                    stats.entity_count
                );
            }
        }

        Commands::Serve { host, port } => {
            hindsight_core::http::serve(engine, &host, port)?;
        }

        Commands::Mcp => {
            hindsight_core::mcp::serve_with_bank(engine, &cli.bank)?;
        }
    }

    Ok(())
}
