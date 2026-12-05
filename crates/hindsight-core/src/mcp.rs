//! Model Context Protocol (MCP) server over stdio using newline-delimited
//! JSON-RPC 2.0. Exposes the Hindsight engine as a small tool surface so MCP
//! clients (Claude Desktop, Cursor, etc.) can retain/recall/reflect memories.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};

use chrono::{DateTime, Utc};
use serde_json::{Value, json};

use crate::engine::HindsightEngine;
use crate::error::{HindsightError, Result};
use crate::types::{
    Disposition, MemoryKind, RecallBudget, RecallRequest, ReflectRequest, RetainItem,
};

/// MCP protocol revision advertised during `initialize`.
pub const PROTOCOL_VERSION: &str = "2024-11-05";
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18"];

/// Runs the blocking stdio MCP server until stdin closes.
pub fn serve(engine: HindsightEngine) -> Result<()> {
    serve_with_bank(engine, "default")
}

/// Runs the stdio MCP server, using `default_bank` when a tool call omits
/// `bank`/`bank_id` — so the CLI `--bank` flag is honored instead of silently
/// falling back to `"default"`.
pub fn serve_with_bank(engine: HindsightEngine, default_bank: &str) -> Result<()> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(response) = handle_line_with_bank(&engine, &line, default_bank) {
            writeln!(stdout, "{response}")?;
            stdout.flush()?;
        }
    }
    Ok(())
}

/// Handles a single JSON-RPC line and returns the serialized response, if any.
/// Notifications and the `notifications/initialized` handshake produce `None`.
pub fn handle_line(engine: &HindsightEngine, line: &str) -> Option<String> {
    handle_line_with_bank(engine, line, "default")
}

/// Same as [`handle_line`], with a default bank for tools that omit one.
pub fn handle_line_with_bank(
    engine: &HindsightEngine,
    line: &str,
    default_bank: &str,
) -> Option<String> {
    let message: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => {
            return Some(
                json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {"code": -32700, "message": format!("parse error: {e}")},
                })
                .to_string(),
            );
        }
    };

    let id = message.get("id").cloned().unwrap_or(Value::Null);
    let method = message.get("method").and_then(Value::as_str).unwrap_or("");
    let params = message.get("params").cloned().unwrap_or(Value::Null);

    if id.is_null() || method.starts_with("notifications/") {
        return None;
    }

    let response = match catch_unwind(AssertUnwindSafe(|| {
        dispatch_with_bank(engine, method, &params, default_bank)
    })) {
        Ok(Ok(result)) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Ok(Err(message)) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {"code": rpc_error_code(&message), "message": message},
        }),
        Err(_) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {"code": -32603, "message": "internal error"},
        }),
    };
    Some(response.to_string())
}

fn rpc_error_code(message: &str) -> i64 {
    if message.starts_with("unknown method") {
        -32601
    } else if message.starts_with("missing tool name") {
        -32602
    } else {
        -32603
    }
}

/// Pure JSON-RPC method dispatcher (used by the server and by tests).
pub fn dispatch(
    engine: &HindsightEngine,
    method: &str,
    params: &Value,
) -> std::result::Result<Value, String> {
    dispatch_with_bank(engine, method, params, "default")
}

/// Same as [`dispatch`], with a default bank for tools that omit one.
pub fn dispatch_with_bank(
    engine: &HindsightEngine,
    method: &str,
    params: &Value,
    default_bank: &str,
) -> std::result::Result<Value, String> {
    match method {
        "initialize" => Ok(json!({
            "protocolVersion": negotiated_protocol_version(params),
            "capabilities": {"tools": {}},
            "serverInfo": {
                "name": "hindsight-rs",
                "version": env!("CARGO_PKG_VERSION"),
            },
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": tools()})),
        "tools/call" => call_tool(engine, params, default_bank),
        other => Err(format!("unknown method '{other}'")),
    }
}

fn negotiated_protocol_version(params: &Value) -> &'static str {
    let requested = params.get("protocolVersion").and_then(Value::as_str);
    requested
        .and_then(|version| {
            SUPPORTED_PROTOCOL_VERSIONS
                .iter()
                .copied()
                .find(|v| *v == version)
        })
        .unwrap_or(PROTOCOL_VERSION)
}

fn call_tool(
    engine: &HindsightEngine,
    params: &Value,
    default_bank: &str,
) -> std::result::Result<Value, String> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing tool name".to_string())?;
    let args = params.get("arguments").cloned().unwrap_or(Value::Null);

    match execute_tool(engine, name, &args, default_bank) {
        Ok(value) => Ok(tool_result(&value, false)),
        Err(message) => Ok(tool_result(&Value::String(message), true)),
    }
}

fn tool_result(value: &Value, is_error: bool) -> Value {
    let text = serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string());
    json!({
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    })
}

fn execute_tool(
    engine: &HindsightEngine,
    name: &str,
    args: &Value,
    default_bank: &str,
) -> std::result::Result<Value, String> {
    match name {
        "hindsight_create_bank" => {
            let bank = bank_arg(args, default_bank);
            let disposition = Disposition::new(
                arg_u8(args, "skepticism", 3),
                arg_u8(args, "literalism", 3),
                arg_u8(args, "empathy", 3),
            );
            let created = engine
                .create_bank(
                    &bank,
                    arg_str(args, "name").as_deref(),
                    arg_str(args, "mission").as_deref(),
                    disposition,
                )
                .map_err(err_string)?;
            to_value(created)
        }
        "hindsight_list_banks" => to_value(engine.list_banks().map_err(err_string)?),
        "hindsight_retain" => {
            let bank = bank_arg(args, default_bank);
            let content = required_str(args, "content")?;
            let mut item = RetainItem::new(content);
            item.context = arg_str(args, "context");
            item.kind_override = match arg_str(args, "kind") {
                Some(kind) => Some(kind.parse::<MemoryKind>().map_err(err_string)?),
                None => None,
            };
            item.timestamp = match arg_str(args, "timestamp") {
                Some(ts) => Some(parse_dt(&ts)?),
                None => None,
            };
            item.tags = arg_str_vec(args, "tags");
            if let Some(obj) = args.get("metadata").and_then(Value::as_object) {
                item.metadata = obj
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect::<BTreeMap<_, _>>();
            }

            let retained = engine.retain(&bank, item).map_err(err_string)?;
            if arg_bool(args, "auto_consolidate", false) {
                let consolidated = engine.consolidate(&bank).map_err(err_string)?;
                to_value(json!({"retain": retained, "consolidate": consolidated}))
            } else {
                to_value(retained)
            }
        }
        "hindsight_recall" => {
            let bank = bank_arg(args, default_bank);
            let query = required_str(args, "query")?;
            let budget = match arg_str(args, "budget") {
                Some(b) => b.parse::<RecallBudget>().map_err(err_string)?,
                None => RecallBudget::Mid,
            };
            let req = RecallRequest {
                bank_id: bank,
                query,
                budget,
                max_tokens: arg_usize(args, "max_tokens", 4096),
                limit: args
                    .get("limit")
                    .and_then(Value::as_u64)
                    .map(|n| n as usize),
                kinds: parse_kinds(args)?,
                tags: arg_str_vec(args, "tags"),
                after: arg_dt(args, "after")?,
                before: arg_dt(args, "before")?,
                include_mental_models: arg_bool(args, "include_mental_models", true),
            };
            to_value(engine.recall(req).map_err(err_string)?)
        }
        "hindsight_reflect" => {
            let bank = bank_arg(args, default_bank);
            let query = required_str(args, "query")?;
            let budget = match arg_str(args, "budget") {
                Some(b) => b.parse::<RecallBudget>().map_err(err_string)?,
                None => RecallBudget::Mid,
            };
            let req = ReflectRequest {
                bank_id: bank,
                query,
                budget,
                max_tokens: arg_usize(args, "max_tokens", 4096),
                context: arg_str(args, "context"),
                tags: arg_str_vec(args, "tags"),
            };
            to_value(engine.reflect(req).map_err(err_string)?)
        }
        "hindsight_consolidate" => {
            let bank = bank_arg(args, default_bank);
            to_value(engine.consolidate(&bank).map_err(err_string)?)
        }
        "hindsight_stats" => {
            let bank = bank_arg(args, default_bank);
            to_value(engine.stats(&bank).map_err(err_string)?)
        }
        "hindsight_entities" => {
            let bank = bank_arg(args, default_bank);
            let limit = arg_usize(args, "limit", 25);
            to_value(engine.list_entities(&bank, limit).map_err(err_string)?)
        }
        "hindsight_graph" => {
            let bank = bank_arg(args, default_bank);
            let entity = required_str(args, "entity")?;
            let depth = arg_usize(args, "depth", 2);
            let (seed, edges) = engine
                .entity_graph(&bank, &entity, depth)
                .map_err(err_string)?;
            let payload = json!({
                "seed": seed,
                "edges": edges
                    .iter()
                    .map(|(s, r, t, m)| json!({
                        "source": s.name,
                        "relation": r,
                        "target": t.name,
                        "memory_id": m,
                    }))
                    .collect::<Vec<_>>(),
            });
            to_value(payload)
        }
        "hindsight_create_mental_model" => {
            let bank = bank_arg(args, default_bank);
            let name = required_str(args, "name")?;
            let query = required_str(args, "query")?;
            let kind = arg_str(args, "kind").unwrap_or_else(|| "summary".to_string());
            let model = engine
                .create_mental_model_with_kind(
                    &bank,
                    &name,
                    &query,
                    arg_str_vec(args, "tags"),
                    &kind,
                )
                .map_err(err_string)?;
            to_value(model)
        }
        "hindsight_list_mental_models" => {
            let bank = bank_arg(args, default_bank);
            to_value(engine.list_mental_models(&bank).map_err(err_string)?)
        }
        "hindsight_get_mental_model" => {
            let bank = bank_arg(args, default_bank);
            let name = required_str(args, "name")?;
            to_value(engine.get_mental_model(&bank, &name).map_err(err_string)?)
        }
        "hindsight_refresh_mental_model" => {
            let bank = bank_arg(args, default_bank);
            let name = required_str(args, "name")?;
            to_value(
                engine
                    .refresh_mental_model(&bank, &name)
                    .map_err(err_string)?,
            )
        }
        "hindsight_delete_mental_model" => {
            let bank = bank_arg(args, default_bank);
            let name = required_str(args, "name")?;
            let deleted = engine
                .delete_mental_model(&bank, &name)
                .map_err(err_string)?;
            to_value(json!({"deleted": deleted, "name": name}))
        }
        other => Err(format!("unknown tool '{other}'")),
    }
}

fn tools() -> Vec<Value> {
    let mut tools = vec![
        json!({
            "name": "hindsight_create_bank",
            "description": "Create or update an isolated memory bank with a mission and CARA disposition.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bank_id": {"type": "string"},
                    "name": {"type": "string"},
                    "mission": {"type": "string"},
                    "skepticism": {"type": "integer", "minimum": 1, "maximum": 5},
                    "literalism": {"type": "integer", "minimum": 1, "maximum": 5},
                    "empathy": {"type": "integer", "minimum": 1, "maximum": 5}
                },
                "required": []
            }
        }),
        json!({
            "name": "hindsight_list_banks",
            "description": "List all memory banks.",
            "inputSchema": {"type": "object", "properties": {}, "required": []}
        }),
        json!({
            "name": "hindsight_retain",
            "description": "Ingest text into a bank: decompose into facts, extract entities, and build graph links.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bank_id": {"type": "string"},
                    "content": {"type": "string"},
                    "context": {"type": "string"},
                    "kind": {"type": "string", "enum": ["world", "experience", "observation"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "timestamp": {"type": "string", "description": "RFC3339 timestamp"},
                    "metadata": {"type": "object"},
                    "auto_consolidate": {"type": "boolean"}
                },
                "required": ["content"]
            }
        }),
        json!({
            "name": "hindsight_recall",
            "description": "Multi-strategy TEMPR retrieval fused with RRF and reranking.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bank_id": {"type": "string"},
                    "query": {"type": "string"},
                    "budget": {"type": "string", "enum": ["low", "mid", "high"]},
                    "max_tokens": {"type": "integer"},
                    "limit": {"type": "integer"},
                    "kinds": {"type": "array", "items": {"type": "string"}},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "after": {"type": "string"},
                    "before": {"type": "string"},
                    "include_mental_models": {"type": "boolean"}
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "hindsight_reflect",
            "description": "Synthesize a disposition-aware answer with citations.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bank_id": {"type": "string"},
                    "query": {"type": "string"},
                    "budget": {"type": "string", "enum": ["low", "mid", "high"]},
                    "max_tokens": {"type": "integer"},
                    "context": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "hindsight_consolidate",
            "description": "Synthesize raw facts/experiences into evidence-backed observations, refining existing ones.",
            "inputSchema": {
                "type": "object",
                "properties": {"bank_id": {"type": "string"}},
                "required": []
            }
        }),
        json!({
            "name": "hindsight_stats",
            "description": "Show memory bank counts and statistics.",
            "inputSchema": {
                "type": "object",
                "properties": {"bank_id": {"type": "string"}},
                "required": []
            }
        }),
        json!({
            "name": "hindsight_entities",
            "description": "List discovered entities by mention count.",
            "inputSchema": {
                "type": "object",
                "properties": {"bank_id": {"type": "string"}, "limit": {"type": "integer"}},
                "required": []
            }
        }),
        json!({
            "name": "hindsight_graph",
            "description": "Inspect an entity's neighborhood in the knowledge graph.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bank_id": {"type": "string"},
                    "entity": {"type": "string"},
                    "depth": {"type": "integer"}
                },
                "required": ["entity"]
            }
        }),
        json!({
            "name": "hindsight_create_mental_model",
            "description": "Create a standing summary, decision, or directive model.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "bank_id": {"type": "string"},
                    "name": {"type": "string"},
                    "query": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "kind": {"type": "string", "enum": ["summary", "decision", "directive"]}
                },
                "required": ["name", "query"]
            }
        }),
        json!({
            "name": "hindsight_list_mental_models",
            "description": "List mental models in a bank.",
            "inputSchema": {
                "type": "object",
                "properties": {"bank_id": {"type": "string"}},
                "required": []
            }
        }),
        json!({
            "name": "hindsight_get_mental_model",
            "description": "Fetch one mental model by name.",
            "inputSchema": {
                "type": "object",
                "properties": {"bank_id": {"type": "string"}, "name": {"type": "string"}},
                "required": ["name"]
            }
        }),
        json!({
            "name": "hindsight_refresh_mental_model",
            "description": "Refresh a mental model from the latest memories.",
            "inputSchema": {
                "type": "object",
                "properties": {"bank_id": {"type": "string"}, "name": {"type": "string"}},
                "required": ["name"]
            }
        }),
        json!({
            "name": "hindsight_delete_mental_model",
            "description": "Delete a mental model by name.",
            "inputSchema": {
                "type": "object",
                "properties": {"bank_id": {"type": "string"}, "name": {"type": "string"}},
                "required": ["name"]
            }
        }),
    ];
    for tool in &mut tools {
        let name = tool.get("name").and_then(Value::as_str).unwrap_or("");
        tool["annotations"] = annotations_for(name);
    }
    tools
}

fn annotations_for(name: &str) -> Value {
    let (read_only, destructive, idempotent) = match name {
        "hindsight_list_banks"
        | "hindsight_recall"
        | "hindsight_reflect"
        | "hindsight_stats"
        | "hindsight_entities"
        | "hindsight_graph"
        | "hindsight_list_mental_models"
        | "hindsight_get_mental_model" => (true, false, true),
        "hindsight_delete_mental_model" => (false, true, true),
        "hindsight_create_bank" | "hindsight_retain" => (false, false, true),
        _ => (false, false, false),
    };
    json!({
        "title": name,
        "readOnlyHint": read_only,
        "destructiveHint": destructive,
        "idempotentHint": idempotent,
        "openWorldHint": false,
    })
}

fn bank_arg(args: &Value, default_bank: &str) -> String {
    arg_str(args, "bank_id")
        .or_else(|| arg_str(args, "bank"))
        .unwrap_or_else(|| default_bank.to_string())
}

fn arg_str(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(Value::as_str).map(str::to_string)
}

fn required_str(args: &Value, key: &str) -> std::result::Result<String, String> {
    arg_str(args, key).ok_or_else(|| format!("missing '{key}'"))
}

fn arg_u8(args: &Value, key: &str, default: u8) -> u8 {
    args.get(key)
        .and_then(Value::as_u64)
        .map(|n| n as u8)
        .unwrap_or(default)
}

fn arg_usize(args: &Value, key: &str, default: usize) -> usize {
    args.get(key)
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(default)
}

fn arg_bool(args: &Value, key: &str, default: bool) -> bool {
    args.get(key).and_then(Value::as_bool).unwrap_or(default)
}

fn arg_str_vec(args: &Value, key: &str) -> Vec<String> {
    args.get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn arg_dt(args: &Value, key: &str) -> std::result::Result<Option<DateTime<Utc>>, String> {
    match arg_str(args, key) {
        Some(s) => parse_dt(&s).map(Some),
        None => Ok(None),
    }
}

fn parse_kinds(args: &Value) -> std::result::Result<Vec<MemoryKind>, String> {
    let Some(arr) = args.get("kinds").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    arr.iter()
        .filter_map(Value::as_str)
        .map(|s| s.parse::<MemoryKind>().map_err(err_string))
        .collect()
}

fn parse_dt(s: &str) -> std::result::Result<DateTime<Utc>, String> {
    DateTime::parse_from_rfc3339(s)
        .map(|d| d.with_timezone(&Utc))
        .map_err(|e| format!("invalid timestamp '{s}': {e}"))
}

fn err_string(e: HindsightError) -> String {
    e.to_string()
}

fn to_value<T: serde::Serialize>(value: T) -> std::result::Result<Value, String> {
    serde_json::to_value(value).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initialize_handshake_advertises_tools() {
        let engine = HindsightEngine::open_in_memory().unwrap();
        let init = dispatch(&engine, "initialize", &Value::Null).unwrap();
        assert_eq!(init["protocolVersion"], PROTOCOL_VERSION);
        assert!(init["capabilities"]["tools"].is_object());

        let list = dispatch(&engine, "tools/list", &Value::Null).unwrap();
        let names: Vec<&str> = list["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"hindsight_retain"));
        assert!(names.contains(&"hindsight_recall"));
        assert!(names.contains(&"hindsight_reflect"));
    }

    #[test]
    fn retain_and_recall_roundtrip_over_jsonrpc() {
        let engine = HindsightEngine::open_in_memory().unwrap();
        let retain = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "hindsight_retain",
                "arguments": {"bank_id": "mcp", "content": "Alice deployed PostgreSQL to production."}
            }
        });
        let out = handle_line(&engine, &retain.to_string()).unwrap();
        let parsed: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["result"]["isError"], false);

        let recall = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "hindsight_recall",
                "arguments": {"bank_id": "mcp", "query": "PostgreSQL deployment"}
            }
        });
        let out = handle_line(&engine, &recall.to_string()).unwrap();
        let parsed: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["result"]["isError"], false);
    }

    #[test]
    fn unknown_method_returns_method_not_found() {
        let engine = HindsightEngine::open_in_memory().unwrap();
        let req = json!({"jsonrpc": "2.0", "id": 7, "method": "does/not/exist"});
        let out = handle_line(&engine, &req.to_string()).unwrap();
        let parsed: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["error"]["code"], -32601);
    }

    #[test]
    fn tools_list_advertises_read_only_annotations() {
        let engine = HindsightEngine::open_in_memory().unwrap();
        let list = dispatch(&engine, "tools/list", &Value::Null).unwrap();
        let recall = list["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "hindsight_recall")
            .unwrap();
        assert_eq!(recall["annotations"]["readOnlyHint"], true);
    }

    #[test]
    fn initialize_negotiates_a_supported_protocol_version() {
        let engine = HindsightEngine::open_in_memory().unwrap();
        let init = dispatch(
            &engine,
            "initialize",
            &json!({"protocolVersion": "2025-06-18"}),
        )
        .unwrap();
        assert_eq!(init["protocolVersion"], "2025-06-18");
    }

    #[test]
    fn tool_calls_honor_the_configured_default_bank() {
        let engine = HindsightEngine::open_in_memory().unwrap();
        let retain = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "hindsight_retain",
                // No bank_id: the CLI --bank default must be used.
                "arguments": {"content": "Alice deployed PostgreSQL to production."}
            }
        });
        let out = handle_line_with_bank(&engine, &retain.to_string(), "cli-bank").unwrap();
        let parsed: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["result"]["isError"], false);

        let stats = engine.stats("cli-bank").unwrap();
        assert_eq!(stats.world_count + stats.experience_count, 1);
        // And nothing leaked into the fallback "default" bank.
        assert!(engine.get_bank("default").is_err());
    }
}
