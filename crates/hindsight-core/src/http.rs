//! Minimal, dependency-free HTTP/1.1 REST API over the Hindsight engine.
//!
//! The server is intentionally single-dependency (std only) and local-first. It
//! exposes the same operations as the CLI: banks, retain, recall, reflect,
//! consolidate, stats, entities, graph, mental models, and export/import.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Hard cap on a request body. The engine stores text; nothing legitimate
/// approaches this, and it stops a single connection from allocating without
/// bound from an attacker-supplied `Content-Length`.
const MAX_BODY_BYTES: usize = 10 * 1024 * 1024;
/// Cap on request-line + header bytes so a peer cannot stream headers forever.
const MAX_HEADER_BYTES: usize = 64 * 1024;
/// Per-connection socket read/write timeout (mitigates slow-loris).
const IO_TIMEOUT: Duration = Duration::from_secs(30);

use chrono::{DateTime, Utc};
use serde_json::{Value, json};

use crate::engine::HindsightEngine;
use crate::error::{HindsightError, Result};
use crate::types::{
    BankExport, Disposition, MemoryKind, RecallBudget, RecallRequest, ReflectRequest, RetainItem,
};

/// Starts the blocking REST API server. Each connection is handled on its own
/// thread behind a shared engine mutex.
pub fn serve(engine: HindsightEngine, host: &str, port: u16) -> Result<()> {
    let listener = TcpListener::bind((host, port))?;
    let addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| format!("{host}:{port}"));
    eprintln!("hindsight-rs REST API listening on http://{addr}");

    let shared = Arc::new(Mutex::new(engine));
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let engine = Arc::clone(&shared);
                std::thread::spawn(move || {
                    if let Err(err) = handle_connection(stream, engine) {
                        eprintln!("http request error: {err}");
                    }
                });
            }
            Err(err) => eprintln!("http accept error: {err}"),
        }
    }
    Ok(())
}

fn handle_connection(
    stream: TcpStream,
    engine: Arc<Mutex<HindsightEngine>>,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_path = parts.next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    let mut header_bytes = request_line.len();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        header_bytes += line.len();
        if header_bytes > MAX_HEADER_BYTES {
            return write_response(stream, 400, &json!({"error": "request headers too large"}));
        }
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            content_length = value.trim().parse().unwrap_or(0);
        }
    }

    if content_length > MAX_BODY_BYTES {
        return write_response(
            stream,
            413,
            &json!({"error": "request body exceeds limit", "max_bytes": MAX_BODY_BYTES}),
        );
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    let (status, payload) = {
        let guard = engine.lock().unwrap_or_else(|e| e.into_inner());
        dispatch(&guard, &method, &raw_path, &body)
    };
    write_response(stream, status, &payload)
}

fn write_response(mut stream: TcpStream, status: u16, payload: &Value) -> std::io::Result<()> {
    if status == 204 {
        stream.write_all(
            b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        )?;
        return stream.flush();
    }

    let body = serde_json::to_vec(payload)
        .unwrap_or_else(|_| b"{\"error\":\"serialization failed\"}".to_vec());
    let header = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n",
        reason_phrase(status),
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        _ => "OK",
    }
}

/// Pure request dispatcher used by the server and by tests.
pub fn dispatch(
    engine: &HindsightEngine,
    method: &str,
    raw_path: &str,
    body: &[u8],
) -> (u16, Value) {
    let (path, query) = match raw_path.split_once('?') {
        Some((p, q)) => (p, q),
        None => (raw_path, ""),
    };
    let segments: Vec<String> = path
        .split('/')
        .filter(|s| !s.is_empty())
        .map(percent_decode)
        .collect();
    let segs: Vec<&str> = segments.iter().map(String::as_str).collect();
    let params = parse_query(query);

    if method == "OPTIONS" {
        return (204, Value::Null);
    }

    let body_json: Value = if body.is_empty() {
        Value::Null
    } else {
        match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(e) => return (400, json!({"error": format!("invalid JSON body: {e}")})),
        }
    };

    match route(engine, method, &segs, &params, &body_json) {
        Ok(response) => response,
        Err(e) => map_error(e),
    }
}

fn route(
    engine: &HindsightEngine,
    method: &str,
    segs: &[&str],
    params: &HashMap<String, String>,
    body: &Value,
) -> Result<(u16, Value)> {
    let n = segs.len();
    match (method, n) {
        ("GET", 0) => Ok((
            200,
            json!({
                "name": "hindsight-rs",
                "version": env!("CARGO_PKG_VERSION"),
                "provider": engine.provider_name(),
            }),
        )),
        ("GET", 1) if segs[0] == "health" => Ok((
            200,
            json!({"status": "ok", "provider": engine.provider_name()}),
        )),
        ("GET", 1) if segs[0] == "banks" => Ok((200, serde_json::to_value(engine.list_banks()?)?)),
        ("POST", 1) if segs[0] == "banks" => create_bank(engine, body),
        ("POST", 2) if segs[0] == "banks" && segs[1] == "import" => {
            let export: BankExport = serde_json::from_value(body.clone())?;
            Ok((200, serde_json::to_value(engine.import_bank(export)?)?))
        }
        ("GET", 2) if segs[0] == "banks" => {
            Ok((200, serde_json::to_value(engine.get_bank(segs[1])?)?))
        }
        ("DELETE", 2) if segs[0] == "banks" => {
            let deleted = engine.delete_bank(segs[1])?;
            Ok((200, json!({"deleted": deleted, "bank_id": segs[1]})))
        }
        ("POST", 3) if segs[0] == "banks" => match segs[2] {
            "retain" => retain(engine, segs[1], body),
            "recall" => recall(engine, segs[1], body),
            "reflect" => reflect(engine, segs[1], body),
            "consolidate" => Ok((200, serde_json::to_value(engine.consolidate(segs[1])?)?)),
            "models" => create_model(engine, segs[1], body),
            _ => Ok(not_found(method, segs)),
        },
        ("GET", 3) if segs[0] == "banks" => match segs[2] {
            "stats" => Ok((200, serde_json::to_value(engine.stats(segs[1])?)?)),
            "entities" => {
                let limit = query_usize(params, "limit", 25);
                Ok((
                    200,
                    serde_json::to_value(engine.list_entities(segs[1], limit)?)?,
                ))
            }
            "models" => Ok((
                200,
                serde_json::to_value(engine.list_mental_models(segs[1])?)?,
            )),
            "export" => Ok((200, serde_json::to_value(engine.export_bank(segs[1])?)?)),
            _ => Ok(not_found(method, segs)),
        },
        ("GET", 4) if segs[0] == "banks" && segs[2] == "graph" => {
            let depth = query_usize(params, "depth", 2);
            let (seed, edges) = engine.entity_graph(segs[1], segs[3], depth)?;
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
            Ok((200, payload))
        }
        ("GET", 4) if segs[0] == "banks" && segs[2] == "models" => Ok((
            200,
            serde_json::to_value(engine.get_mental_model(segs[1], segs[3])?)?,
        )),
        ("POST", 5) if segs[0] == "banks" && segs[2] == "models" && segs[4] == "refresh" => Ok((
            200,
            serde_json::to_value(engine.refresh_mental_model(segs[1], segs[3])?)?,
        )),
        ("DELETE", 4) if segs[0] == "banks" && segs[2] == "models" => {
            let deleted = engine.delete_mental_model(segs[1], segs[3])?;
            Ok((200, json!({"deleted": deleted, "name": segs[3]})))
        }
        _ => Ok(not_found(method, segs)),
    }
}

fn not_found(method: &str, segs: &[&str]) -> (u16, Value) {
    (
        404,
        json!({"error": format!("no route for {method} /{}", segs.join("/"))}),
    )
}

fn map_error(e: HindsightError) -> (u16, Value) {
    let status = match &e {
        HindsightError::NotFound(_) => 404,
        HindsightError::InvalidInput(_) => 400,
        _ => 500,
    };
    (status, json!({"error": e.to_string()}))
}

fn create_bank(engine: &HindsightEngine, body: &Value) -> Result<(u16, Value)> {
    let id = body
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| HindsightError::InvalidInput("missing 'id'".into()))?;
    let name = body.get("name").and_then(Value::as_str);
    let mission = body.get("mission").and_then(Value::as_str);
    let sk = body.get("skepticism").and_then(Value::as_u64).unwrap_or(3) as u8;
    let lit = body.get("literalism").and_then(Value::as_u64).unwrap_or(3) as u8;
    let emp = body.get("empathy").and_then(Value::as_u64).unwrap_or(3) as u8;
    let bank = engine.create_bank(id, name, mission, Disposition::new(sk, lit, emp))?;
    Ok((200, serde_json::to_value(bank)?))
}

fn retain(engine: &HindsightEngine, bank: &str, body: &Value) -> Result<(u16, Value)> {
    let items = if let Some(arr) = body.get("items").and_then(Value::as_array) {
        arr.iter()
            .map(parse_retain_item)
            .collect::<Result<Vec<_>>>()?
    } else {
        vec![parse_retain_item(body)?]
    };
    let res = engine.retain_batch(bank, items)?;
    Ok((200, serde_json::to_value(res)?))
}

fn parse_retain_item(value: &Value) -> Result<RetainItem> {
    let content = value
        .get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| HindsightError::InvalidInput("missing 'content'".into()))?;
    let mut item = RetainItem::new(content);
    item.context = value
        .get("context")
        .and_then(Value::as_str)
        .map(str::to_string);
    item.kind_override = value
        .get("kind")
        .and_then(Value::as_str)
        .map(str::parse::<MemoryKind>)
        .transpose()?;
    item.timestamp = value
        .get("timestamp")
        .and_then(Value::as_str)
        .map(parse_dt)
        .transpose()?;
    item.tags = string_vec(value.get("tags"));
    if let Some(obj) = value.get("metadata").and_then(Value::as_object) {
        item.metadata = obj
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect::<BTreeMap<_, _>>();
    }
    Ok(item)
}

fn recall(engine: &HindsightEngine, bank: &str, body: &Value) -> Result<(u16, Value)> {
    let query = body
        .get("query")
        .and_then(Value::as_str)
        .ok_or_else(|| HindsightError::InvalidInput("missing 'query'".into()))?;
    let budget = body
        .get("budget")
        .and_then(Value::as_str)
        .map(str::parse::<RecallBudget>)
        .transpose()?
        .unwrap_or_default();
    let req = RecallRequest {
        bank_id: bank.to_string(),
        query: query.to_string(),
        budget,
        max_tokens: body
            .get("max_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(4096) as usize,
        limit: body
            .get("limit")
            .and_then(Value::as_u64)
            .map(|n| n as usize),
        kinds: parse_kinds(body.get("kinds"))?,
        tags: string_vec(body.get("tags")),
        after: body
            .get("after")
            .and_then(Value::as_str)
            .map(parse_dt)
            .transpose()?,
        before: body
            .get("before")
            .and_then(Value::as_str)
            .map(parse_dt)
            .transpose()?,
        include_mental_models: body
            .get("include_mental_models")
            .and_then(Value::as_bool)
            .unwrap_or(true),
    };
    Ok((200, serde_json::to_value(engine.recall(req)?)?))
}

fn reflect(engine: &HindsightEngine, bank: &str, body: &Value) -> Result<(u16, Value)> {
    let query = body
        .get("query")
        .and_then(Value::as_str)
        .ok_or_else(|| HindsightError::InvalidInput("missing 'query'".into()))?;
    let budget = body
        .get("budget")
        .and_then(Value::as_str)
        .map(str::parse::<RecallBudget>)
        .transpose()?
        .unwrap_or_default();
    let res = engine.reflect(ReflectRequest {
        bank_id: bank.to_string(),
        query: query.to_string(),
        budget,
        max_tokens: body
            .get("max_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(4096) as usize,
        context: body
            .get("context")
            .and_then(Value::as_str)
            .map(str::to_string),
        tags: string_vec(body.get("tags")),
    })?;
    Ok((200, serde_json::to_value(res)?))
}

fn create_model(engine: &HindsightEngine, bank: &str, body: &Value) -> Result<(u16, Value)> {
    let name = body
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| HindsightError::InvalidInput("missing 'name'".into()))?;
    let query = body
        .get("query")
        .and_then(Value::as_str)
        .ok_or_else(|| HindsightError::InvalidInput("missing 'query'".into()))?;
    let kind = body
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("summary");
    let model = engine.create_mental_model_with_kind(
        bank,
        name,
        query,
        string_vec(body.get("tags")),
        kind,
    )?;
    Ok((200, serde_json::to_value(model)?))
}

fn parse_kinds(value: Option<&Value>) -> Result<Vec<MemoryKind>> {
    let Some(arr) = value.and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    arr.iter()
        .filter_map(Value::as_str)
        .map(str::parse::<MemoryKind>)
        .collect()
}

fn string_vec(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn parse_dt(s: &str) -> Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .map(|d| d.with_timezone(&Utc))
        .map_err(|e| HindsightError::InvalidInput(format!("invalid timestamp '{s}': {e}")))
}

fn query_usize(params: &HashMap<String, String>, key: &str, default: usize) -> usize {
    params
        .get(key)
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

fn parse_query(query: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in query.split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(percent_decode(k), percent_decode(v));
    }
    map
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push(hi * 16 + lo);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_decode_roundtrip() {
        assert_eq!(percent_decode("hello%20world"), "hello world");
        assert_eq!(percent_decode("a+b"), "a b");
        assert_eq!(percent_decode("100%25"), "100%");
    }

    #[test]
    fn query_parsing() {
        let q = parse_query("limit=10&depth=3");
        assert_eq!(q.get("limit").map(String::as_str), Some("10"));
        assert_eq!(q.get("depth").map(String::as_str), Some("3"));
    }
}
