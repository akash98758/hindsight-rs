//! Minimal, dependency-free HTTP/1.1 REST API over the Hindsight engine.
//!
//! The server is intentionally single-dependency (std only) and local-first. It
//! exposes the same operations as the CLI: banks, retain, recall, reflect,
//! consolidate, stats, entities, graph, mental models, and export/import.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use uuid::Uuid;

/// Hard cap on a request body. The engine stores text; nothing legitimate
/// approaches this, and it stops a single connection from allocating without
/// bound from an attacker-supplied `Content-Length`.
const MAX_BODY_BYTES: usize = 10 * 1024 * 1024;
/// Cap on request-line + header bytes so a peer cannot stream headers forever.
const MAX_HEADER_BYTES: usize = 64 * 1024;
/// Per-connection socket read/write timeout (mitigates slow-loris).
const IO_TIMEOUT: Duration = Duration::from_secs(30);
/// Default number of connections handled concurrently.
const DEFAULT_MAX_CONNECTIONS: usize = 64;

use chrono::{DateTime, Utc};
use serde_json::{Value, json};

use crate::engine::HindsightEngine;
use crate::error::{HindsightError, Result};
use crate::types::{
    BankExport, Disposition, MemoryKind, RecallBudget, RecallRequest, ReflectRequest, RetainItem,
};

/// Runtime configuration for the REST server.
///
/// `token` enables `Authorization: Bearer ...` checks. `cors_origin` is only
/// emitted when explicitly configured; the server no longer sends a wildcard
/// CORS header by default.
#[derive(Debug, Clone)]
pub struct HttpConfig {
    pub token: Option<String>,
    pub cors_origin: Option<String>,
    pub max_connections: usize,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl HttpConfig {
    pub fn from_env() -> Self {
        let token = std::env::var("HINDSIGHT_HTTP_TOKEN")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
        let cors_origin = std::env::var("HINDSIGHT_CORS_ORIGIN")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
        let max_connections = std::env::var("HINDSIGHT_HTTP_MAX_CONNECTIONS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_CONNECTIONS)
            .clamp(1, 1024);
        Self {
            token,
            cors_origin,
            max_connections,
        }
    }
}

/// Starts the blocking REST API server with environment-derived security
/// settings. Each connection is handled on its own thread behind a shared
/// engine mutex, with a bounded number of concurrent connections.
pub fn serve(engine: HindsightEngine, host: &str, port: u16) -> Result<()> {
    serve_with_config(engine, host, port, HttpConfig::from_env())
}

/// Starts the blocking REST API server with explicit configuration.
pub fn serve_with_config(
    engine: HindsightEngine,
    host: &str,
    port: u16,
    mut config: HttpConfig,
) -> Result<()> {
    let listener = TcpListener::bind((host, port))?;
    let addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| format!("{host}:{port}"));
    eprintln!("hindsight-rs REST API listening on http://{addr}");
    if config.token.is_none() && !is_loopback_host(host) {
        let token = Uuid::new_v4().to_string();
        eprintln!(
            "warning: REST server is bound to {host} without HINDSIGHT_HTTP_TOKEN; \
             generated a bearer token for this run: {token}"
        );
        config.token = Some(token);
    }

    let shared = Arc::new(Mutex::new(engine));
    let limiter = Arc::new(ConnectionLimiter::new(config.max_connections));
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let Some(permit) = ConnectionPermit::try_new(Arc::clone(&limiter)) else {
                    let _ = write_response(
                        stream,
                        503,
                        &json!({"error": "server is at its connection limit"}),
                        &config,
                    );
                    continue;
                };
                let engine = Arc::clone(&shared);
                let config = config.clone();
                std::thread::spawn(move || {
                    let _permit = permit;
                    let panic_stream = stream.try_clone().ok();
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        handle_connection(stream, engine, &config)
                    }));
                    match result {
                        Ok(Ok(())) => {}
                        Ok(Err(err)) => eprintln!("http request error: {err}"),
                        Err(_) => {
                            eprintln!("http request handler panicked");
                            if let Some(stream) = panic_stream {
                                let _ = write_response(
                                    stream,
                                    500,
                                    &json!({"error": "internal server error"}),
                                    &config,
                                );
                            }
                        }
                    }
                });
            }
            Err(err) => eprintln!("http accept error: {err}"),
        }
    }
    Ok(())
}

fn is_loopback_host(host: &str) -> bool {
    host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

struct ConnectionLimiter {
    active: Mutex<usize>,
    available: Condvar,
    max: usize,
}

impl ConnectionLimiter {
    fn new(max: usize) -> Self {
        Self {
            active: Mutex::new(0),
            available: Condvar::new(),
            max,
        }
    }

    fn release(&self) {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        self.available.notify_one();
    }
}

struct ConnectionPermit {
    limiter: Arc<ConnectionLimiter>,
}

impl ConnectionPermit {
    fn try_new(limiter: Arc<ConnectionLimiter>) -> Option<Self> {
        let mut active = limiter.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= limiter.max {
            return None;
        }
        *active += 1;
        drop(active);
        Some(Self { limiter })
    }
}

impl Drop for ConnectionPermit {
    fn drop(&mut self) {
        self.limiter.release();
    }
}

fn handle_connection(
    stream: TcpStream,
    engine: Arc<Mutex<HindsightEngine>>,
    config: &HttpConfig,
) -> std::io::Result<()> {
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let request_line = read_bounded_line(&mut reader, 16 * 1024)?;
    if request_line.is_empty() {
        return Ok(());
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_path = parts.next().unwrap_or("/").to_string();

    let mut content_length: Option<usize> = None;
    let mut header_bytes = request_line.len();
    let mut headers: HashMap<String, String> = HashMap::new();
    loop {
        let line = read_bounded_line(&mut reader, 16 * 1024)?;
        if line.is_empty() || line == "\r\n" || line == "\n" {
            break;
        }
        header_bytes += line.len();
        if header_bytes > MAX_HEADER_BYTES {
            return write_response(
                stream,
                400,
                &json!({"error": "request headers too large"}),
                config,
            );
        }
        if let Some((name, value)) = line.split_once(':') {
            let name = name.trim().to_ascii_lowercase();
            let value = value.trim().to_string();
            if name == "content-length" {
                match value.parse::<usize>() {
                    Ok(n) => content_length = Some(n),
                    Err(_) => {
                        return write_response(
                            stream,
                            400,
                            &json!({"error": "invalid Content-Length"}),
                            config,
                        );
                    }
                }
            }
            headers.insert(name, value);
        }
    }

    if method == "OPTIONS" {
        return write_response(stream, 204, &Value::Null, config);
    }

    // `/health` is deliberately unauthenticated so process supervisors and
    // load balancers can probe liveness without a credential.
    let public_path = raw_path.split('?').next() == Some("/health");
    if !public_path && !authorized(&headers, config) {
        return write_response(
            stream,
            401,
            &json!({"error": "missing or invalid bearer token"}),
            config,
        );
    }

    let chunked = headers.get("transfer-encoding").is_some_and(|v| {
        v.split(',')
            .any(|t| t.trim().eq_ignore_ascii_case("chunked"))
    });
    if chunked && content_length.is_some() {
        return write_response(
            stream,
            400,
            &json!({"error": "Content-Length and Transfer-Encoding are mutually exclusive"}),
            config,
        );
    }

    let content_length = content_length.unwrap_or(0);
    if content_length > MAX_BODY_BYTES {
        return write_response(
            stream,
            413,
            &json!({"error": "request body exceeds limit", "max_bytes": MAX_BODY_BYTES}),
            config,
        );
    }

    let has_body = chunked || content_length > 0;
    if has_body
        && !headers.get("content-type").is_some_and(|v| {
            v.split(';')
                .next()
                .is_some_and(|t| t.trim().eq_ignore_ascii_case("application/json"))
        })
    {
        return write_response(
            stream,
            415,
            &json!({"error": "Content-Type must be application/json"}),
            config,
        );
    }

    let body = if chunked {
        match read_chunked_body(&mut reader) {
            Ok(body) => body,
            Err(BodyReadError::TooLarge) => {
                return write_response(
                    stream,
                    413,
                    &json!({"error": "request body exceeds limit", "max_bytes": MAX_BODY_BYTES}),
                    config,
                );
            }
            Err(BodyReadError::Malformed(message)) => {
                return write_response(stream, 400, &json!({"error": message}), config);
            }
            Err(BodyReadError::Io(err)) => return Err(err),
        }
    } else {
        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut body)?;
        }
        body
    };

    let (status, payload) = {
        let guard = engine.lock().unwrap_or_else(|e| e.into_inner());
        dispatch(&guard, &method, &raw_path, &body)
    };
    write_response(stream, status, &payload, config)
}

fn authorized(headers: &HashMap<String, String>, config: &HttpConfig) -> bool {
    let Some(expected) = config.token.as_deref() else {
        return true;
    };
    headers
        .get("authorization")
        .and_then(|value| value.strip_prefix("Bearer "))
        .is_some_and(|presented| constant_time_eq(presented.as_bytes(), expected.as_bytes()))
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let mut diff = 0u8;
    for (a, b) in left.iter().zip(right) {
        diff |= a ^ b;
    }
    diff == 0
}

enum BodyReadError {
    Io(std::io::Error),
    TooLarge,
    Malformed(&'static str),
}

impl From<std::io::Error> for BodyReadError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
) -> std::io::Result<String> {
    let mut out = Vec::new();
    loop {
        let mut byte = [0u8; 1];
        if reader.read(&mut byte)? == 0 {
            break;
        }
        out.push(byte[0]);
        if out.len() > max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "line too long",
            ));
        }
        if byte[0] == b'\n' {
            break;
        }
    }
    String::from_utf8(out).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "line is not valid UTF-8")
    })
}

fn read_chunked_body(
    reader: &mut BufReader<TcpStream>,
) -> std::result::Result<Vec<u8>, BodyReadError> {
    let mut body = Vec::new();
    loop {
        let line = read_bounded_line(reader, 128)?;
        if line.is_empty() {
            return Err(BodyReadError::Malformed("truncated chunk size"));
        }
        let size_text = line.trim().split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_text, 16)
            .map_err(|_| BodyReadError::Malformed("invalid chunk size"))?;
        if size == 0 {
            // Consume optional trailers until the blank line, with a cap so a
            // peer cannot keep the connection open with endless headers.
            let mut trailer_bytes = 0usize;
            loop {
                let trailer = read_bounded_line(reader, 8 * 1024)?;
                if trailer.is_empty() {
                    break;
                }
                trailer_bytes = trailer_bytes.saturating_add(trailer.len());
                if trailer_bytes > 8 * 1024 {
                    return Err(BodyReadError::Malformed("chunk trailers too large"));
                }
                if trailer == "\r\n" || trailer == "\n" {
                    break;
                }
            }
            break;
        }
        if body.len().saturating_add(size) > MAX_BODY_BYTES {
            return Err(BodyReadError::TooLarge);
        }
        let start = body.len();
        body.resize(start + size, 0);
        reader.read_exact(&mut body[start..])?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
        if &crlf != b"\r\n" {
            return Err(BodyReadError::Malformed("chunk is not terminated by CRLF"));
        }
    }
    Ok(body)
}

fn write_response(
    mut stream: TcpStream,
    status: u16,
    payload: &Value,
    config: &HttpConfig,
) -> std::io::Result<()> {
    let cors = config
        .cors_origin
        .as_deref()
        .map(|origin| {
            format!(
                "Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n"
            )
        })
        .unwrap_or_default();
    if status == 204 {
        let header = format!(
            "HTTP/1.1 204 No Content\r\n{cors}X-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(header.as_bytes())?;
        return stream.flush();
    }

    let body = serde_json::to_vec(payload)
        .unwrap_or_else(|_| b"{\"error\":\"serialization failed\"}".to_vec());
    let header = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{cors}X-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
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
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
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
            "reindex" => Ok((
                200,
                json!({"reindexed": engine.reindex(Some(segs[1]), 256)?}),
            )),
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

    #[test]
    fn auth_requires_an_exact_bearer_token() {
        let config = HttpConfig {
            token: Some("secret".to_string()),
            cors_origin: None,
            max_connections: 4,
        };
        let mut headers = HashMap::new();
        assert!(!authorized(&headers, &config));

        headers.insert("authorization".to_string(), "Bearer wrong".to_string());
        assert!(!authorized(&headers, &config));

        headers.insert("authorization".to_string(), "Bearer secret".to_string());
        assert!(authorized(&headers, &config));
    }

    #[test]
    fn auth_is_disabled_without_a_configured_token() {
        let config = HttpConfig {
            token: None,
            cors_origin: None,
            max_connections: 4,
        };
        assert!(authorized(&HashMap::new(), &config));
    }
}
