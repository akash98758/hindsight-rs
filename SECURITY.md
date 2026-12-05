# Security policy

## Supported versions

Security fixes are applied to the latest release on the `main` branch.

## Reporting a vulnerability

Please **do not** open a public issue for a suspected vulnerability. Instead,
use GitHub's private vulnerability reporting:

1. Go to the repository's **Security** tab.
2. Choose **Report a vulnerability**.
3. Include affected version, platform, reproduction steps, and impact.

You will receive an acknowledgement as soon as possible, and a coordinated
disclosure once a fix is available.

## Scope and defaults

`hindsight-rs` is a local-first, single-process engine. By default:

- The REST server binds to `127.0.0.1` by default. It has **no authentication
  unless `HINDSIGHT_HTTP_TOKEN` is set**; when set, requests except `/health`
  require `Authorization: Bearer <token>`. If bound to a non-loopback host with
  no token configured, the server generates a per-run token and prints it.
- CORS headers are disabled unless `HINDSIGHT_CORS_ORIGIN` is set to one exact
  origin. The server never sends a wildcard CORS header.
- `HINDSIGHT_HTTP_MAX_CONNECTIONS` (default `64`) bounds concurrent connections.
- The MCP server communicates over stdio and has no network listener.
- The SQLite database is a local file with no encryption at rest.
- Provider credentials are read only from `HINDSIGHT_*` environment variables;
  a generic `OPENAI_API_KEY` is not used implicitly.

Do not expose the REST server to untrusted networks without transport security
(TLS/reverse proxy) and a token. MCP stdio should only be launched by a trusted
client process.
