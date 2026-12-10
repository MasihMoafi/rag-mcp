# MCP compatibility

rag exposes its scoped retrieval and workspace tools over newline-delimited
JSON-RPC on stdio (`rag mcp`). The protocol adapter owns version handling
and transport behavior; retrieval remains behind `rag.execution`.

## Protocol reference

The official [versioning page](https://modelcontextprotocol.io/docs/2026-07-28/learn/versioning)
identifies **2026-07-28 as current**, not final. In MCP terminology, final
revisions are past, frozen specifications. The current revision changes
the request lifecycle:

- [Versioning](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning):
  requests declare their version and client capabilities in `params._meta`;
  modern clients do not need an `initialize` handshake. Servers can retain
  the handshake for older clients.
- [Discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover):
  servers implement `server/discover` to advertise supported versions,
  capabilities and identity. Clients may call tools directly instead.
- [Cancellation](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/cancellation):
  stdio clients send `notifications/cancelled` with the in-flight request
  ID. Unknown or completed IDs are harmless. Cancellation is best effort
  and does not undo effects already committed.
- [Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools):
  modern completed results carry `resultType: "complete"`. An
  `outputSchema` is optional and describes structured tool content; it is
  separate from the result lifecycle discriminator.
- [Caching](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching):
  completed discovery and tool-list results require `ttlMs` and
  `cacheScope` hints. These describe metadata freshness, not retrieval
  result caching or permission to share private passages.

## Scope

The compatibility work focuses on stateless requests, discovery,
cancellation, and the result and cache fields needed to support them.
Existing clients can continue using the legacy handshake.
The advertised revisions are `2026-07-28`, `2025-11-25` and `2025-06-18`.
An unsupported legacy handshake preference receives a supported revision
instead of being echoed as though it were implemented.

The modern revision also [removes `ping`](https://modelcontextprotocol.io/specification/2026-07-28/changelog).
Use `server/discover` to check a modern server; `ping` remains available
to initialized legacy clients.

Tool operations run serially so retrieval caches and process-wide settings
remain isolated from other tool calls. The stdio reader stays responsive
to control messages while a tool runs. Query, search and evaluation requests
use the engine's cancellation checkpoints; a provider or native operation
already running may finish before the next checkpoint. Pending requests
can be cancelled before they start. An active mutation without a safe
cancellation checkpoint may still finish, but its cancelled request no
longer receives a reply. Read the affected state again before deciding
whether to retry a mutation.

Subscriptions, multi-round-trip input and the Tasks extension are separate
features. Rag does not need to advertise them to serve its current tools.
Consider Tasks only when there is a concrete requirement for durable
indexing or evaluation jobs; a transport cancellation mechanism alone
does not provide resumable jobs.

## Maintenance

Protocol tests should use real stdio sessions and inspect replies and
observable effects. Include fresh modern clients, legacy clients, and
cancellation followed by a successful request. Unsupported versions and
malformed requests must produce errors without poisoning later requests.
Run tests with all four rag stores isolated, as described in
[Verifying rag-mcp](VERIFYING.md).

The retired Claude marketplace plugin has been removed. Configure clients
through `rag connect` or point their MCP configuration at `rag mcp`;
installation and command examples live in the [README](../README.md).
