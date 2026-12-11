# Environment variables

rag-mcp does not load `.env` files automatically. Set variables in the
shell, the MCP client configuration, or the process manager that starts
`rag`.

The complete retrieval and model table is maintained in
[`README.md`](../README.md#configuration). This file owns only the local
process and state variables most often needed by agents.

## State isolation

Set all four together for every disposable test or experiment:

| Variable | Purpose |
| --- | --- |
| `RAG_MCP_CONFIG` | rag settings file |
| `RAG_MCP_DATA_DIR` | LanceDB/index data |
| `RAG_MCP_WORKSPACE_DIR` | saved workspace metadata and execution locks |
| `RAG_MCP_TRACE_DIR` | run traces and saved results |

Use one store set per concurrent job and keep it outside the repository.
Do not point these variables at your normal user store for verification.

## Scope and local services

| Variable | Purpose |
| --- | --- |
| `RAG_MCP_WORKSPACE_ROOT` | base for relative MCP document paths |
| `RAG_MCP_ALLOWED_ROOTS` | optional allow-list of roots the MCP server may read |
| `RAG_MCP_OLLAMA_URL` | local Ollama endpoint, normally `http://localhost:11434` |

## Hosted providers

`OPENROUTER_API_KEY` enables OpenRouter-backed reranking or synthesis
when configured. `RAG_MCP_EMBED_API_KEY` is used only by an
`openai_compatible` embedding provider. `ANTHROPIC_API_KEY` is required
only for optional contextual retrieval. Never commit these values or put
them in documentation.

Hosted embedding, reranking, contextual retrieval and answer synthesis
transmit the configured text or evidence to that provider. Use
`rag config reranker off` or `RAG_MCP_ANSWER_PROVIDER=off` when a run
must remain retrieval-only.

## Model-download proxies

FastEmbed respects HTTP/HTTPS proxies and `NO_PROXY`; importing local
database backends does not remove proxy variables. If a download proxy is
unsupported, FastEmbed tries its cache only. A cache miss reports the proxy
variable without exposing its URL or credentials.

The light install includes the SOCKS transports. For the common `socks://`
alias, Rag first tries the cache, then downloads in a separate process using
`socks5h://` so destination DNS is resolved by the proxy. Only that child gets
the normalized proxy settings; credentials, `NO_PROXY` exclusions and the
parent process environment remain unchanged. The child downloads model files
without inference; the parent loads them from the cache. `socks5://` and
`socks5h://` use the same isolated download path. The child disables the optional
Xet transfer backend so older Xet installations cannot break SOCKS downloads. Rag never silently bypasses the proxy.
