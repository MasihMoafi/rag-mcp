# Verifying rag-mcp

Verification uses the same entry point a user or agent uses. A CLI claim
needs the `rag` command. An MCP claim needs a real stdio JSON-RPC session.
A source-code search or a unit test alone is not proof of user-visible
retrieval behavior.

## Isolate first

Every manual check or experiment must use disposable copies of all four
rag stores. Choose a run directory outside the repository, for example
`$HOME/.cache/rag-verify/<name>/`, then export:

```bash
export RAG_MCP_CONFIG="$RUN/config.json"
export RAG_MCP_DATA_DIR="$RUN/index"
export RAG_MCP_WORKSPACE_DIR="$RUN/workspaces"
export RAG_MCP_TRACE_DIR="$RUN/traces"
```

Also use a throwaway `HOME` or `XDG_STATE_HOME` when testing companion or
client integration. Unset provider keys for offline checks. Do not use
`rag connect` or the real companion port; they modify real agent setup.
Do not put the store in a git-ignored repository folder: rag honors ignore
rules and will see an empty input there.

## Fast static checks

Run these before behavior checks and stop at the first failure:

```bash
.venv/bin/python -m compileall -q rag utils server.py tests scripts
sh scripts/lint.sh
.venv/bin/python -m pytest tests/unit/test_server_settings_contract.py -q
```

The unit suite is offline. The full keyless suite is:

```bash
.venv/bin/python -m pytest tests --ignore=tests/benchmarks -q
```

Keep `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` when a test does not
intentionally exercise a model download.

## Minimal CLI smoke

Create a small synthetic corpus outside the repository:

```bash
mkdir -p "$RUN/corpus"
printf '%s\n' \
  'Tomatoes need about six hours of direct sunshine each day.' \
  > "$RUN/corpus/garden.md"
printf '%s\n' \
  'The keeper refills the lamp oil every Thursday at dusk.' \
  > "$RUN/corpus/lighthouse.md"
```

Index and query it through the real CLI:

```bash
rag sources add verify --path "$RUN/corpus" --json
rag search "daylight requirement red vegetables" --workspace verify --json
rag workspaces --json
```

BM25-only mode is valid for exact-word checks. Meaning-search checks need
an explicitly configured embedding provider; a missing local model cache
is a skipped check, not a failure to hide. Do not use a hosted provider
unless its cost and limit have been approved.

Prove mutations with a second view. For example, after `sources add`,
inspect `rag workspaces --json`; after a query, inspect the latest run
with `rag runs --json --limit 1` or the trace files under the disposable
trace directory.

## Minimal MCP smoke

The MCP server speaks newline-delimited JSON-RPC over stdio. Modern clients
can discover it as a fresh process, without initialization:

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}' \
  | rag mcp
```

The reply must include `resultType: "complete"`, `supportedVersions`,
`capabilities`, cache hints and `_meta["io.modelcontextprotocol/serverInfo"]`.
Also check the legacy entry point in a separate process:

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"verify","version":"0"}}}' \
  | rag mcp
```

A passing response names the rag server in `serverInfo`. Tool-level
verification must call the real tool in the same stdio session, normally
`search_workspace` for retrieval-only behavior or `query_knowledge_base`
for answer behavior. Do not infer MCP behavior from the CLI alone.

## Paid or batch runs

Paid and batch runs are owned by `evals/paidrun.py`. It provides the
smoke gate, explicit confirmation, own-count cap, isolated stores and a
per-store lock. Record the estimated cost, maximum cap, provider models,
input corpus, output folder and result summary. A run without those
artifacts is not release evidence.

## Reporting

The offline-contracts workflow uploads its tested wheel and npm archive as
`rag-distributions`. When local builds are restricted, install that wheel
from the successful run for the exact checkout commit. Keep the artifact
hash and commit with the installation record; a version string alone does
not identify an unpublished source revision. Do not invoke the publication
workflow to produce a development install.

Report the exact command or MCP tool, the checkout commit, whether the
run was offline or hosted, and the artifacts produced. If a precondition
is absent — a model cache, provider approval or platform dependency —
say the check was skipped. Never substitute a weaker internal test while
calling the behavior verified.
