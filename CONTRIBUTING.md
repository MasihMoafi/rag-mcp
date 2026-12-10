# Contributing to rag-mcp

Contributions are welcome when they keep the retrieval boundary small:
a query names a file, folder or saved workspace; results carry evidence;
and source documents plus indexes remain local unless the user configures
a hosted embedding, reranking or answer provider.

Use the issue tracker for bugs and retrieval-quality reports. Include the
`ragmcp-cli` version, operating system, exact command or MCP tool call,
expected result and a small public reproduction corpus. Do not attach
private documents, real indexes, keys or personal paths.

## Setup

Python 3.10 or newer is supported; Python 3.10 is the compatibility floor.

```bash
uv sync --frozen --python 3.10 --group dev
```

The package is `ragmcp-cli`; the command is `rag`. For a source-checkout
run, use `.venv/bin/rag` or `uv run rag`. Do not run `rag connect`, plain
interactive `rag setup`, or `rag studio` as part of routine verification:
they change agent configuration, prompt for setup, or open a local UI.

## Checks

Run cheap checks first:

```bash
.venv/bin/python -m compileall -q rag utils server.py tests scripts
sh scripts/lint.sh
.venv/bin/python -m pytest tests --ignore=tests/benchmarks -q
```

The keyless CI suite uses the same pytest selection with dependency
installation and network isolation. Every manual or local test run must
use isolated rag state. Set all four store variables to a
temporary directory before invoking tests or manual smoke checks:

```bash
export RAG_MCP_CONFIG="$RUN/config.json"
export RAG_MCP_DATA_DIR="$RUN/index"
export RAG_MCP_WORKSPACE_DIR="$RUN/workspaces"
export RAG_MCP_TRACE_DIR="$RUN/traces"
```

`$RUN` is a temporary directory outside the repository. Never point these
variables at your normal rag configuration or index.

Ruff is pinned in the development dependency group. `scripts/lint.sh` is the
shared contributor/CI/pre-commit entry point: it checks the repository baseline
and the stricter maintained modules. Add newly maintained modules to that
list rather than duplicating flags or version pins in CI. Test observable
results through public interfaces; avoid assertions about private helper
calls or source-code spelling.

Type checking currently has a strict, ratcheted surface rather than full
coverage:

```bash
npx pyright --project pyrightconfig.json --pythonpath .venv/bin/python
```

The strict modules are named in `pyrightconfig.json`. When you expand that
list, keep the new module clean and do not weaken the global mode.

## Verification standard

A retrieval or MCP claim needs evidence from the real entry point: the
`rag` CLI for CLI behavior or a stdio MCP session for MCP behavior. Use a
small synthetic corpus, isolated stores and a second read-only command to
prove mutations. See `docs/VERIFYING.md` for exact smoke checks and the
evidence standard.

Hosted calls are not routine tests. Any paid or batch run goes through
`evals/paidrun.py`, keeps its isolated stores outside the repository, and
records its estimate, cap, inputs, outputs and provider models. Benchmark
evidence under `evals/experiments/` is append-only unless a change is
explicitly a reorganization that preserves provenance.

## Public/private boundary

This repository is public. Do not commit private corpora, PDFs you do not
have the right to redistribute, real LanceDB indexes, workspace stores,
traces containing private text, credentials or machine-specific paths.
The optional local agent file `.agents/AGENTS.local.md` is maintainer
state and must stay untracked.

Project code is MIT licensed. Contribute only work you have the right to
share.
