# rag-mcp agent rules

rag-mcp is a scoped hybrid-search engine for agents and document work,
shipped as the `rag` command and a stdio MCP server. It indexes locally,
combines BM25 with optional vector retrieval and reranking, and returns
cited passages or a short answer grounded in them.

## Thesis

A coding agent should not have to choose between opening files one at a
time and dumping a whole repository into context. Scoped, cited search is
the middle path: every query names an explicit file, folder or workspace,
and the result must identify the source passages it used.

## Non-goals

- Unscoped search across a machine or repository.
- A hosted index or a requirement to upload source documents.
- Broad architectural rewrites without an explicit maintainer request.

## Start here

- User promises, install paths and configuration: `README.md`.
- Contribution workflow: `CONTRIBUTING.md`.
- Verification standard: `docs/VERIFYING.md`.
- MCP protocol compatibility and scope: `docs/MCP.md`.
- Optional environment variables: `docs/ENVIRONMENT.md`.
- Evaluation layout and paid-run guardrails: `evals/paidrun.py` and
  `evals/experiments/`.
- If `.agents/AGENTS.local.md` exists, read it before acting. It is
  maintainer-local, untracked and must never be committed.

## Rules

- Start public branches from `origin/main` unless the task names another
  reviewed base.
- This repository is public. Never commit credentials, private corpora,
  personal paths, real user indexes, session logs or machine-specific
  state.
- Every test or experiment that writes rag state must isolate all four
  stores: `RAG_MCP_CONFIG`, `RAG_MCP_DATA_DIR`,
  `RAG_MCP_WORKSPACE_DIR` and `RAG_MCP_TRACE_DIR`.
- Use one workspace store per concurrent job. Rag intentionally does not
  wait for another process holding that store's execution lock.
- Do not place an isolated store inside a git-ignored folder of the
  repository; rag correctly skips git-ignored input there and appears to
  find no documents.
- Paid or batch provider runs go through `evals/paidrun.py`, with its
  smoke gate, explicit confirmation, spend cap, isolated stores and lock.
  Never use a real provider key for ordinary offline verification.
- Treat `evals/experiments/` as evidence. Do not delete, regenerate or
  re-score recorded runs without preserving their inputs, outputs and
  provenance.
- Do not broadly refactor `rag/core.py` unless the maintainer asks.
  Interface adapters such as `rag/server.py`, `rag/cli.py` and
  `rag/companion.py` still need small, test-covered changes.
- Source files and indexes stay local. Hosted embedding, reranking,
  contextual retrieval and answer synthesis send only the configured
  query, chunks or evidence to their providers; document that boundary
  when changing it.
