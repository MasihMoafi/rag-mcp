#!/bin/sh
# Use the locked development Ruff in both CI and contributor checks.
set -eu
cd "$(dirname "$0")/.."
.venv/bin/ruff check rag utils server.py tests scripts
.venv/bin/ruff check --isolated --target-version py310 --select E4,E7,E9,F \
  rag/server.py rag/query.py rag/scope.py rag/mcp_stdio.py tests/integration/test_mcp_protocol.py rag/cli.py rag/keys.py rag/cli_agents.py rag/settings.py
