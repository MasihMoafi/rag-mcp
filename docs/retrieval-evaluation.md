# Compare two retrieval settings

This example measures what happens when you increase the limit on returned passages from
one passage to two. It uses keyword search, two questions with one relevant
passage each, and a third question with two. You need `rag` on your path and
Python 3. The example uses temporary files and runs without an API key.

Copy and run the whole block:

```bash
python3 - <<'PY'
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

documents = {
    "greenhouse.txt": "Replace the irrigation filter every 30 days.",
    "observatory.txt": "Clean the telescope mirror in May.",
    "workshop.txt": "Clean the workshop filter after use.",
}
questions = {
    "irrigation": {"greenhouse.txt"},
    "telescope": {"observatory.txt"},
    "filter": {"greenhouse.txt", "workshop.txt"},
}
rag_command = os.environ.get("RAG_EVAL_DEMO_RAG", "rag")
env = {key: value for key, value in os.environ.items() if not key.startswith("RAG_MCP_")}


def rag(*args):
    result = subprocess.run([rag_command, *args, "--json"], env=env, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(result.stderr or result.stdout)
    return json.loads(result.stdout)


with TemporaryDirectory(prefix="rag-evaluation-") as directory:
    root = Path(directory)
    env.update(
        RAG_MCP_CONFIG=str(root / "config.json"),
        RAG_MCP_DATA_DIR=str(root / "index"),
        RAG_MCP_WORKSPACE_DIR=str(root / "workspaces"),
        RAG_MCP_TRACE_DIR=str(root / "traces"),
        RAG_MCP_EMBED_PROVIDER="none",
        RAG_MCP_RERANKER_TYPE="off",
        RAG_MCP_CONTEXTUAL_RETRIEVAL="off",
        RAG_MCP_ANSWER_PROVIDER="off",
    )
    corpus = root / "corpus"
    corpus.mkdir()
    for name, text in documents.items():
        (corpus / name).write_text(text + "\n", encoding="utf-8")
    rag("sources", "add", "demo", "--path", str(corpus))
    for query in questions:
        rag("evaluations", "demo", "--add", query)

    for limit, expected_recall in [(2, 1.0), (1, 0.8333)]:
        env["RAG_MCP_RERANK_TOP_K"] = str(limit)
        batch = rag("evaluations", "demo", "--run")
        assert batch["status"] == "success", batch["error"]
        print(f"Returned passage limit: {limit}")
        for question, row in zip(batch["questions"], batch["rows"]):
            query, run_id = question["question"], row["run_id"]
            passages = rag("runs", run_id, "--result")["evidence"]
            expected = questions[query]
            assert len(passages) == min(limit, len(expected)), (query, limit, passages)
            assert {passage["name"] for passage in passages} <= expected
            for passage in passages:
                print(f"  {query} [{passage['rank']}] {passage['content'].strip()}")
                if limit == 2:
                    rag("labels", "demo", batch["batch_id"], "--set",
                        f"{run_id}:{passage['rank']}:relevant")
        scores = rag("labels", "demo", batch["batch_id"], "--scores")["summary"]
        assert scores["judged_questions"] == len(questions), scores
        assert scores["recall"] == expected_recall, scores
        print(f"  Mean recall: {scores['recall']:.4f}")
PY
```

With a limit of two, the `filter` question finds both the greenhouse and the
workshop passages, and mean recall is **1.0000**. With a limit of one, it finds
one of them. The other questions still find their one relevant passage each, so
mean recall is **(1 + 1 + 0.5) / 3 = 0.8333**. The second run reuses the human
relevance labels from the first because the sources and questions match.

Labels carry over only when the workspace revision, selected source IDs,
question ID and question text match. Two spans from one source match when
they overlap by at least half the shorter span. A labeled span that matches
two groups joins them into one answer, regardless of labeling order.
