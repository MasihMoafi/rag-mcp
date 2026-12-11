"""Fit on the calibration scope, then check a frozen floor on a disjoint scope."""

import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from rag.core import RAGPipeline
from rag.index_config import RAG_CONFIG_V2
from rag.relevance import BGE_SMALL_EN_COSINE_FLOOR

CASES = Path(__file__).with_name("cases.json")
MODEL = "BAAI/bge-small-en-v1.5"


def measure(scope, examples, root):
    sources = root / scope
    sources.mkdir()
    paths = []
    for index, passage in enumerate(examples["passages"]):
        path = sources / f"{index}.txt"
        path.write_text(passage)
        paths.append(str(path))

    pipeline = RAGPipeline({
        **RAG_CONFIG_V2, "embed_provider": "fastembed", "embed_model": MODEL,
        "backend": "lancedb", "reranker_type": "off", "document_paths": paths,
        "persist_dir": str(root / "index" / scope),
    })
    try:
        rows = []
        for query, target in examples["queries"]:
            dense = pipeline.vector_db.search_vector(query, top_k=len(paths))
            lexical = pipeline.vector_db.search_fts(query, top_k=len(paths))
            scores = {int(Path(doc["source"]).stem): doc["score"] for doc in dense}
            assert len(scores) == len(paths)
            rows.append({
                "query": query, "target": target, "cosines": scores,
                "lexical": [int(Path(doc["source"]).stem) for doc in lexical],
                "returned": [int(Path(doc["source"]).stem) for doc in pipeline.search(query)],
            })
        return rows
    finally:
        pipeline.close()


def fit(rows):
    # Weight retaining the target and rejecting the hardest wrong neighbor equally.
    positives = [row["cosines"][row["target"]] for row in rows if row["target"] is not None]
    negatives = [max(score for doc, score in row["cosines"].items() if doc != row["target"])
                 for row in rows]
    # Whole hundredths limit precision. Use the middle of the best grid values,
    # independent of the held-out scope. Integer arithmetic preserves ties.
    grid = range(0, 101)
    def utility(point):
        keep = sum(score >= point / 100 for score in positives)
        reject = sum(score < point / 100 for score in negatives)
        return keep * len(negatives) + reject * len(positives)
    best = max(map(utility, grid))
    options = [point for point in grid if utility(point) == best]
    return {
        "minimum_positive": min(positives), "maximum_negative": max(negatives),
        "best_grid_points": options, "chosen_floor": options[len(options) // 2] / 100,
    }


def cli_smoke(root, positives, negatives):
    # Exercise the installed CLI using a positive that lexical search missed
    # and the reported nonsense query, on the same public held-out documents.
    positive = next(row for row in positives if row["target"] not in row["lexical"])
    negative = next(row for row in negatives if row["query"] == "xyzzy quuxblort")
    results = []
    for row in [positive, negative]:
        command = [str(Path(sys.executable).with_name("rag")), "search", row["query"],
                   "--path", str(root / "held_out"), "--json"]
        response = subprocess.run(command, capture_output=True, text=True, check=True,
                                  env={**os.environ, "RAG_MCP_EMBED_PROVIDER": "fastembed",
                                       "RAG_MCP_EMBED_MODEL": MODEL, "RAG_MCP_RERANKER_TYPE": "off",
                                       "RAG_MCP_ANSWER_PROVIDER": "off"})
        passages = json.loads(response.stdout)["passages"]
        returned = [int(Path(doc["name"]).stem) for doc in passages]
        expected = [] if row["target"] is None else [row["target"]]
        assert returned[:1] == expected, (row["query"], returned)
        results.append({"query": row["query"], "returned": returned})
    return results


def main(report_path):
    examples = json.loads(CASES.read_text())
    report = {"model": MODEL, "fastembed_version": version("fastembed"),
              "fixture_sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
              "configured_floor": BGE_SMALL_EN_COSINE_FLOOR}
    try:
        with TemporaryDirectory(prefix="rag-bge-eval-") as directory:
            root = Path(directory)
            os.environ.update(RAG_MCP_CONFIG=str(root / "config.json"),
                              RAG_MCP_DATA_DIR=str(root / "index"),
                              RAG_MCP_WORKSPACE_DIR=str(root / "workspaces"),
                              RAG_MCP_TRACE_DIR=str(root / "traces"))
            calibration = measure("calibration", examples["calibration"], root)
            fit_result = fit(calibration)
            report.update(calibration=calibration, fit=fit_result)
            print("Calibration:", fit_result, flush=True)
            if fit_result["chosen_floor"] != BGE_SMALL_EN_COSINE_FLOOR:
                raise SystemExit("Set the calibrated floor before evaluating the held-out scope.")
            held_out = measure("held_out", examples["held_out"], root)
            report["held_out"] = held_out
            positives = [row for row in held_out if row["target"] is not None]
            negatives = [row for row in held_out if row["target"] is None]
            summary = {
                "paraphrases_at_1": sum(r["returned"][:1] == [r["target"]] for r in positives),
                "paraphrases": len(positives),
                "semantic_only_hits": sum(r["target"] not in r["lexical"] and
                                          r["target"] in r["returned"] for r in positives),
                "irrelevant_queries_empty": sum(not r["returned"] for r in negatives),
                "irrelevant_queries": len(negatives),
            }
            report["held_out_summary"] = summary
            print("Held out:", summary, flush=True)
            if (summary["paraphrases_at_1"] != len(positives) or not summary["semantic_only_hits"]
                    or summary["irrelevant_queries_empty"] != len(negatives)):
                raise SystemExit("Held-out retrieval regression; see the per-query report.")
            report["cli_smoke"] = cli_smoke(root, positives, negatives)
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
