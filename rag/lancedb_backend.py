"""
LanceDB Vector and Hybrid Search Backend for RAG V2.

Replaces embedded Qdrant + custom Python BM25 with native LanceDB:
- Columnar Apache Arrow storage on disk
- Memory-mapped zero-copy reads
- Native Tantivy-powered Full Text Search (BM25)
- Native vector search + RRF hybrid fusion
"""

from __future__ import annotations

import contextvars
import os
import re
import shutil
import sys
from typing import Any, Callable, Dict, List

import lancedb
import pyarrow as pa
from tantivy import Filter, TextAnalyzerBuilder, Tokenizer
from .backend_embeddings import embed_batch, embed_single


_IDENTIFIER_BOUNDARY = re.compile(
    r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[_:./\\-]+"
)


def _prose_keyword_query(text: str) -> str:
    """Keep the unstemmed symbol field from matching only English stop words."""
    # Leave quoted phrases, identifiers, operators and exact code syntax to FTS.
    if not re.fullmatch(r"[a-zA-Z0-9\s.,!?']+", text) or re.search(r"\b(?:AND|OR|NOT)\b", text):
        return text
    analyzer = (TextAnalyzerBuilder(Tokenizer.simple()).filter(Filter.lowercase())
                .filter(Filter.stopword("english")).build())
    words = analyzer.analyze(text)
    return " ".join(words) or text


class LanceDBBackend:
    """Embedded LanceDB backend supporting vector, FTS (Tantivy BM25), and hybrid search."""

    keyword_stemming = False  # set per instance in __init__

    def __init__(
        self,
        table_name: str,
        embedding_fn: Callable | None,
        vector_size: int = 768,
        distance: str = "cosine",
        persist_path: str = "./lancedb_storage",
        keyword_stemming: bool = False,
    ):
        self.keyword_stemming = keyword_stemming
        self.table_name = re.sub(r"[^A-Za-z0-9_]", "_", table_name)
        self.embedding_fn = embedding_fn
        self.vector_size = vector_size
        self.distance = distance.lower()
        self.persist_path = persist_path

        os.makedirs(self.persist_path, exist_ok=True)
        sys.stderr.write(f"[LanceDB] Opening database at: {self.persist_path}\n")
        self.db = lancedb.connect(self.persist_path)
        self.table = None
        self._init_table()

    def _init_table(self):
        """Open existing table if present."""
        try:
            if hasattr(self.db, "table_names"):
                table_names = self.db.table_names()
            elif hasattr(self.db, "list_tables"):
                table_names = self.db.list_tables()
            else:
                table_names = []
            if self.table_name not in table_names and len(table_names) == 1:
                # A published index carried into a new generation keeps the name
                # it was created under, and a storage directory holds one table.
                self.table_name = table_names[0]
            if self.table_name in table_names:
                self.table = self.db.open_table(self.table_name)
                sys.stderr.write(f"[LanceDB] Opened existing table: {self.table_name} ({len(self.table)} rows)\n")
        except Exception as e:
            sys.stderr.write(f"[LanceDB] Notice during init: {type(e).__name__}\n")

    @staticmethod
    def _identifier_words(content: str) -> str:
        """Content with identifier boundaries turned into spaces.

        Tantivy's default tokenizer splits on non-alphanumerics, so
        ``queued_user_messages`` is already three words but ``QueuedUserMessage``
        is one opaque token. Indexing this alongside the raw content lets a
        plain-English query reach a CamelCase symbol.
        """
        return _IDENTIFIER_BOUNDARY.sub(" ", content)

    _embed_single = embed_single

    def _batch_embed(self, texts: List[str]) -> List[List[float]]:
        return embed_batch(self, texts, "[LanceDB] Batch embed_documents failed")

    def add_documents_batch(self, documents: List[Dict[str, Any]], batch_size: int = 512):
        """Add documents to LanceDB in optimal GPU batches ($B=512$) and build Tantivy FTS index."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if not documents:
            return

        total = len(documents)
        sys.stderr.write(f"[LanceDB] Indexing {total} documents in GPU batches of {batch_size}...\n")



        batch_error = None
        # LanceDB can read later batches on another thread, where the request trace is not visible.
        context = contextvars.copy_context()

        def batches():
            nonlocal batch_error
            schema = None
            try:
                for i in range(0, total, batch_size):
                    batch = documents[i : i + batch_size]
                    contents = [doc.get("content", "") for doc in batch]
                    if self.embedding_fn is None:
                        vectors = [None] * len(batch)
                    else:
                        # A refresh carries the vectors of unchanged passages, so
                        # only new text is sent to the embedding provider.
                        vectors = [doc.get("vector") for doc in batch]
                        missing = [index for index, vector in enumerate(vectors) if vector is None]
                        embedded = context.run(self._batch_embed, [contents[index] for index in missing]) if missing else []
                        if len(embedded) != len(missing):
                            raise ValueError(f"Embedding count {len(embedded)} does not match document count {len(missing)}.")
                        for index, vector in zip(missing, embedded):
                            vectors[index] = vector
                        del embedded
                    records = []
                    for j, (doc, vector) in enumerate(zip(batch, vectors)):
                        record = {
                            "id": str(doc.get("id", i + j)),
                            "content": doc.get("content", ""),
                            "file_path": str(doc.get("file_path", "")),
                            "source": str(doc.get("source", doc.get("file_path", ""))),
                            "heading": str(doc.get("heading", "")),
                            "location": str(doc.get("location", "")),
                            "start_line": int(doc.get("start_line", 0)),
                            "end_line": int(doc.get("end_line", 0)),
                            "start_offset": int(doc.get("start_offset", -1)),
                            "end_offset": int(doc.get("end_offset", -1)),
                            "page_number": int(doc.get("page_number", 0)),
                            "original_content": str(doc.get("original_content", doc.get("content", ""))),
                            "symbols": self._identifier_words(doc.get("content", "")),
                        }
                        if vector is not None:
                            record["vector"] = vector
                        records.append(record)
                    if schema is None:
                        schema = pa.schema([
                            (key, pa.int64() if key in {"start_line", "end_line", "start_offset", "end_offset", "page_number"} else pa.string())
                            for key in records[0] if key != "vector"
                        ])
                        if self.embedding_fn is not None:
                            schema = schema.append(pa.field("vector", pa.list_(pa.float32(), len(vectors[0]))))
                    arrow_batch = pa.RecordBatch.from_pylist(records, schema=schema)
                    del records, record, vectors, vector
                    yield arrow_batch
            except GeneratorExit:
                raise
            except BaseException as error:
                batch_error = error
                # Arrow wraps iterator errors; do not embed provider details in its message.
                raise RuntimeError("Embedding batch preparation failed.") from None

        # mode="overwrite" keeps every earlier version's data files and FTS indexes, so each
        # refresh grew the scope directory by a whole copy of the index. Build a fresh table under
        # a staging name and move it into place once complete, so a provider failure mid-build
        # leaves the current table untouched. OSS LanceDB cannot rename a table; a local table is
        # its directory, so the move is a directory move. A connection with nothing on disk
        # (in-memory, or a test double) keeps the built table as it is.
        staging_name = f"{self.table_name}__rebuild"
        root = getattr(self, "persist_path", None)
        staging_dir = os.path.join(root, f"{staging_name}.lance") if root else None
        if staging_dir and os.path.isdir(staging_dir):
            shutil.rmtree(staging_dir)
        try:
            built = self.db.create_table(staging_name, data=batches(), mode="overwrite")
        except BaseException:
            if staging_dir and os.path.isdir(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
            if batch_error is not None:
                raise batch_error from None
            raise
        if getattr(self, "table", None) is not None:
            self.db.drop_table(self.table_name)
        if staging_dir and os.path.isdir(staging_dir):
            shutil.move(staging_dir, os.path.join(root, f"{self.table_name}.lance"))
            self.table = self.db.open_table(self.table_name)
        else:
            self.table = built
        sys.stderr.write(f"[LanceDB] Created table '{self.table_name}' with {total} records.\n")

        # Create Full Text Search (FTS) index using Tantivy
        try:
            # stem/stop-word removal and positionless indexing are wrong for code:
            # they drop "is not", mangle identifiers, and make any quoted phrase
            # query raise instead of returning results.
            # Native FTS indexes one field each, so the identifier column gets its own.
            for column in ("content", "symbols"):
                # Prose gains from stemming ("deployment" finds "deploy"); identifiers stay exact.
                prose = self.keyword_stemming and column == "content"
                self.table.create_fts_index(
                    column,
                    replace=True,
                    with_position=True,
                    language="English",
                    stem=prose,
                    remove_stop_words=prose,
                    ascii_folding=prose,
                )
            sys.stderr.write("[LanceDB] Built FTS indexes on 'content' and 'symbols'.\n")
        except Exception as e:
            sys.stderr.write(f"[LanceDB] FTS index creation failed: {type(e).__name__}\n")
            raise

    def search_vector(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Vector similarity search. Empty when no embedding model is configured."""
        if self.embedding_fn is None or self.table is None or len(self.table) == 0:
            return []

        query_vector = self._embed_single(query)
        metric_map = {"cosine": "cosine", "euclidean": "l2", "dot": "dot"}
        metric = metric_map.get(self.distance, "cosine")

        results = (
            self.table.search(query_vector, vector_column_name="vector")
            .metric(metric)
            .select([name for name in self.table.schema.names if name != "vector"] + ["_distance"])
            .limit(top_k)
            .to_list()
        )

        formatted = []
        for hit in results:
            # Distance in LanceDB: for cosine, score = 1 - distance (similarity)
            distance = hit.get("_distance", 0.0)
            score = 1.0 - distance if metric == "cosine" else -distance
            doc = {k: v for k, v in hit.items() if k not in ("vector", "_distance")}
            doc["score"] = score
            formatted.append(doc)
        return formatted

    def search_fts(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Tantivy BM25 full-text search."""
        if self.table is None or len(self.table) == 0:
            return []

        try:
            schema = getattr(self.table, "schema", None)
            names = list(schema.names) if schema is not None else []
            fts_columns = [
                name for name in ("content", "symbols") if name in names
            ] or ["content"]
            payload = [name for name in names if name not in ("vector", "symbols")]

            def keyword_search(text, columns):
                return (
                    self.table.search(text, query_type="fts", fts_columns=columns)
                    .select(payload + ["_score"])
                    .limit(top_k)
                    .to_list()
                )

            # LanceDB treats text wrapped in double quotes as one phrase, which it refuses across
            # several columns. A single quoted phrase searches the prose column; when it finds
            # nothing (a whole question in quotes, say), or the quotes are not one phrase, the
            # words are searched normally.
            stripped = query.strip()
            results = []
            if len(stripped) >= 2 and stripped[0] == stripped[-1] == '"':
                inner = stripped[1:-1]
                if inner.strip() and '"' not in inner:
                    results = keyword_search(stripped, ["content"])
                if not results:
                    words = " ".join(stripped.replace('"', " ").split())
                    results = keyword_search(words, fts_columns) if words else []
            else:
                terms = _prose_keyword_query(query) if self.keyword_stemming else query
                results = keyword_search(terms, fts_columns)
            formatted = []
            for hit in results:
                score = hit.get("_score", 1.0)
                doc = {
                    k: v
                    for k, v in hit.items()
                    if k not in ("vector", "symbols", "_distance", "_score")
                }
                doc["score"] = score
                formatted.append(doc)
            return formatted
        except Exception as e:
            # Deliberately propagate: a retrieval failure must never reach the
            # caller disguised as "no matches". See
            # tests/unit/test_backend_contract.py::test_fts_failure_is_not_reported_as_no_matches.
            sys.stderr.write(f"[LanceDB] FTS search failed: {type(e).__name__}\n")
            raise

    def stored_documents(self) -> List[Dict[str, Any]]:
        """Every stored passage with its vector, so a refresh reuses embeddings."""
        if self.table is None:
            return []
        return self.table.to_arrow().to_pylist()

    def count(self) -> int:
        """Get document count."""
        return len(self.table) if self.table is not None else 0

    def clear(self):
        """Drop table."""
        try:
            self.db.drop_table(self.table_name)
            self.table = None
            sys.stderr.write(f"[LanceDB] Dropped table: {self.table_name}\n")
        except Exception as e:
            sys.stderr.write(f"[LanceDB] Clear notice: {type(e).__name__}\n")
