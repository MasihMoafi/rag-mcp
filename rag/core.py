"""Compose the retrieval pipeline while retaining legacy import and method hooks."""

import sys
import os
import gc
try:
    import torch
except ImportError:  # light install without PyTorch: CPU only, no sentence-transformers
    torch = None

from .embeddings import build_embedder, probe_dimensions
from .contextual_retrieval import AnthropicContextualizer
from .lancedb_backend import LanceDBBackend
from . import ingestion, parsing, reranking, tracing
from .bm25 import BM25Index, prose_keyword_query
from .chunking import chunk_text, chunk_document
from .index_lifecycle import open_or_build
from .query_lifecycle import QueryLifecycle
from .relevance import cosine_floor


def select_device() -> str:
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    return "mps" if mps and mps.is_available() else "cpu"


def device_for_config(config: dict) -> str:
    if (str(config.get("embed_provider") or "none").lower() == "openai_compatible"
            and str(config.get("reranker_type") or "auto").lower()
            in {"off", "none", "disabled", "openrouter"}):
        return "cpu"
    return select_device()


class RAGPipeline:
    """Hybrid local retrieval with optional contextual indexing and reranking."""
    
    def __init__(self, config: dict):
        self._queries = QueryLifecycle()
        config = dict(config)
        reranker_type = str(config.get("reranker_type", "auto")).lower()
        if reranker_type == "llm":
            raise ValueError("LLM reranking is not implemented; choose cross-encoder, fastembed, auto or disabled.")
        if reranker_type not in {"auto", "cross-encoder", "fastembed", "openrouter", "disabled", "none", "off"}:
            raise ValueError("Unknown reranker type; choose openrouter, cross-encoder, fastembed, auto or disabled. Set model names with reranker_model.")
        for key in ("top_k", "candidate_k", "rerank_top_k"):
            if key in config and (type(config[key]) is not int or config[key] <= 0):
                raise ValueError(f"{key} must be a positive integer")
        self.backend_type = config.get("backend", os.environ.get("RAG_MCP_BACKEND", "lancedb")).lower()
        if self.backend_type not in {"lancedb", "qdrant"}:
            raise ValueError(f"Unknown retrieval backend: {self.backend_type}. Choose lancedb or qdrant.")
        config['backend'] = self.backend_type
        if config.pop('_staged_index', False):
            self._initialize(config)
        else:
            open_or_build(config, self._initialize)

    def _initialize(self, config):
        self.embedding_fn = self.vector_db = None
        self._owned_contextualizer = None
        try:
            return self._initialize_resources(config)
        except BaseException:
            try:
                self._release_resources()
            except Exception as error:
                print(f"[RAG V2] Startup cleanup failed: {type(error).__name__}", file=sys.stderr)
            raise

    def _initialize_resources(self, config):
        self.config = config
        self.device = device_for_config(config)
        print(f"[RAG V2] Using compute device: {self.device}")

        self.contextualizer = self.config.get("contextualizer")
        if self.config.get("use_contextual", False) and self.contextualizer is None:
            self.contextualizer = AnthropicContextualizer(
                model=str(self.config.get("contextual_model", "claude-haiku-4-5")),
                max_tokens=int(self.config.get("contextual_max_tokens", 128)),
                timeout=float(self.config.get("contextual_timeout", 30)),
            )
            self._owned_contextualizer = self.contextualizer

        # Embeddings come from the user's `rag setup` choice (or RAG_MCP_* env).
        # None means exact-word (BM25) search only.
        embed_provider = str(self.config.get("embed_provider") or "none").lower()
        self.embedding_fn = build_embedder(self.config, device=self.device)
        if self.embedding_fn is None:
            print("[RAG V2] No embedding model configured: exact-word (BM25) search only. Run `rag setup` to add meaning-based search.")
        else:
            print(f"[RAG V2] Using {embed_provider} embeddings with model: {self.embedding_fn.model_name}")

        # Determine vector database backend (LanceDB by default, or Qdrant)
        print(f"[RAG V2] Using backend: {self.backend_type}")

        # LanceDB infers its vector schema from document batches or stored data.
        # Only Qdrant needs dimensions before creating its collection.
        vector_size = (probe_dimensions(self.embedding_fn)
                       if self.backend_type == "qdrant" and self.embedding_fn is not None else 0)

        # Create unique collection name from persist_dir to avoid conflicts
        persist_dir_name = os.path.basename(self.config.get("persist_dir"))
        collection_name = f"rag_v2_{persist_dir_name}" if persist_dir_name != "rag_db_v2" else "rag_v2_default"

        if self.backend_type == "lancedb":
            lance_path = os.path.join(self.config.get("persist_dir"), "lancedb_storage")
            self.vector_db = LanceDBBackend(
                table_name=collection_name,
                embedding_fn=self.embedding_fn,
                vector_size=vector_size,
                distance=self.config.get("distance_metric", "cosine"),
                persist_path=lance_path,
                keyword_stemming=bool(self.config.get("keyword_stemming")),
            )
            self.bm25_index = None
        else:
            if self.embedding_fn is None:
                raise ValueError("The Qdrant backend needs an embedding model. Run `rag setup` or use the LanceDB backend.")
            from .qdrant_backend import QdrantVectorDB

            qdrant_path = os.path.join(self.config.get("persist_dir"), "qdrant_storage")
            self.vector_db = QdrantVectorDB(
                collection_name=collection_name,
                embedding_fn=self.embedding_fn,
                vector_size=vector_size,
                distance=self.config.get("distance_metric", "cosine"),
                persist_path=qdrant_path
            )
            # Keep BM25 (still valuable for lexical search)
            self.bm25_index = BM25Index(
                k1=self.config.get("bm25_k1", 1.5),
                b=self.config.get("bm25_b", 0.75)
            )

        reranking.initialize_reranker(self)
        self._load_or_create_database()
        return self

    _extract_text_from_pdf = parsing._extract_text_from_pdf
    _extract_text_with_unstructured = parsing._extract_text_with_unstructured
    _extract_content = parsing._extract_content
    _extract_text_from_notebook = parsing._extract_text_from_notebook
    _extract_text_from_json = parsing._extract_text_from_json

    _locate_chunk = ingestion.locate_chunk
    _add_context_to_chunk = ingestion.add_chunk_context
    _load_or_create_database = ingestion.load_or_create_database
    _index_documents = ingestion.index_documents
    _refresh_documents = ingestion.refresh_documents
    _save_database = ingestion.save_documents
    _load_existing_database = ingestion.load_existing_database

    _rrf_fusion = reranking.fuse_rankings
    _crossencoder_rerank = reranking.rerank_documents

    def search(self, query: str) -> list[dict]:
        with self._queries.query():
            return self._search(query)

    def close(self):
        """Drain running searches before releasing owned storage and model clients."""
        self._queries.close(self._release_resources)

    def close_if_idle(self):
        """Retire an idle pipeline without waiting for active searches."""
        return self._queries.close_if_idle(self._release_resources)

    def _release_resources(self):
        try:
            if self.backend_type == 'qdrant' and self.vector_db is not None:
                self.vector_db.client.close()
        finally:
            try:
                close_embedder = getattr(self.embedding_fn, 'close', None)
                if close_embedder is not None:
                    close_embedder()
            finally:
                contextualizer = getattr(self, '_owned_contextualizer', None)
                if contextualizer is not None:
                    contextualizer.close()
        retired_model = any(getattr(self, name, None) is not None
                            for name in ('reranker', 'reranker_model'))
        for name in ('reranker', 'reranker_model', 'reranker_tokenizer',
                     'embedding_fn', 'vector_db', 'bm25_index'):
            setattr(self, name, None)
        if retired_model:
            # Model wrappers can own cycles that keep GPU tensors alive after close.
            gc.collect()

    def _search(self, query: str) -> list[dict]:
        """Return ranked passages from the configured local retrieval pipeline."""
        try:
            top_k = self.config.get("top_k", 50)
            candidate_k = self.config.get("candidate_k", 50)
            rerank_top_k = self.config.get("rerank_top_k", 5)
            
            print(f"[RAG V2] Searching (backend: {self.backend_type})")
            dense_attributes = {'backend': self.backend_type,
                                'distance_metric': self.config.get('distance_metric', 'cosine')}
            
            if self.backend_type == "lancedb":
                vector_results = []
                if self.embedding_fn is not None:
                    print("[RAG V2] Step 3: LanceDB Vector search...")
                    with tracing.span('retrieval.dense', **dense_attributes):
                        vector_results_raw = self.vector_db.search_vector(query, top_k=top_k)
                        tracing.passages('candidates', vector_results_raw)
                    vector_results = [(doc, doc.get("score", 0)) for doc in vector_results_raw]
                else:
                    print("[RAG V2] Step 3: skipped (no embedding model; exact-word search only)")
                    with tracing.span('retrieval.dense', skipped_reason='embedding_disabled', **dense_attributes):
                        pass
                print("[RAG V2] Step 4: LanceDB Tantivy FTS search...")
                with tracing.span('retrieval.lexical'):
                    bm25_results_raw = self.vector_db.search_fts(query, top_k=top_k)
                    tracing.passages('candidates', bm25_results_raw)
                bm25_results = [(doc, doc.get("score", 0)) for doc in bm25_results_raw]
            else:
                print("[RAG V2] Step 3: Vector search...")
                with tracing.span('retrieval.dense', **dense_attributes):
                    vector_results_qdrant = self.vector_db.search(query, top_k=top_k)
                    tracing.passages('candidates', vector_results_qdrant)
                # Convert to tuple format for RRF
                vector_results = [(doc, doc.get("score", 0)) for doc in vector_results_qdrant]
                print("[RAG V2] Step 4: BM25 search...")
                with tracing.span('retrieval.lexical'):
                    terms = prose_keyword_query(query) if self.config.get("keyword_stemming") else query
                    bm25_results = self.bm25_index.search(terms, k=top_k)
                    tracing.passages('candidates', [dict(doc, score=score) for doc, score in bm25_results])
            reranker_type = str(self.config.get("reranker_type", "auto")).lower()
            rerank = reranker_type not in {"disabled", "none", "off"} and (
                self.reranker_type == "qwen3" or getattr(self, "reranker", None) is not None
            )
            print("[RAG V2] Step 5: RRF fusion...")
            with tracing.span('retrieval.rrf', candidate_limit=candidate_k, score_kind='rrf'):
                floor = cosine_floor(self.config.get('embed_provider'),
                                     getattr(self.embedding_fn, 'model_name', None),
                                     dense_attributes['distance_metric'])
                if floor is not None:
                    original_count = len(vector_results)
                    vector_results = [(doc, score) for doc, score in vector_results if score >= floor]
                    tracing.annotate(dense_cosine_floor=floor,
                                     dense_rejected_count=original_count - len(vector_results))

                def record_fusion_scores(ranked):
                    tracing.passages('candidates', [dict(doc, score=score) for doc, score in ranked[:candidate_k]])

                fused_docs = self._rrf_fusion(vector_results, bm25_results,
                                              k=self.config.get("rrf_k", 60),
                                              on_ranked=record_fusion_scores)
                if self.config.get("balanced_candidates"):
                    channels = [vector_results, bm25_results]
                    limit = candidate_k
                    if not rerank:
                        # Balance the visible window. Leave room for the fusion winner
                        # even when it is below both channels' individual cutoffs.
                        limit = min(candidate_k, rerank_top_k)
                        share = (limit - 1) // 2
                        channels = [channel[:share] for channel in channels]
                    fused_docs = reranking.balanced_candidates(fused_docs, channels, limit)
                fused_docs = fused_docs[:candidate_k]
            
            if not fused_docs:
                return []
            if not rerank:
                final_docs = fused_docs[:rerank_top_k]
            else:
                print(f"[RAG Core] Reranking {len(fused_docs)} fused candidates...")
                with tracing.span('selection.rerank', final_limit=rerank_top_k):
                    final_docs = self._crossencoder_rerank(fused_docs, query, k=rerank_top_k)
            tracing.annotate(score_kind='retained_source')
            tracing.passages('selected', final_docs)
            sys.stderr.write(f"[RAG V2] Returning {len(final_docs)} unique results\n")
            return final_docs
            
        except Exception as e:
            print(f"[RAG V2] Search error: {type(e).__name__}", file=sys.stderr)
            raise


# Existing CLI, MCP callers and serialized class references use this name.
RAGPipelineV2 = RAGPipeline
