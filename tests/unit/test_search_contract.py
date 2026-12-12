"""Offline characterization of the retrieval engine's returned passages."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag.core import RAGPipelineV2
from rag.query_lifecycle import QueryLifecycle


@pytest.fixture
def pipeline():
    pipeline = RAGPipelineV2.__new__(RAGPipelineV2)
    pipeline._queries = QueryLifecycle()
    pipeline.config = {"top_k": 7, "rerank_top_k": 2, "reranker_type": "disabled"}
    pipeline.backend_type = "lancedb"
    pipeline.embedding_fn = None
    pipeline.reranker_type = "cross-encoder"
    pipeline.reranker = None
    pipeline.vector_db = SimpleNamespace(
        search_vector=Mock(return_value=[]), search_fts=Mock(return_value=[])
    )
    return pipeline


def test_search_preserves_duplicate_content_source_identity_and_limit(pipeline, capsys):
    documents = [
        {"id": f"source-{i}", "original_content": "متن یکسان", "content": "context",
         "file_path": f"/{i}.md", "location": f"L{i + 1}"}
        for i in range(3)
    ]
    pipeline.vector_db.search_fts.return_value = documents

    result = pipeline.search("متن")

    assert result == documents[:2]
    assert result[0] is documents[0] and result[1] is documents[1]
    pipeline.vector_db.search_vector.assert_not_called()
    pipeline.vector_db.search_fts.assert_called_once_with("متن", top_k=7)
    assert capsys.readouterr().err == "[RAG V2] Returning 2 unique results\n"


def test_search_uses_both_configured_retrieval_branches(pipeline):
    dense = {"id": "dense", "content": "Dense evidence"}
    lexical = {"id": "lexical", "content": "Keyword evidence"}
    pipeline.embedding_fn = object()
    pipeline.vector_db.search_vector.return_value = [dense]
    pipeline.vector_db.search_fts.return_value = [lexical]

    assert pipeline.search("evidence") == [dense, lexical]
    pipeline.vector_db.search_vector.assert_called_once_with("evidence", top_k=7)
    pipeline.vector_db.search_fts.assert_called_once_with("evidence", top_k=7)


def test_search_empty_result_contract(pipeline):
    assert pipeline.search("missing") == []


@pytest.mark.parametrize("branch", ["search_fts", "search_vector"])
def test_search_dependency_error_contract(pipeline, branch):
    pipeline.embedding_fn = object()
    getattr(pipeline.vector_db, branch).side_effect = RuntimeError("storage unavailable")
    with pytest.raises(RuntimeError, match="storage unavailable"):
        pipeline.search("evidence")


@pytest.mark.parametrize('backend', ['lancedb', 'qdrant'])
@pytest.mark.parametrize('provider', ['fastembed', 'FastEmbed'])
def test_weak_vector_neighbors_do_not_reach_fusion_or_fill_result_limit(pipeline, backend, provider):
    from rag.relevance import BGE_SMALL_EN_COSINE_FLOOR

    floor = BGE_SMALL_EN_COSINE_FLOOR
    strong = {'id': 'semantic', 'score': floor}
    weak = {'id': 'weak', 'score': floor - .01}
    exact = {'id': 'weak', 'score': 7.5}
    pipeline.config.update(embed_provider=provider, balanced_candidates=True)
    pipeline.embedding_fn = SimpleNamespace(model_name='BAAI/bge-small-en-v1.5')
    pipeline.backend_type = backend
    if backend == 'qdrant':
        dense_search = pipeline.vector_db.search = Mock()
        lexical_search = Mock(return_value=[])
        pipeline.bm25_index = SimpleNamespace(search=lexical_search)
    else:
        dense_search = pipeline.vector_db.search_vector
        lexical_search = pipeline.vector_db.search_fts

    dense_search.return_value = [weak]
    assert pipeline.search("xyzzy quuxblort") == []
    dense_search.return_value = [strong, weak]
    assert pipeline.search("paraphrase") == [strong]
    lexical_search.return_value = [exact] if backend == 'lancedb' else [(exact, .1)]
    assert pipeline.search("exact") == [strong, exact]


@pytest.mark.parametrize(('provider', 'model', 'metric'), [
    ('fastembed', 'other-model', 'cosine'),
    ('openai_compatible', 'BAAI/bge-small-en-v1.5', 'cosine'),
    ('fastembed', 'BAAI/bge-small-en-v1.5', 'euclidean'),
    ('fastembed', 'BAAI/bge-small-en-v1.5', 'dot'),
])
def test_uncalibrated_dense_score_is_preserved(pipeline, provider, model, metric):
    row = {'id': 'uncalibrated', 'score': -.1}
    pipeline.embedding_fn = SimpleNamespace(model_name=model)
    pipeline.config.update(embed_provider=provider, distance_metric=metric)
    pipeline.vector_db.search_vector.return_value = [row]
    assert pipeline.search("paraphrase") == [row]


def test_qdrant_prose_keywords_require_more_than_a_function_word(pipeline):
    from rag.bm25 import BM25Index

    pipeline.backend_type = "qdrant"
    pipeline.config["keyword_stemming"] = True
    pipeline.vector_db.search = Mock(return_value=[])
    pipeline.bm25_index = BM25Index()
    row = {"id": "1", "content": "Suitcases arrive on the airport carousel."}
    pipeline.bm25_index.add_document(row)

    assert pipeline.search("museum opening hours on Sundays") == []
    assert pipeline.search("lost luggage at the airport") == [row]
    assert pipeline.search("on") == [row]
    pipeline.config["keyword_stemming"] = False
    assert pipeline.search("museum opening hours on Sundays") == [row]


@pytest.mark.parametrize('limit', [1, 2, 3, 5])
def test_unreranked_window_keeps_consensus_and_independent_matches(pipeline, limit):
    consensus = [{'id': i} for i in range(6)]
    semantic, literal = {'id': 'paraphrase'}, {'id': 'identifier'}
    pipeline.config.update(balanced_candidates=True, candidate_k=12, rerank_top_k=limit)
    pipeline.embedding_fn = object()
    pipeline.vector_db.search_vector.return_value = [semantic, *consensus]
    pipeline.vector_db.search_fts.return_value = [literal, *consensus]
    hits = pipeline.search('question')
    assert hits[0] == consensus[0]
    assert len(hits) == limit
    if limit >= 3:
        assert hits[-2:] == [semantic, literal]
    pipeline.config['balanced_candidates'] = False
    assert pipeline.search('question') == consensus[:limit]


def test_active_reranker_still_sees_full_candidate_pool(pipeline):
    pipeline.config.update(balanced_candidates=True, candidate_k=6, reranker_type='fastembed')
    pipeline.reranker = Mock()
    pipeline.reranker.predict.return_value = range(6)
    docs = [{'id': i, 'content': str(i)} for i in range(7)]
    pipeline.vector_db.search_fts.return_value = docs
    assert pipeline.search('question') == [docs[5], docs[4]]
    assert len(pipeline.reranker.predict.call_args.args[0]) == 6


def test_only_weak_semantic_clusters_in_larger_scopes_are_screened(pipeline):
    pipeline.config.update(embed_provider='fastembed', top_k=10)
    pipeline.embedding_fn = SimpleNamespace(model_name='BAAI/bge-small-en-v1.5')
    docs = [{'id': i, 'score': .59} for i in range(10)]
    pipeline.vector_db.search_vector.return_value = docs
    assert pipeline.search('unrelated topic') == []

    pipeline.vector_db.search_vector.return_value = docs[:2]
    assert pipeline.search('small scope') == docs[:2]
    pipeline.vector_db.search_vector.return_value = docs
    pipeline.vector_db.search_fts.return_value = [docs[0]]
    assert pipeline.search('literal term')[0] == docs[0]
    pipeline.vector_db.search_fts.return_value = []
    docs[0]['score'] = .68
    assert pipeline.search('strong paraphrase')[0] == docs[0]
    docs[0]['score'] = .60
    for doc in docs[2:]:
        doc['score'] = .48
    assert pipeline.search('distinct paraphrase') == docs[:2]
