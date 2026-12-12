import json

import pytest

from rag.evaluation_runs import EvaluationRunStore
from rag.run_results import RunResultStore
from rag.trec import export_run, import_collection
from rag.workspaces import WorkspaceConflict, WorkspaceStore


@pytest.fixture
def collection(monkeypatch, tmp_path):
    monkeypatch.setenv('RAG_MCP_WORKSPACE_DIR', str(tmp_path / 'workspaces'))
    monkeypatch.setenv('RAG_MCP_TRACE_DIR', str(tmp_path / 'traces'))
    corpus = tmp_path / 'docs.jsonl'
    corpus.write_text('{"id":"a","contents":"alpha"}\n{"id":"b","contents":"beta"}\n')
    topics = tmp_path / 'topics.tsv'
    topics.write_text('q\tWhich letters?\n')
    return corpus, topics


@pytest.mark.parametrize('bad_input', ['too_many_documents', 'too_many_questions', 'duplicate', 'invalid_id'])
def test_invalid_collection_leaves_no_workspace(collection, bad_input):
    corpus, topics = collection
    if bad_input == 'too_many_documents':
        corpus.write_text(''.join(json.dumps({'id': str(i), 'contents': 'text'}) + '\n' for i in range(501)))
    elif bad_input == 'too_many_questions':
        topics.write_text(''.join(f'{i}\tquery\n' for i in range(201)))
    elif bad_input == 'duplicate':
        topics.write_text('q\tfirst\nq\tsecond\n')
    else:
        topics.write_text('bad id\tquery\n')
    with pytest.raises(ValueError):
        import_collection('demo', corpus, topics)
    assert WorkspaceStore().list_workspaces() == []


def test_import_never_replaces_existing_workspace(collection):
    saved = import_collection('demo', *collection)
    collection[0].write_text('{"id":"other","contents":"replacement"}\n')
    with pytest.raises(WorkspaceConflict):
        import_collection('demo', *collection)
    assert WorkspaceStore().get('demo')['revision'] == saved['workspace_revision']


def test_document_export_preserves_first_rank_and_rejects_mismatched_results(collection):
    revisions = import_collection('demo', *collection)
    batch_id, run_id = 'a' * 32, 'b' * 32
    EvaluationRunStore().save({
        **revisions, 'schema_version': 1, 'batch_id': batch_id, 'status': 'success',
        'started_unix': 1, 'finished_unix': 2, 'error': None, 'configuration_revision': 'c' * 64,
        'source_ids': ['a', 'b'], 'questions': [{'id': 'q', 'question': 'Which letters?'}],
        'rows': [{'question_id': 'q', 'run_id': run_id, 'status': 'success',
                  'passage_count': 3, 'source_count': 2, 'duration_ms': 4, 'error': None}],
    })
    result = {**revisions, 'schema_version': 1, 'run_id': run_id, 'status': 'success',
              'configuration_revision': 'c' * 64, 'retrieved_passages': [
                  {'rank': rank, 'source_id': source} for rank, source in enumerate(['b', 'b', 'a'], 1)]}
    RunResultStore().save(result)
    assert export_run('demo', batch_id)['run'] == 'q Q0 b 1 1 rag-mcp\nq Q0 a 2 0.5 rag-mcp\n'
    RunResultStore().save({**result, 'workspace_revision': 'different'})
    with pytest.raises(ValueError, match='inconsistent'):
        export_run('demo', batch_id)
