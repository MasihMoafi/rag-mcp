"""The workspace evaluator should give the model the same evidence as a live question."""
import json
from pathlib import Path

import pytest

from rag import fetch, openrouter_pipeline as hosted
from rag.context_window import expand_passage_windows
from rag.evaluation_answers import EvaluationAnswerStore, check_answers
from rag.evaluation_runs import EvaluationRunStore, execute_evaluation
from rag.evaluation_sets import EvaluationSetStore
from rag.execution import execute_run
from rag.run_results import RunResultStore
from rag.workspaces import WorkspaceStore


@pytest.mark.parametrize('case', ['neighbor', 'whole', 'same_name', 'no_expansion'])
def test_answer_check_replays_the_live_request_after_a_workspace_edit(tmp_path, monkeypatch, case):
    for key, value in {
        'CONFIG': tmp_path / 'config.json', 'DATA_DIR': tmp_path / 'data',
        'TRACE_DIR': tmp_path / 'traces', 'WORKSPACE_DIR': tmp_path / 'workspaces',
        'ANSWER_PROVIDER': 'openrouter', 'CONTEXT_RADIUS': int(case == 'neighbor'),
        'WHOLE_DOCUMENT_CHARS': 1000 if case in ('whole', 'same_name') else 0,
    }.items():
        monkeypatch.setenv('RAG_MCP_' + key, str(value))
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-only')
    workspace = WorkspaceStore()
    results = RunResultStore(tmp_path / 'results')
    docs = [{'id': 'draft', 'name': 'terms.txt', 'sourceType': 'text',
             'content': 'Trial period.\nEnds Friday.'}]
    if case == 'same_name':
        docs.append({**docs[0], 'id': 'final', 'content': 'Trial period.\nEnds Monday.'})
    original = workspace.replace('book', 'Book', docs)
    question = 'When does the trial end? Include source references.'
    EvaluationSetStore(workspace).replace('book', [{'id': 'one', 'question': question}], expected_revision=None)
    paths = workspace.local_snapshot('book')[2]
    chunks, hits = [], []
    for path, doc in sorted(paths.items(), key=lambda pair: pair[1]['id']):
        for number, line in enumerate(doc['content'].splitlines(), 1):
            start = doc['content'].index(line)
            chunks.append({'file_path': str(path), 'content': line, 'id': f"{doc['id']}-{number}",
                           'start_offset': start, 'end_offset': start + len(line), 'location': f'L{number}'})
            if number == 1 or case == 'whole':
                hits.append(chunks[-1])
    monkeypatch.setattr(fetch, 'fetchExternalKnowledge', lambda **kwargs: hits)
    monkeypatch.setattr(fetch, 'expand_answer_context', lambda rows, files, scope, radius, whole:
                        expand_passage_windows(rows, chunks, lambda path: Path(path).read_text(),
                                               radius, set(map(str, paths)), whole))
    requests, judged = [], []

    def respond(endpoint, payload, **kwargs):
        requests.append(payload['messages'][1]['content'])
        content = hosted.ABSTENTION
        if 'Ends Friday.' in requests[-1]:
            content = json.dumps({'claims': [{'text': 'Friday.', 'support': [
                {'passage': 1, 'anchor': 'Ends Friday.'}]}], 'partial': False})
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': content}}]}

    def judge(question, reply, passages):
        judged.append((reply, passages[0]['source_id']))
        return {'claims': [{'claim': 'Friday.', 'supported': True}], 'relevance': 'full'}

    monkeypatch.setattr(hosted, '_post', respond)
    live = execute_run(question, workspace_id='book', client='mcp', workspace_store=workspace, result_store=results)
    assert live['status'] == 'success' and len(requests) == 1
    batch = execute_evaluation('book', store=EvaluationRunStore(workspace), result_store=results)
    assert batch['status'] == 'success' and len(requests) == 1
    row = batch['rows'][0]
    assert row['passage_count'] == len(hits)
    saved = results.read(row['run_id'])
    assert [p['content'] for p in saved['evidence']] == [p['content'] for p in hits]
    assert str(tmp_path) not in json.dumps(saved.get('answer_evidence'))
    workspace.replace('book', 'Book', [{**docs[0], 'content': 'Now ends Tuesday.'}],
                      expected_revision=original['revision'])
    checked = check_answers('book', batch['batch_id'], store=EvaluationAnswerStore(workspace, results),
                            judge=judge)
    assert checked['status'] == 'success'
    assert requests == [requests[0], requests[0]]
    assert ('Ends Friday.' in requests[0]) == (case != 'no_expansion')
    assert ('Ends Monday.' in requests[0]) == (case == 'same_name')
    assert requests[0].count('<passage ') == len(docs)
    if case == 'no_expansion':
        assert not judged and checked['items'][0]['abstained']
    else:
        assert judged == [('Friday. [1]', 'draft')]
        assert live['answer'].startswith('Friday. [1]\n\nSources:\nterms.txt:')
