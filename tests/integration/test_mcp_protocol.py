"""Public stdio behavior on both sides of the 2026 request lifecycle change."""
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Event, Thread
import time

from filelock import FileLock
import pytest

from rag.evaluation_runs import EvaluationRunStore
from rag.evaluation_sets import EvaluationSetStore
from rag.workspaces import WorkspaceStore


VERSION = '2026-07-28'
VERSION_KEY = 'io.modelcontextprotocol/protocolVersion'
CAPS_KEY = 'io.modelcontextprotocol/clientCapabilities'
IDENTITY_KEY = 'io.modelcontextprotocol/serverInfo'
MCP = [sys.executable, '-m', 'rag.cli', 'mcp']


@pytest.fixture
def environ(tmp_path):
    return {
        'PATH': os.environ['PATH'], 'PYTHONPATH': str(Path(__file__).resolve().parents[2]),
        'HOME': str(tmp_path), 'XDG_STATE_HOME': str(tmp_path / 'state'),
        'RAG_MCP_CONFIG': str(tmp_path / 'config.json'), 'RAG_MCP_DATA_DIR': str(tmp_path / 'index'),
        'RAG_MCP_WORKSPACE_DIR': str(tmp_path / 'workspaces'), 'RAG_MCP_TRACE_DIR': str(tmp_path / 'traces'),
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'RAG_MCP_EMBED_PROVIDER': 'none', 'RAG_MCP_RERANKER_TYPE': 'off', 'RAG_MCP_CONTEXTUAL_RETRIEVAL': 'off',
    }


def request(request_id, method, **params):
    return {'jsonrpc': '2.0', 'id': request_id, 'method': method,
            'params': {'_meta': {VERSION_KEY: VERSION, CAPS_KEY: {}}, **params}}


def call(request_id, name, **arguments):
    return request(request_id, 'tools/call', name=name, arguments=arguments)


def exchange(environ, *messages):
    lines = [message if isinstance(message, str) else json.dumps(message) for message in messages]
    process = subprocess.run(MCP, input='\n'.join(lines) + '\n', text=True, capture_output=True, check=True,
                             cwd=environ['HOME'], env=environ, timeout=30)
    return [json.loads(line) for line in process.stdout.splitlines()]


def test_cli_answers_a_file_query_without_the_mcp_transport(environ, tmp_path):
    source = tmp_path / 'schedule.md'
    source.write_text('Cedar Lantern opens Friday.')
    environ['RAG_MCP_ANSWER_PROVIDER'] = 'off'
    run = subprocess.run(
        [sys.executable, '-c',
         'import sys; sys.modules["rag.server"] = None; from rag.cli import main; sys.exit(main())',
         'query', 'Cedar Lantern', '--path', str(source), '--format', 'json'],
        cwd=tmp_path, env=environ, text=True, capture_output=True, timeout=30, check=True,
    )
    answer = json.loads(run.stdout)['result']
    assert source.name in answer and 'Cedar Lantern opens Friday.' in answer


def test_modern_client_calls_tools_before_discovery(environ):
    replies = {reply['id']: reply['result'] for reply in exchange(
        environ, call(1, 'get_workspaces'), request(2, 'server/discover'), request(3, 'tools/list'))}
    assert json.loads(replies[1]['content'][0]['text'])['workspaces'] == []
    assert replies[2]['capabilities'] == {'tools': {}}
    assert {VERSION, '2025-06-18'} <= set(replies[2]['supportedVersions'])
    assert 'query_knowledge_base' in {tool['name'] for tool in replies[3]['tools']}
    for result in replies.values():
        assert result['resultType'] == 'complete'
        assert result['_meta'][IDENTITY_KEY]['name'] == 'rag-mcp'
        assert result['_meta'][IDENTITY_KEY]['version']
    for result in (replies[2], replies[3]):
        assert result['cacheScope'] == 'public' and result['ttlMs'] >= 0


@pytest.mark.parametrize('revision', ['2025-06-18', '2025-11-25'])
def test_legacy_client_negotiates_its_revision_then_calls_a_tool(environ, revision):
    initialized, tool = exchange(
        environ, {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': revision}},
        {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
        {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call', 'params': {'name': 'get_workspaces'}})
    assert initialized['result']['protocolVersion'] == revision
    assert 'resultType' not in tool['result']
    assert json.loads(tool['result']['content'][0]['text'])['workspaces'] == []


def test_version_errors_and_missing_metadata_do_not_select_the_next_requests_protocol(environ):
    unknown = '2099-01-01'
    replies = {reply['id']: reply for reply in exchange(
        environ, request(1, 'server/discover', _meta={VERSION_KEY: unknown, CAPS_KEY: {}}),
        request(2, 'tools/list', _meta={CAPS_KEY: {}}), request(3, 'ping', _meta={VERSION_KEY: VERSION}),
        {'jsonrpc': '2.0', 'id': 4, 'method': 'initialize', 'params': {'protocolVersion': '2025-03-26'}},
        request(5, 'ping', _meta={VERSION_KEY: VERSION, CAPS_KEY: []}), request(6, 'ping'),
        {'jsonrpc': '2.0', 'id': 7, 'method': 'ping'}, call(8, 'missing_tool'), request(9, 'missing/method'),
        request(10, 'server/discover', _meta=None), request(11, 'tools/list', _meta=[]))}
    assert replies[1]['error']['code'] == -32022
    data = replies[1]['error']['data']
    assert data['requested'] == unknown and VERSION in data['supported'] and unknown not in data['supported']
    assert '2025-03-26' not in data['supported']
    assert all(replies[i]['error']['code'] == -32602 for i in (2, 3, 5, 10, 11))
    assert replies[4]['result']['protocolVersion'] == '2025-06-18'
    assert replies[6]['error']['code'] == -32601
    assert replies[7]['result'] == {}
    assert replies[8]['error']['code'] == -32602 and replies[9]['error']['code'] == -32601


def test_invalid_tool_input_is_visible_to_the_model_and_malformed_call_is_a_protocol_error(environ):
    replies = {reply['id']: reply for reply in exchange(
        environ, call('tool', 'set_rag_settings', top='bad'), request('protocol', 'tools/call', name=[], arguments={}))}
    result = replies['tool']['result']
    assert result['isError'] and result['resultType'] == 'complete'
    assert result['_meta'][IDENTITY_KEY]['name'] == 'rag-mcp'
    assert 'arguments.top' in result['content'][0]['text']
    assert replies['protocol']['error']['code'] == -32602
    assert not Path(environ['RAG_MCP_CONFIG']).exists()


def test_invalid_wire_messages_and_stray_cancellations_leave_transport_usable(environ):
    replies = exchange(environ, '{broken', [], {'id': 1}, request([], 'ping'),
                       {'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': []}},
                       {'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': 'unknown'}},
                       request('host-\ud800', 'server/discover'), request('alive', 'server/discover'))
    assert [reply['error']['code'] for reply in replies[:-2]] == [-32700, -32600, -32600, -32600]
    assert replies[-2]['id'] == 'host-\ud800'
    assert replies[-1]['id'] == 'alive' and replies[-1]['result']['resultType'] == 'complete'


def test_cancel_active_evaluation_and_queued_settings_write_over_stdio(environ):
    workspaces = WorkspaceStore(Path(environ['RAG_MCP_WORKSPACE_DIR']))
    workspaces.replace('book', 'Book', [{'id': 'fact', 'name': 'note.txt', 'sourceType': 'text', 'content': 'The Cedar Lantern meeting takes place on Friday.'}])
    EvaluationSetStore(workspaces).replace('book', [{'id': 'one', 'question': 'When?'}], expected_revision=None)
    batches = EvaluationRunStore(workspaces)
    process = subprocess.Popen(MCP, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                               cwd=environ['HOME'], env=environ)
    replies = Queue()

    def read():
        for line in process.stdout:
            replies.put(json.loads(line))

    reader = Thread(target=read, daemon=True)
    reader.start()

    def send(message):
        process.stdin.write(json.dumps(message) + '\n')
        process.stdin.flush()

    def cancel(target):
        send({'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': target}})

    try:
        with FileLock(workspaces.root / '.execution.lock'):
            send(call('active', 'run_evaluation', workspace_id='book'))
            deadline = time.monotonic() + 20
            while not batches.list('book')['batches']:
                assert time.monotonic() < deadline, 'evaluation did not start'
                time.sleep(0.02)
            send(call('queued', 'set_rag_settings', top=33))
            send(request('discovery', 'server/discover'))
            assert replies.get(timeout=5)['id'] == 'discovery'
            cancel('queued')
            cancel('active')
            send(call('status', 'get_evaluation_runs', workspace_id='book'))
            reply = replies.get(timeout=10)
            assert reply['id'] == 'status'
            batch = json.loads(reply['result']['content'][0]['text'])['batches'][0]
            assert batch['status'] == 'cancelled'
        send(call('next', 'search_workspace', workspace_id='book', query='Cedar Lantern', include_content=True))
        reply = replies.get(timeout=30)
        assert reply['id'] == 'next' and not reply['result']['isError']
        passages = json.loads(reply['result']['content'][0]['text'])['passages']
        assert any(row['source_id'] == 'fact' and 'Friday' in row['content'] for row in passages)
        process.stdin.close()
        assert process.wait(timeout=5) == 0
        reader.join(timeout=5)
        assert replies.empty() and not Path(environ['RAG_MCP_CONFIG']).exists()
    finally:
        process.kill()
        process.wait(timeout=5)
        process.stdin.close()
        process.stdout.close()


def test_cancel_during_settings_commit_keeps_the_change_and_suppresses_the_reply(environ, monkeypatch, capsys):
    from rag import server, settings

    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    started, release = Event(), Event()
    update_settings = settings.update_settings

    def slow_commit(changes, environ=None, **kwargs):
        if environ is None:  # The final commit to the real configuration, after staging.
            started.set()
            assert release.wait(timeout=10)
        return update_settings(changes, environ, **kwargs)

    def host_input():
        yield json.dumps(call('write', 'set_rag_settings', top=33))
        try:
            assert started.wait(timeout=10)
            yield json.dumps({'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': 'write'}})
        finally:
            release.set()
        yield json.dumps(request('after', 'server/discover'))
        yield None

    messages = host_input()
    monkeypatch.setattr(settings, 'update_settings', slow_commit)
    monkeypatch.setattr(server, '_read_payload', lambda: next(messages))
    server.main()
    replies = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [reply['id'] for reply in replies] == ['after']
    assert settings.load_settings(environ)['top_k'] == '33'


def test_broken_snapshot_cannot_search_outside_selection(environ):
    store = WorkspaceStore(Path(environ['RAG_MCP_WORKSPACE_DIR']))
    store.replace('book', 'Book', [
        {'id': 'selected', 'name': 'selected.txt', 'sourceType': 'text', 'content': 'Calendar'},
        {'id': 'other', 'name': 'other.txt', 'sourceType': 'text', 'content': 'Private Cedar Lantern'},
    ])
    _, _, files = store.local_snapshot('book')
    next(Path(path) for path, item in files.items() if item['id'] == 'selected').unlink()
    reply, = exchange(environ, call(1, 'search_workspace', workspace_id='book', query='Cedar',
                                    source_ids=['selected'], include_content=True))
    assert 'Private Cedar Lantern' not in json.dumps(reply)
    assert json.loads(reply['result']['content'][0]['text'])['code'] == 'workspace_unavailable'


def test_pyserini_document_run_through_stdio(environ, tmp_path):
    corpus = tmp_path / 'corpus.jsonl'
    corpus.write_text('{"id":"D1","contents":"Cedar Lantern opens Friday."}\n'
                      '{"id":"D2","contents":"Telescope maintenance schedule."}\n')
    topics = tmp_path / 'topics.tsv'
    topics.write_text('q1\tCedar\nq2\ttelescope\nq3\tzebra\n')
    command = [sys.executable, '-m', 'rag.trec']
    imported = subprocess.run([*command, 'import', 'demo', str(corpus), str(topics)], env=environ,
                              cwd=tmp_path, check=True, capture_output=True, text=True, timeout=15)
    revisions = json.loads(imported.stdout)
    reply, = exchange(environ, call(1, 'run_evaluation', **revisions))
    batch = json.loads(reply['result']['content'][0]['text'])
    assert batch['status'] == 'success', batch
    batch_id = batch['batch_id']
    export = call(2, 'get_evaluation_runs', workspace_id='demo', batch_id=batch_id, format='trec')
    reply, = exchange(environ, export)
    result = json.loads(reply['result']['content'][0]['text'])
    assert result == {'batch_id': batch_id, 'run': 'q1 Q0 D1 1 1 rag-mcp\nq2 Q0 D2 1 1 rag-mcp\n',
                      'empty_queries': ['q3']}
    run = subprocess.run([*command, 'export', 'demo', batch_id], cwd=tmp_path, env=environ,
                         capture_output=True, text=True, check=True, timeout=15)
    assert run.stdout == result['run']
    if jar := os.environ.get('PYSERINI_EVAL_JAR'):
        (tmp_path / 'run.txt').write_text(run.stdout)
        (tmp_path / 'qrels.txt').write_text('q1 0 D1 1\nq2 0 D2 1\nq3 0 D1 1\n')
        score = subprocess.run(['java', '-cp', jar, 'trec_eval', '-c', '-m', 'ndcg_cut.10',
                                'qrels.txt', 'run.txt'], cwd=tmp_path, env=environ,
                               capture_output=True, text=True, check=True, timeout=30)
        assert score.stdout.split()[-3:] == ['ndcg_cut_10', 'all', '0.6667'], score
    results = Path(environ['RAG_MCP_TRACE_DIR']) / 'results'
    (results / (batch['rows'][0]['run_id'] + '.json')).unlink()
    reply, = exchange(environ, export)
    assert 'error' in json.loads(reply['result']['content'][0]['text'])
