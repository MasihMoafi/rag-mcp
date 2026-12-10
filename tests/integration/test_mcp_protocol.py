"""Public stdio behavior on both sides of the 2026 request lifecycle change."""
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Thread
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


def test_version_errors_and_missing_metadata_do_not_select_the_next_requests_protocol(environ):
    unknown = '2099-01-01'
    replies = {reply['id']: reply for reply in exchange(
        environ, request(1, 'server/discover', _meta={VERSION_KEY: unknown, CAPS_KEY: {}}),
        request(2, 'tools/list', _meta={CAPS_KEY: {}}), request(3, 'ping', _meta={VERSION_KEY: VERSION}),
        {'jsonrpc': '2.0', 'id': 4, 'method': 'initialize', 'params': {'protocolVersion': unknown}},
        request(5, 'ping', _meta={VERSION_KEY: VERSION, CAPS_KEY: []}), request(6, 'ping'),
        {'jsonrpc': '2.0', 'id': 7, 'method': 'ping'})}
    assert replies[1]['error']['code'] == -32022
    data = replies[1]['error']['data']
    assert data['requested'] == unknown and VERSION in data['supported'] and unknown not in data['supported']
    assert all(replies[i]['error']['code'] == -32602 for i in (2, 3, 5))
    assert replies[4]['result']['protocolVersion'] == '2025-06-18'
    assert replies[6]['result']['resultType'] == 'complete'
    assert replies[7]['result'] == {}


def test_invalid_wire_messages_and_stray_cancellations_leave_transport_usable(environ):
    replies = exchange(environ, '{broken', [], {'id': 1}, request([], 'ping'),
                       {'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': []}},
                       {'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': 'unknown'}},
                       request('alive', 'ping'))
    assert [reply['error']['code'] for reply in replies[:-1]] == [-32700, -32600, -32600, -32600]
    assert replies[-1]['id'] == 'alive' and replies[-1]['result']['resultType'] == 'complete'


def test_cancel_active_evaluation_and_queued_settings_write_over_stdio(environ):
    workspaces = WorkspaceStore(Path(environ['RAG_MCP_WORKSPACE_DIR']))
    workspaces.replace('book', 'Book', [{'id': 'fact', 'name': 'note.txt', 'sourceType': 'text', 'content': 'Friday.'}])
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
            send(request('ping', 'ping'))
            assert replies.get(timeout=5)['id'] == 'ping'
            cancel('queued')
            cancel('active')
            send(call('status', 'get_evaluation_runs', workspace_id='book'))
            reply = replies.get(timeout=10)
            assert reply['id'] == 'status'
            batch = json.loads(reply['result']['content'][0]['text'])['batches'][0]
            assert batch['status'] == 'cancelled'
        # A new search reaches normal scope validation after cancellation releases the worker.
        send(call('next', 'search_workspace', workspace_id='missing', query='When?'))
        reply = replies.get(timeout=30)
        assert reply['id'] == 'next' and reply['result']['isError']
        assert 'workspace' in reply['result']['content'][0]['text'].lower()
        process.stdin.close()
        assert process.wait(timeout=5) == 0
        reader.join(timeout=5)
        assert replies.empty() and not Path(environ['RAG_MCP_CONFIG']).exists()
    finally:
        process.kill()
        process.wait(timeout=5)
        process.stdin.close()
        process.stdout.close()
