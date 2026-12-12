"""Inspect requests on the wire without a live provider or account."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

from rag import openrouter_pipeline as hosted
from rag.embeddings import OpenAICompatibleWrapper


def test_provider_requests_omit_optional_project_metadata(monkeypatch):
    received = {}
    payloads = {}
    replies = {
        '/embeddings': {'data': [{'index': 0, 'object': 'embedding', 'embedding': [0.6, 0.8]}],
                        'model': 'test', 'object': 'list', 'usage': {'prompt_tokens': 1, 'total_tokens': 1}},
        '/rerank': {'results': [{'index': 1, 'relevance_score': 0.2},
                                {'index': 0, 'relevance_score': 0.9}]},
        '/chat/completions': {'choices': [{'finish_reason': 'stop', 'message': {'content': 'Friday.'}}]},
    }

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            payloads[self.path] = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            received[self.path] = self.headers
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(replies[self.path]).encode())

    monkeypatch.setenv('NO_PROXY', '127.0.0.1')
    monkeypatch.setenv('no_proxy', '127.0.0.1')
    with HTTPServer(('127.0.0.1', 0), Provider) as server:
        url = f'http://127.0.0.1:{server.server_port}'
        monkeypatch.setattr(hosted, 'OPENROUTER_BASE_URL', url)
        client = OpenAICompatibleWrapper('test', api_key='fixture', base_url=url)
        config = {'openrouter_api_key': 'fixture'}
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            client.embed_documents(['Friday'])
            pairs = [['When?', text] for text in ('Friday', 'Friday.', 'Friday')]
            assert hosted.OpenRouterReranker(config).predict(pairs) == [0.9, 0.2, 0.9]
            assert payloads['/rerank']['documents'] == ['Friday', 'Friday.']
            assert payloads['/rerank']['top_n'] == 2
            assert hosted.synthesize_answer('When?', [{'content': 'Friday'}], config) == 'Friday.'
        finally:
            server.shutdown()
            worker.join()
            client.close()

    assert received.keys() == replies.keys()
    for headers in received.values():
        assert headers['Authorization'] == 'Bearer fixture'
        assert headers.get_content_type() == 'application/json'
        assert not {'http-referer', 'x-title', 'x-openrouter-title'} & {k.lower() for k in headers}
