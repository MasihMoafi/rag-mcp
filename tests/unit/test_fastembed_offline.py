import io
import os
import sys
import types

import pytest

from rag import embeddings, settings


@pytest.fixture(autouse=True)
def isolated_proxy_environment(monkeypatch):
    for name in ('http_proxy', 'https_proxy', 'all_proxy', 'no_proxy',
                 'hf_hub_offline', 'transformers_offline'):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)


@pytest.mark.parametrize('flag', ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'])
@pytest.mark.parametrize('offline', [True, False])
def test_fastembed_respects_explicit_offline_setting(monkeypatch, flag, offline):
    for name in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        monkeypatch.delenv(name, raising=False)
    if offline:
        monkeypatch.setenv(flag, '1')
    seen = []
    monkeypatch.setitem(sys.modules, 'fastembed', types.SimpleNamespace(
        TextEmbedding=lambda **kwargs: seen.append((dict(kwargs), __import__('os').environ.get(flag)))))
    embeddings.FastEmbedWrapper('fixture')
    assert seen[0][0].get('local_files_only', False) is offline
    assert seen[0][1] == ('1' if offline else None)


def test_fastembed_reranker_respects_offline(monkeypatch):
    seen = []
    monkeypatch.setenv('TRANSFORMERS_OFFLINE', '1')
    module = types.ModuleType('fastembed.rerank.cross_encoder')
    module.TextCrossEncoder = lambda **kwargs: seen.append(kwargs)
    monkeypatch.setitem(sys.modules, 'fastembed.rerank.cross_encoder', module)
    embeddings.FastEmbedReranker('fixture')
    assert seen[0]['local_files_only'] is True


def test_http_proxy_and_exclusions_reach_downloader(monkeypatch):
    proxy = 'https://proxy.example:8443'
    exclusions = 'localhost,127.0.0.1'
    monkeypatch.setenv('ALL_PROXY', proxy)
    monkeypatch.setenv('no_proxy', exclusions)

    def downloader(**kwargs):
        assert kwargs['local_files_only'] is False
        assert os.environ['ALL_PROXY'] == proxy
        assert os.environ['no_proxy'] == exclusions

    monkeypatch.setitem(sys.modules, 'fastembed', types.SimpleNamespace(TextEmbedding=downloader))
    embeddings.FastEmbedWrapper('fixture')


def test_setup_explains_unsupported_proxy_without_network_or_credentials(monkeypatch, tmp_path):
    proxy = 'socks4://private-user:private-password@proxy.invalid:1080'
    monkeypatch.setenv('https_proxy', proxy)
    attempted = []

    def missing_model(**kwargs):
        attempted.append(kwargs['local_files_only'])
        raise ValueError('not in cache')

    monkeypatch.setitem(sys.modules, 'fastembed', types.SimpleNamespace(TextEmbedding=missing_model))
    config = tmp_path / 'config.json'
    stderr = io.StringIO()
    code = settings.finish_setup(
        {'embed_provider': 'fastembed', 'embed_model': 'fixture'}, stdout=io.StringIO(), stderr=stderr,
        environ={'RAG_MCP_CONFIG': str(config)},
        verify=lambda values: embeddings.probe_dimensions(embeddings.build_embedder(values)),
    )
    assert code == 1 and attempted == [True] and not config.exists()
    assert 'HTTPS_PROXY' in stderr.getvalue() and 'cached model' in stderr.getvalue()
    assert 'private-' not in stderr.getvalue() and 'proxy.invalid' not in stderr.getvalue()
    assert os.environ['https_proxy'] == proxy


def test_cached_reranker_is_usable_with_unsupported_proxy(monkeypatch):
    monkeypatch.setenv('ALL_PROXY', 'socks4://proxy.invalid:1080')

    def cached_model(**kwargs):
        assert kwargs['local_files_only'] is True
        return types.SimpleNamespace(rerank=lambda query, passages: [0.75])

    module = types.ModuleType('fastembed.rerank.cross_encoder')
    module.TextCrossEncoder = cached_model
    monkeypatch.setitem(sys.modules, 'fastembed.rerank.cross_encoder', module)
    assert embeddings.FastEmbedReranker('fixture').predict([('a', 'b')]) == [0.75]


@pytest.mark.parametrize('kind', ['embedding', 'reranker'])
def test_socks_alias_downloads_via_both_transports_without_changing_parent(monkeypatch, tmp_path, kind):
    """A first download goes through a real SOCKS handshake, including remote DNS."""
    import socketserver
    from pathlib import Path
    from threading import Thread

    destinations = []
    # An installed launcher must not execute a same-named package in the user's cwd.
    conflicting = tmp_path / 'rag'
    conflicting.mkdir()
    (conflicting / '__init__.py').write_text("raise RuntimeError('workspace package executed')\n")
    monkeypatch.chdir(tmp_path)

    class Proxy(socketserver.BaseRequestHandler):
        def read(self, count):
            value = b''
            while len(value) < count:
                chunk = self.request.recv(count - len(value))
                if not chunk:
                    raise EOFError
                value += chunk
            return value

        def handle(self):
            self.request.settimeout(5)
            version, count = self.read(2)
            assert version == 5
            self.read(count)
            self.request.sendall(b'\x05\x00')
            version, command, _, address_type = self.read(4)
            assert version == 5 and command == 1 and address_type == 3
            host = self.read(self.read(1)[0]).decode()
            port = int.from_bytes(self.read(2), 'big')
            destinations.append((host, port))
            self.request.sendall(b'\x05\x00\x00\x01\x7f\x00\x00\x01\x00\x50')
            request = b''
            while b'\r\n\r\n' not in request:
                request += self.read(1)
            self.request.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nmodel')

    # Only model discovery is substituted; both HTTP clients and the SOCKS server are real.
    package = tmp_path / 'fake-library' / 'fastembed'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('''
from pathlib import Path
import httpx
import requests
import os
class TextEmbedding:
    def __init__(self, model_name, cache_dir, lazy_load=False):
        assert lazy_load and os.environ['HF_HUB_DISABLE_XET'] == '1'
        assert requests.get('http://models.invalid/model', timeout=5).text == 'model'
        assert httpx.get('http://models.invalid/model', timeout=5).text == 'model'
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        (Path(cache_dir) / 'model.ready').write_text(model_name)
''')
    cross_encoder = package / 'rerank' / 'cross_encoder'
    cross_encoder.mkdir(parents=True)
    (package / 'rerank' / '__init__.py').write_text('')
    (cross_encoder / '__init__.py').write_text('from fastembed import TextEmbedding as TextCrossEncoder\n')
    monkeypatch.setenv('PYTHONPATH', str(package.parent) + os.pathsep + str(Path(__file__).resolve().parents[2]))
    cache = tmp_path / 'cache'
    monkeypatch.setenv('FASTEMBED_CACHE_PATH', str(cache))
    monkeypatch.setenv('NO_PROXY', 'localhost,127.0.0.1')

    def load_cached(**kwargs):
        assert kwargs['local_files_only']
        if not (cache / 'model.ready').exists():
            raise ValueError('not cached')
        return types.SimpleNamespace(rerank=lambda query, passages: [0.75])

    monkeypatch.setitem(sys.modules, 'fastembed', types.SimpleNamespace(TextEmbedding=load_cached))
    module = types.ModuleType('fastembed.rerank.cross_encoder')
    module.TextCrossEncoder = load_cached
    monkeypatch.setitem(sys.modules, 'fastembed.rerank.cross_encoder', module)
    with socketserver.TCPServer(('127.0.0.1', 0), Proxy) as proxy:
        worker = Thread(target=proxy.serve_forever, daemon=True)
        worker.start()
        alias = f'socks://127.0.0.1:{proxy.server_address[1]}'
        monkeypatch.setenv('ALL_PROXY', alias)
        before = dict(os.environ)
        try:
            if kind == 'embedding':
                embeddings.FastEmbedWrapper('fixture')
            else:
                assert embeddings.FastEmbedReranker('fixture').predict([('a', 'b')]) == [0.75]
        finally:
            proxy.shutdown()
            worker.join(timeout=5)
    assert destinations == [('models.invalid', 80), ('models.invalid', 80)]
    assert (cache / 'model.ready').read_text() == 'fixture'
    assert dict(os.environ) == before


def test_cached_socks_alias_never_needs_a_live_proxy(monkeypatch):
    monkeypatch.setenv('ALL_PROXY', 'socks://127.0.0.1:1')
    monkeypatch.setitem(sys.modules, 'fastembed', types.SimpleNamespace(
        TextEmbedding=lambda **kwargs: types.SimpleNamespace(model_name='cached')))
    assert embeddings.FastEmbedWrapper('fixture').model.model_name == 'cached'
    assert os.environ['ALL_PROXY'] == 'socks://127.0.0.1:1'


def test_failed_socks_download_is_redacted_and_does_not_save_setup(monkeypatch, tmp_path, capfd):
    from pathlib import Path

    package = tmp_path / 'fake-library' / 'fastembed'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('''
import os
class TextEmbedding:
    def __init__(self, **kwargs):
        raise ValueError(os.environ['ALL_PROXY'])
''')
    monkeypatch.setenv('PYTHONPATH', str(package.parent) + os.pathsep + str(Path(__file__).resolve().parents[2]))
    proxy = 'socks://private-user:private-password@proxy.invalid:1080'
    monkeypatch.setenv('ALL_PROXY', proxy)

    def missing_model(**kwargs):
        raise ValueError('not cached')

    monkeypatch.setitem(sys.modules, 'fastembed', types.SimpleNamespace(TextEmbedding=missing_model))
    config = tmp_path / 'config.json'
    stderr = io.StringIO()
    code = settings.finish_setup(
        {'embed_provider': 'fastembed', 'embed_model': 'fixture'}, stdout=io.StringIO(), stderr=stderr,
        environ={'RAG_MCP_CONFIG': str(config)},
        verify=lambda values: embeddings.probe_dimensions(embeddings.build_embedder(values)),
    )
    assert code == 1 and not config.exists()
    captured = capfd.readouterr()
    diagnostic = stderr.getvalue() + captured.out + captured.err
    assert 'SOCKS proxy' in diagnostic
    assert 'private-' not in diagnostic and 'proxy.invalid' not in diagnostic
    assert os.environ['ALL_PROXY'] == proxy
