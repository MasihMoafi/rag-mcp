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
    proxy = 'socks://private-user:private-password@proxy.invalid:1080'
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
    monkeypatch.setenv('ALL_PROXY', 'socks://proxy.invalid:1080')

    def cached_model(**kwargs):
        assert kwargs['local_files_only'] is True
        return types.SimpleNamespace(rerank=lambda query, passages: [0.75])

    module = types.ModuleType('fastembed.rerank.cross_encoder')
    module.TextCrossEncoder = cached_model
    monkeypatch.setitem(sys.modules, 'fastembed.rerank.cross_encoder', module)
    assert embeddings.FastEmbedReranker('fixture').predict([('a', 'b')]) == [0.75]
