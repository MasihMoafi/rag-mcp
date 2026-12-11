"""Embedding providers behind one small interface: embed_documents / embed_query.

`build_embedder` turns the user's `rag setup` choice into an object the vector
backends can call. Heavy imports (fastembed, openai, sentence-transformers) stay
inside the provider that needs them, so the light install never loads PyTorch.
"""

from __future__ import annotations

import os
import math
import queue
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import tracing

FULL_EXTRA_HINT = (
    "Install the full extra (uv tool install 'ragmcp-cli[full]') or pick another option in `rag setup`."
)

# Seconds after the first send at which a still-unanswered query embedding is sent again.
QUERY_RESEND_AFTER = (2.0, 5.0)


_QWEN3_QUERY_INSTRUCTION = 'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:'


def _query_input(model_name, text):
    """Qwen3 embeddings expect this instruction on queries only; other models get the text unchanged."""
    return f'{_QWEN3_QUERY_INSTRUCTION}{text}' if 'qwen3-embedding' in str(model_name).lower() else text


def _first_answer(work, resend_after):
    """Run `work`, start it again at each delay while nothing has answered; the first success wins.

    Requests through a proxy sometimes stall, and a stalled one would hold the search for the
    client's whole timeout. Attempts run in daemon threads, so a process can exit past a stalled one.
    Resends are for stalls: an error with no other attempt running is the answer.
    """
    answers = queue.SimpleQueue()

    def attempt():
        try:
            answers.put((True, work()))
        except Exception as error:
            answers.put((False, error))

    starts = (0.0, *resend_after)
    began = time.monotonic()
    started = failed = 0
    while True:
        if started < len(starts) and time.monotonic() - began >= starts[started]:
            threading.Thread(target=attempt, daemon=True).start()
            started += 1
            continue
        wait = None if started == len(starts) else max(0.0, began + starts[started] - time.monotonic())
        try:
            ok, value = answers.get(timeout=wait)
        except queue.Empty:
            continue
        if ok:
            return value
        failed += 1
        if failed == started:
            raise value


def _validate_vectors(vectors):
    """Reject unusable vectors after the response count has been validated."""
    dimensions = len(vectors[0])
    if not dimensions or any(
        len(vector) != dimensions or not all(math.isfinite(value) for value in vector)
        for vector in vectors
    ):
        raise ValueError("Invalid embedding response: empty, inconsistent or non-finite vectors.")
    return vectors


def _fastembed_cache_dir(environ: Mapping[str, str] | None = None) -> str:
    environ = os.environ if environ is None else environ
    return environ.get("FASTEMBED_CACHE_PATH") or os.path.join(
        environ.get("XDG_CACHE_HOME") or os.path.join(str(Path.home()), ".cache"), "fastembed"
    )


def _fastembed_offline() -> bool:
    return any(os.environ.get(name, '').strip().upper() in {'1', 'ON', 'YES', 'TRUE'}
               for name in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'))


def _load_fastembed(model_class, model_name: str, *, kind: str = 'embedding'):
    from utils.proxy import FastEmbedProxyError, normalized_download_environment, unsupported_download_proxy

    offline = _fastembed_offline()
    proxy = None if offline else unsupported_download_proxy()
    download_environment = None if offline or proxy else normalized_download_environment()
    cache_dir = _fastembed_cache_dir()
    try:
        return model_class(model_name=model_name, cache_dir=cache_dir,
                           local_files_only=offline or proxy is not None or download_environment is not None)
    except (ValueError, OSError):
        if proxy is not None:
            raise FastEmbedProxyError(
                'FastEmbed could not load this model from the local cache. The download proxy '
                f'in {proxy} (or its lowercase form) is unsupported by this installation. '
                'Use a working HTTP or HTTPS proxy, or select a cached model.'
            ) from None
        if download_environment is None:
            raise
    # FastEmbed's Hub and archive downloaders use process-global proxy settings.
    # A child avoids changing them while another request is using the server.
    import subprocess
    import sys

    try:
        subprocess.run([sys.executable, str(Path(__file__).with_name('model_download.py')), kind, model_name, cache_dir],
                       env=download_environment, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       check=True, timeout=600)
        return model_class(model_name=model_name, cache_dir=cache_dir, local_files_only=True)
    except (subprocess.SubprocessError, OSError, ValueError):
        raise FastEmbedProxyError(
            'FastEmbed could not download or load this model through the configured SOCKS proxy. '
            'Check the proxy connection and model name, then retry `rag setup`, or select a cached model.'
        ) from None


class FastEmbedWrapper:
    """Small ONNX models via fastembed: CPU-only, downloaded once, no PyTorch."""

    def __init__(self, model_name: str):
        try:
            from fastembed import TextEmbedding
        except ImportError as error:
            raise RuntimeError(
                "The local embedding model needs the fastembed package. Reinstall ragmcp-cli or run `rag setup`."
            ) from error
        self.model_name = model_name
        self.model = _load_fastembed(TextEmbedding, model_name)

    def embed_documents(self, texts):
        return [vector.tolist() for vector in self.model.embed(texts, batch_size=64)]

    def embed_query(self, text):
        return next(iter(self.model.query_embed(text))).tolist()


class DirectOllamaGPUWrapper:
    """Send true vector batches directly to Ollama's /api/embed."""

    retry_batch_as_queries = False

    @staticmethod
    def _reported_input_tokens(payload):
        count = payload.get('prompt_eval_count')
        return count if type(count) is int and 0 <= count < 2**53 else None

    def __init__(self, model, base_url):
        import requests

        self._requests = requests
        self.model = model
        self.model_name = model
        self.base_url = base_url

    def _verify_gpu(self):
        try:
            resp = self._requests.get(f"{self.base_url}/api/ps", timeout=5)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                for m in models:
                    if self.model in m.get("name", ""):
                        proc = m.get("details", {}).get("processor", "") or m.get("processor", "")
                        if "CPU" in str(proc) and "100% CPU" in str(proc):
                            raise RuntimeError(f"OLLAMA GPU FAILURE: {self.model} is running on {proc}! Aborting.")
        except Exception as e:
            if "OLLAMA GPU FAILURE" in str(e):
                raise

    def embed_documents(self, texts):
        if not texts:
            return []
        # Process in GPU batches of 512
        batch_size = 512
        all_embeddings = []
        input_tokens = 0
        usage_complete = True
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            resp = self._requests.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": batch},
                timeout=180,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Ollama embedding failed ({resp.status_code}).")
            payload = resp.json()
            embeddings = payload.get("embeddings", [])
            if len(embeddings) != len(batch):
                raise ValueError("Ollama embedding count does not match input count.")
            if all_embeddings and len(embeddings[0]) != len(all_embeddings[0]):
                raise ValueError("Ollama embedding dimensions changed between batches.")
            all_embeddings.extend(_validate_vectors(embeddings))
            count = self._reported_input_tokens(payload)
            if count is None:
                usage_complete = False
            else:
                input_tokens += count
        self._verify_gpu()
        if usage_complete and input_tokens < 2**53:
            tracing.usage({'prompt_tokens': input_tokens})
        return all_embeddings

    def embed_query(self, text):
        resp = self._requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": [_query_input(self.model, text)]},
            timeout=60,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Ollama query embedding failed ({resp.status_code}).")
        payload = resp.json()
        embeddings = payload.get("embeddings", [])
        if len(embeddings) != 1:
            raise ValueError("Ollama embedding count does not match input count.")
        _validate_vectors(embeddings)
        self._verify_gpu()
        count = self._reported_input_tokens(payload)
        if count is not None:
            tracing.usage({'prompt_tokens': count})
        return embeddings[0]


class OpenAICompatibleWrapper:
    """One client for any provider that speaks the OpenAI embeddings API shape:
    real OpenAI, Gemini's and OpenRouter's OpenAI-compatible modes, Ollama's /v1.
    This is the one provider option where text leaves the machine."""

    # The provider supports batches and the SDK retries transient errors.
    # Repeating a failed batch as individual queries multiplies requests/cost.
    retry_batch_as_queries = False

    def __init__(self, model_name, api_key=None, base_url=None):
        try:
            from openai import OpenAI
        except ImportError as error:
            raise RuntimeError("The API embedding option needs the openai package. Reinstall ragmcp-cli.") from error
        # Fail fast on a wrong URL or key: the setup probe should answer in seconds.
        self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=1, timeout=30)
        self.model_name = model_name

    # OpenRouter passes on each upstream provider's per-minute limit as HTTP 429, and
    # several agents may index at once. Wait it out (Retry-After when sent, capped)
    # instead of failing the whole index; every other error still fails fast.
    # A search's query is resent at QUERY_RESEND_AFTER instead of waiting.
    RATE_LIMIT_WAITS = (2, 4, 8, 16, 30)

    def _create_with_retry(self, input_val, rate_limit_waits=RATE_LIMIT_WAITS):
        from openai import RateLimitError

        for wait in (*rate_limit_waits, None):
            try:
                return self.client.embeddings.create(model=self.model_name, input=input_val)
            except RateLimitError as error:
                if wait is None:
                    raise
                try:
                    wait = min(float(error.response.headers.get('retry-after')), 60.)
                except (TypeError, ValueError):
                    pass
                time.sleep(wait)

    def close(self):
        self.client.close()

    def embed_documents(self, texts, resend_after=()):
        if not texts:
            return []
        positions = {text: i for i, text in enumerate(dict.fromkeys(texts))}
        inputs = list(positions)
        resp = (_first_answer(lambda: self._create_with_retry(inputs, ()), resend_after) if resend_after
                else self._create_with_retry(inputs))
        usage = getattr(resp, 'usage', None)
        if usage is not None:
            field = usage.get if isinstance(usage, Mapping) else lambda name: getattr(usage, name, None)
            reported = {name: field(name) for name in (
                'prompt_tokens', 'completion_tokens', 'cost', 'search_units')}
            details = field('prompt_tokens_details')
            if details is not None:
                cached = details.get('cached_tokens') if isinstance(details, Mapping) else getattr(details, 'cached_tokens', None)
                reported['prompt_tokens_details'] = {'cached_tokens': cached}
            tracing.usage(reported)
        items = sorted(resp.data, key=lambda item: item.index)
        if [item.index for item in items] != list(range(len(positions))):
            raise ValueError("Invalid embedding response: missing or duplicate input indices.")
        vectors = _validate_vectors([item.embedding for item in items])
        return [list(vectors[positions[text]]) for text in texts]

    def embed_query(self, text):
        # A query is a few tokens, so resending a stalled one costs nothing; batches are never resent.
        return self.embed_documents([_query_input(self.model_name, text)], resend_after=QUERY_RESEND_AFTER)[0]


class STWrapper:
    """sentence-transformers on the selected device. Needs the [full] extra."""

    def __init__(self, model_name, device):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(f"sentence-transformers is not installed. {FULL_EXTRA_HINT}") from error
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts):
        return self.model.encode(texts, convert_to_numpy=True).tolist()

    def embed_query(self, text):
        prompt = {'prompt_name': 'query'} if 'query' in (getattr(self.model, 'prompts', None) or {}) else {}
        return self.model.encode([text], convert_to_numpy=True, **prompt)[0].tolist()


class FastEmbedReranker:
    """ONNX cross-encoder via fastembed: reranking without PyTorch."""

    def __init__(self, model_name: str):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as error:
            raise RuntimeError("The local reranker needs the fastembed package. Reinstall ragmcp-cli.") from error
        self.model_name = model_name
        self.model = _load_fastembed(TextCrossEncoder, model_name, kind='reranker')

    def predict(self, pairs):
        """Same shape as sentence-transformers' CrossEncoder.predict: one score per (query, passage)."""
        if not pairs:
            return []
        query = pairs[0][0]
        return list(self.model.rerank(query, [passage for _, passage in pairs]))


def api_key_from_environment(base_url: str | None) -> str | None:
    """Keys never have to be copied into the config file: match the endpoint to its usual variable."""
    from urllib.parse import urlsplit
    host = urlsplit(base_url or "").hostname or ""
    if host in {'localhost', '127.0.0.1', '::1'}:
        return None
    names = (
        ("OPENROUTER_API_KEY",) if host == "openrouter.ai"
        else ("GEMINI_API_KEY", "GOOGLE_API_KEY") if host == "generativelanguage.googleapis.com"
        else ("OPENAI_API_KEY",) if host in {'api.openai.com', ''}
        else ()
    )
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def build_embedder(config: Mapping[str, Any], device: str = "cpu"):
    """Return the embedder for this config, or None when only BM25 should run."""
    provider = str(config.get("embed_provider") or "none").lower()
    model_name = str(config.get("embed_model") or "")
    if provider == "none":
        return None
    if provider == "fastembed":
        return FastEmbedWrapper(model_name or "BAAI/bge-small-en-v1.5")
    if provider == "ollama":
        return DirectOllamaGPUWrapper(model_name or "nomic-embed-text", config.get("ollama_url") or "http://localhost:11434")
    if provider == "openai_compatible":
        base_url = config.get("embed_base_url") or 'https://api.openai.com/v1'
        from urllib.parse import urlsplit
        host = urlsplit(base_url or '').hostname
        local = host in {'localhost', '127.0.0.1', '::1'}
        from rag.settings import resolve_openrouter_embedding_key
        if local:
            api_key = 'local'
        elif host == 'openrouter.ai':
            api_key = resolve_openrouter_embedding_key(config) or None
            if not api_key:
                raise ValueError('Configure an OpenRouter API key for this embedding endpoint.')
        else:
            api_key = config.get('embed_api_key') or api_key_from_environment(base_url)
            if not api_key and host not in {'api.openai.com', None}:
                raise ValueError('Configure an API key explicitly for this embedding endpoint.')
        return OpenAICompatibleWrapper(
            model_name or "text-embedding-3-small",
            api_key=api_key,
            base_url=base_url,
        )
    if provider == "sentencetransformer":
        return STWrapper(model_name or "all-MiniLM-L6-v2", device)
    raise ValueError(f"Unknown embedding provider: {provider}. Run `rag setup` to choose a supported provider.")


def probe_dimensions(embedder) -> int:
    """Embed one sentence to learn the true vector size of any provider/model."""
    vector = embedder.embed_query("dimension probe")
    if not vector:
        raise RuntimeError(f"{embedder.model_name} returned an empty embedding.")
    return len(vector)
