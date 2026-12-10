"""Where the user's embedding choice lives, and the chooser that sets it.

Exact-word search (BM25) is always on. Meaning-based search needs an embedding
model, and the user picks one here: `rag setup` writes the choice to a small
JSON file; RAG_MCP_* environment variables override it per process.
"""

from __future__ import annotations

import json
import os
import hashlib
import time
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TextIO, cast
from utils.persistence import write_json_atomic

_query_settings: ContextVar[dict[str, str] | None] = ContextVar('rag_query_settings', default=None)
REVISION_UNSET = object()


class SettingsConflict(ValueError):
    """The config changed after a client read or staged it."""


@contextmanager
def locked_settings(environ: Mapping[str, str] | None = None, *, create: bool = True):
    """Serialize local config writes without a second file beside the config on POSIX."""
    path = config_path(environ)
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.parent.is_dir():
        yield
        return
    if os.name != 'posix':
        from filelock import FileLock, Timeout
        try:
            with FileLock(str(path) + '.lock', timeout=5):
                yield
        except Timeout as error:
            raise SettingsConflict('Engine settings are busy. Retry.') from error
        return
    import fcntl
    descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        deadline = time.monotonic() + 5
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as error:
                if time.monotonic() >= deadline:
                    raise SettingsConflict('Engine settings are busy. Retry.') from error
                time.sleep(.05)
        yield
    finally:
        os.close(descriptor)


def config_revision(environ: Mapping[str, str] | None = None) -> str | None:
    """Opaque file-identity revision; never hash a saved credential into a public value."""
    try:
        info = config_path(environ).stat()
    except FileNotFoundError:
        return None
    identity = f'{info.st_dev}:{info.st_ino}:{info.st_mtime_ns}:{info.st_ctime_ns}:{info.st_size}'
    return hashlib.sha256(identity.encode()).hexdigest()


@contextmanager
def frozen_settings():
    """A CLI config change applies to the next run, never halfway through this one."""
    environ = dict(os.environ)
    saved = load_settings(environ)
    values = {**_merged_config(DEFAULTS, ENV_KEYS, str, environ, saved=saved),
              **_resolved_retrieval_config(environ, saved),
              'openrouter_api_key': str(saved.get('openrouter_api_key') or '').strip()}
    token = _query_settings.set(values)
    try:
        yield
    finally:
        _query_settings.reset(token)

# Every choice the interactive chooser offers, in display order.
# Defaults for explicit command-line provider flags; interactive choices use discovery.
PROVIDER_DEFAULT_MODELS = {
    "fastembed": "BAAI/bge-small-en-v1.5",
    "ollama": "nomic-embed-text",
    "openai_compatible": "text-embedding-3-small",
    "sentencetransformer": "all-MiniLM-L6-v2",
    "none": "",
}
PROVIDERS = tuple(PROVIDER_DEFAULT_MODELS)

DEFAULTS = {
    "embed_provider": "none",
    "embed_model": "",
    "embed_base_url": "",
    "embed_api_key": "",
    "ollama_url": "http://localhost:11434",
}

ENV_KEYS = {key: f"RAG_MCP_{key.upper()}" for key in DEFAULTS}

# Retrieval preferences saved next to the embedding choice; RAG_MCP_* overrides per process.
CONTEXTUAL_DEFAULTS = {
    "contextual_retrieval": "off",
    "contextual_model": "claude-haiku-4-5",
    "contextual_max_tokens": "128",
    "contextual_timeout": "30",
    "contextual_source_max_chars": "12000",
    "contextual_start_chunks": "2",
    "contextual_prev_chunks": "2",
}
CONTEXTUAL_ENV = {key: f"RAG_MCP_{key.upper()}" for key in CONTEXTUAL_DEFAULTS}
RETRIEVAL_DEFAULTS = {
    "context_radius": "0",
    "whole_document_chars": "8000",
    "candidate_k": "50",
    "top_k": "5",
    "reranker_type": "openrouter",
    "reranker_model": "cohere/rerank-4-fast",
    "reranker_timeout": "60",
    "answer_model": "deepseek/deepseek-v4.1-flash",
    "answer_max_tokens": "700",
    "answer_timeout": "90",
    "answer_provider": "auto",
    "codex_model": "",
    **CONTEXTUAL_DEFAULTS,
}
RETRIEVAL_ENV = {
    "context_radius": "RAG_MCP_CONTEXT_RADIUS",
    "whole_document_chars": "RAG_MCP_WHOLE_DOCUMENT_CHARS",
    "candidate_k": "RAG_MCP_CANDIDATE_K",
    "top_k": "RAG_MCP_RERANK_TOP_K",
    "reranker_type": "RAG_MCP_RERANKER_TYPE",
    "reranker_model": "RAG_MCP_RERANKER_MODEL",
    "reranker_timeout": "RAG_MCP_RERANKER_TIMEOUT",
    "answer_model": "RAG_MCP_ANSWER_MODEL",
    "answer_max_tokens": "RAG_MCP_ANSWER_MAX_TOKENS",
    "answer_timeout": "RAG_MCP_ANSWER_TIMEOUT",
    "answer_provider": "RAG_MCP_ANSWER_PROVIDER",
    "codex_model": "RAG_MCP_CODEX_MODEL",
    **CONTEXTUAL_ENV,
}
RERANKER_CHOICES = ("off", "auto", "fastembed", "openrouter")
# Whole-number settings that chat and `rag config` change: stored key, smallest, largest, meaning.
NUMBER_SETTINGS = {
    "context_radius": ("context_radius", 0, 3, "Neighbouring chunks on each side of an answer passage; 0 is off"),
    "whole_documents": ("whole_document_chars", 0, 16000,
                        "Answer from a whole document of at most this many characters, not its passages; 0 is off"),
    "top": ("top_k", 1, 100, "How many reranked passages answer synthesis may use"),
    "candidates": ("candidate_k", 1, 1000, "Candidate passages before reranking"),
    "answer_max_tokens": ("answer_max_tokens", 64, 8192, "Largest answer length in tokens"),
    "answer_timeout": ("answer_timeout", 5, 600, "Seconds to wait for the answer model"),
    "reranker_timeout": ("reranker_timeout", 5, 600, "Seconds to wait for the reranker"),
}
FASTEMBED_RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
ST_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

BM25_ONLY_NOTICE = (
    "Exact-word search (BM25) only. Run `rag setup` to add an embedding model "
    "for meaning-based search."
)


def config_path(environ: Mapping[str, str] | None = None) -> Path:
    environ = os.environ if environ is None else environ
    override = environ.get("RAG_MCP_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    base = environ.get("XDG_CONFIG_HOME", "").strip() or os.path.join(
        environ.get("HOME") or str(Path.home()), ".config"
    )
    return Path(base).expanduser() / "rag" / "config.json"


def load_settings(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    try:
        data = json.loads(config_path(environ).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        raise ValueError("Invalid RAG settings JSON; repair the configuration file before continuing.") from None
    if not isinstance(data, dict):
        raise ValueError("Invalid RAG settings: expected a JSON object.")
    return cast(dict[str, Any], data)


def save_settings(settings: Mapping[str, Any], environ: Mapping[str, str] | None = None) -> Path:
    path = config_path(environ)
    with locked_settings(environ):
        write_json_atomic(path, dict(settings))
    return path


def _merged_config(
    defaults: Mapping[str, str], env_keys: Mapping[str, str],
    value_types: type | tuple[type, ...], environ: Mapping[str, str] | None,
    *, saved: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    frozen = _query_settings.get() if environ is None else None
    if frozen is not None:
        return {key: frozen[key] for key in defaults}
    environ = os.environ if environ is None else environ
    merged = dict(defaults)
    if saved is None:
        saved = load_settings(environ)
    for key in merged:
        value = saved.get(key)
        if isinstance(value, value_types) and str(value).strip():
            merged[key] = str(value).strip()
    for key, name in env_keys.items():
        value = environ.get(name, "").strip()
        if value:
            merged[key] = value
    if 'embed_api_key' in merged and not environ.get('RAG_MCP_EMBED_API_KEY', '').strip():
        saved_origin = str(saved.get('embed_key_origin') or _embedding_origin(str(saved.get('embed_base_url') or '')))
        if not saved_origin or saved_origin != _embedding_origin(merged['embed_base_url']):
            merged['embed_api_key'] = ''
    return merged


def _embedding_origin(url: str) -> str:
    from urllib.parse import urlsplit
    try:
        parsed = urlsplit(url or 'https://api.openai.com/v1')
        if not parsed.scheme or not parsed.hostname:
            return ''
        port = parsed.port or {'http': 80, 'https': 443}.get(parsed.scheme.lower())
        return f'{parsed.scheme.lower()}://{parsed.hostname.lower()}:{port}'
    except ValueError:
        return ''


def embedding_config(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Defaults, then the saved file, then RAG_MCP_* environment overrides."""
    config = _merged_config(DEFAULTS, ENV_KEYS, str, environ)
    frozen = _query_settings.get() if environ is None else None
    config['openrouter_api_key'] = (frozen['openrouter_api_key'] if frozen is not None else
                                    str(load_settings(environ).get('openrouter_api_key') or '').strip())
    return config


def resolve_openrouter_key(config: Mapping[str, Any], environ: Mapping[str, str] | None = None) -> str:
    """Resolve the dedicated key, legacy OpenRouter embedding key, then environment."""
    from urllib.parse import urlsplit
    env = os.environ if environ is None else environ
    dedicated = str(config.get('openrouter_api_key') or '').strip()
    legacy = (str(config.get('embed_api_key') or '').strip()
              if urlsplit(str(config.get('embed_base_url') or '')).hostname == 'openrouter.ai' else '')
    return dedicated or legacy or env.get('OPENROUTER_API_KEY', '').strip()


ANSWER_PROVIDERS = ("auto", "codex", "openrouter", "off")


def answer_provider(environ: Mapping[str, str] | None = None) -> str:
    """Who writes answers: `codex` (the user's Codex sign-in), `openrouter` (a key) or `none` (passages).

    `auto` prefers a Codex sign-in, which costs nothing beyond the user's ChatGPT plan, then an
    OpenRouter key. An explicit choice is honoured only while it can work.
    """
    from rag import codex_answers

    choice = retrieval_config(environ).get("answer_provider", "auto")
    has_key = bool(resolve_openrouter_key(embedding_config(environ), environ))
    if choice == "off":
        return "none"
    if choice in ("auto", "codex") and codex_answers.signed_in():
        return "codex"
    if choice in ("auto", "openrouter") and has_key:
        return "openrouter"
    return "none"


def resolve_openrouter_embedding_key(config: Mapping[str, Any], environ: Mapping[str, str] | None = None) -> str:
    from urllib.parse import urlsplit
    env = os.environ if environ is None else environ
    explicit = env.get('RAG_MCP_EMBED_API_KEY', '').strip()
    if _embedding_origin(str(config.get('embed_base_url') or '')) != 'https://openrouter.ai:443':
        return explicit or str(config.get('embed_api_key') or '').strip()
    selected = (str(config.get('embed_api_key') or '').strip()
                if urlsplit(str(config.get('embed_base_url') or '')).hostname == 'openrouter.ai' else '')
    return explicit or selected or resolve_openrouter_key(config, environ)


def _resolved_retrieval_config(environ: Mapping[str, str], saved: Mapping[str, Any]) -> dict[str, str]:
    config = _merged_config(RETRIEVAL_DEFAULTS, RETRIEVAL_ENV, (str, int), environ, saved=saved)
    explicit = (str(saved.get('reranker_type') or '').strip()
                or environ.get(RETRIEVAL_ENV['reranker_type'], '').strip())
    if not explicit:
        embedding = _merged_config(DEFAULTS, ENV_KEYS, str, environ, saved=saved)
        has_key = resolve_openrouter_key({**embedding, 'openrouter_api_key': saved.get('openrouter_api_key')}, environ)
        if not has_key:
            config['reranker_type'] = 'off'
    if config['reranker_type'] in {'disabled', 'none', 'off'}:
        config['reranker_model'] = ''
    return config


def retrieval_config(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """top_k / reranker: defaults, then the saved file, then RAG_MCP_* overrides."""
    if environ is None and _query_settings.get() is not None:
        return _merged_config(RETRIEVAL_DEFAULTS, RETRIEVAL_ENV, (str, int), environ)
    environ = os.environ if environ is None else environ
    return _resolved_retrieval_config(environ, load_settings(environ))


def update_settings(changes: Mapping[str, str], environ: Mapping[str, str] | None = None, *,
                    expected_data: Mapping[str, Any] | None = None,
                    expected_revision: object = REVISION_UNSET) -> Path:
    """Change a few keys and keep everything else in the file."""
    path = config_path(environ)
    with locked_settings(environ):
        data = load_settings(environ)
        if ((expected_data is not None and data != expected_data)
                or (expected_revision is not REVISION_UNSET and config_revision(environ) != expected_revision)):
            raise SettingsConflict('Engine settings changed. Reload before saving.')
        if (data.get('embed_api_key') and 'embed_key_origin' not in data
                and 'embed_base_url' in changes and 'embed_api_key' not in changes):
            data['embed_key_origin'] = _embedding_origin(str(data.get('embed_base_url') or ''))
        data.update({key: str(value) for key, value in changes.items()})
        if 'embed_api_key' in changes:
            data['embed_key_origin'] = _embedding_origin(str(data.get('embed_base_url') or '')) if changes['embed_api_key'] else ''
        write_json_atomic(path, data)
    return path


def describe_reranker(config: Mapping[str, str]) -> str:
    kind = config.get("reranker_type", "auto")
    model = config.get("reranker_model", "")
    if kind in {"disabled", "none", "off"}:
        return "off"
    if kind == "auto":
        return "auto (cross-encoder when sentence-transformers is installed, otherwise off)"
    if kind == "fastembed":
        return f"local ONNX cross-encoder · {model or FASTEMBED_RERANKER}"
    if kind == "openrouter":
        return f"OpenRouter · {model}"
    return f"{kind} · {model or ST_RERANKER}"


def contextual_retrieval_enabled(config: Mapping[str, str]) -> bool:
    return str(config.get("contextual_retrieval", "off")).strip().lower() in {
        "on",
        "true",
        "1",
        "enabled",
    }


def describe_contextual_retrieval(config: Mapping[str, str]) -> str:
    if not contextual_retrieval_enabled(config):
        return "off"
    return f"on · {config.get('contextual_model') or CONTEXTUAL_DEFAULTS['contextual_model']}"


def describe_settings(environ: Mapping[str, str] | None = None) -> list[str]:
    embedding = embedding_config(environ)
    from rag import codex_answers

    retrieval = retrieval_config(environ)
    return [
        f"Embedding: {describe_embedding(embedding)}",
        f"Candidates after RRF: {retrieval['candidate_k']}",
        f"Passages sent to synthesis: {retrieval['top_k']}",
        f"Neighbouring chunks per match: {retrieval['context_radius']}",
        f"Whole documents up to: {retrieval['whole_document_chars']} characters (0 is off)",
        f"Reranker: {describe_reranker(retrieval)}",
        "Answer model: " + {
            "codex": f"Codex (ChatGPT sign-in) · {codex_answers.model(retrieval.get('codex_model', ''))}",
            "openrouter": f"OpenRouter · {retrieval['answer_model']}",
            "none": "none · questions return the matching passages",
        }[answer_provider(environ)],
        f"Contextual retrieval: {describe_contextual_retrieval(retrieval)}",
        f"Config file: {config_path(environ)}",
    ]


def has_embedding(config: Mapping[str, str]) -> bool:
    return config.get("embed_provider", "none") != "none"


def describe_embedding(config: Mapping[str, str]) -> str:
    provider = config.get("embed_provider", "none")
    if provider == "none":
        return "none · exact-word search (BM25) only"
    names = {
        "fastembed": "local model",
        "ollama": "Ollama",
        "openai_compatible": "API",
        "sentencetransformer": "sentence-transformers",
    }
    model = config.get("embed_model") or "default model"
    parts = Path(model).parts
    if provider == "sentencetransformer" and len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        model = parts[-3][len("models--"):].replace("--", "/")
    return f"{names.get(provider, provider)} · {model}"


def default_model(provider: str) -> str:
    return PROVIDER_DEFAULT_MODELS.get(provider, "")


def run_setup(*, stdin: TextIO, stdout: TextIO, stderr: TextIO, environ: Mapping[str, str] | None = None, verify: Callable[[Mapping[str, str]], int] | None = None) -> int:
    from rag.setup_ui import run

    try:
        code = run(stdin=stdin, stdout=stdout, stderr=stderr, environ=environ, verify=verify)
    except ValueError as error:
        stderr.write(f"{error}\n")
        return 2
    if code == 0:
        offer_answer_key(stdin=stdin, stdout=stdout, stderr=stderr, environ=environ)
    return code


def offer_answer_key(*, stdin: TextIO, stdout: TextIO, stderr: TextIO,
                     environ: Mapping[str, str] | None = None) -> None:
    """After setup, at a terminal and without a key: offer the one optional step left."""
    from rag import prompts

    env = os.environ if environ is None else environ
    if not prompts.interactive(stdin, stdout) or answer_provider(env) != "none":
        return
    stdout.write("\nSearch is ready. Your coding agent can use it now (`rag connect claude` or `rag connect codex`).\n"
                 "For written answers in this terminal, sign in to Codex (`codex login`, uses your ChatGPT plan)\n"
                 "or add an OpenRouter key; without either, a question returns the matching passages.\n")
    try:
        choice = prompts.select("Add an OpenRouter key now?", ["Not now", "Paste a key (hidden)"],
                                stdin=stdin, stdout=stdout)
    except prompts.Cancelled:
        return
    if choice == 1:
        from rag.keys import key_command

        key_command("set", stdin=stdin, stdout=stdout, stderr=stderr, environ=env)


def auto_setup(
    *,
    stdout: TextIO,
    stderr: TextIO,
    environ: Mapping[str, str] | None = None,
    verify: Callable[[Mapping[str, str]], int] | None = None,
) -> int:
    """Pick the best option this machine already has, without questions."""
    from rag import detect

    detection = detect.detect_all(environ)
    config = dict(DEFAULTS)
    config.update(detect.recommend(detection))
    for line in detect.describe(detection):
        stdout.write(f"Detected: {line}\n")
    stdout.write(f"Chosen: {describe_embedding(config)}\n")
    return finish_setup(config, stdout=stdout, stderr=stderr, environ=environ, verify=verify)


def finish_setup(
    config: Mapping[str, str],
    *,
    stdout: TextIO,
    stderr: TextIO,
    environ: Mapping[str, str] | None = None,
    verify: Callable[[Mapping[str, str]], int] | None = None,
) -> int:
    """Embed one probe sentence with the chosen model, then save the choice."""
    from urllib.parse import urlsplit
    from utils.proxy import FastEmbedProxyError

    config = dict(config)
    if urlsplit(config.get('embed_base_url', '')).hostname == 'openrouter.ai' and config.get('embed_api_key'):
        override = (os.environ if environ is None else environ).get('RAG_MCP_EMBED_API_KEY', '').strip()
        if override and override != config['embed_api_key']:
            stderr.write('Unset RAG_MCP_EMBED_API_KEY before saving a different setup key. Nothing was saved.\n')
            return 1
    if verify is not None and has_embedding(config):
        stdout.write("Checking the embedding model...\n")
        stdout.flush()
        try:
            probe_config = dict(config)
            if urlsplit(config.get('embed_base_url', '')).hostname == 'openrouter.ai':
                probe_config['openrouter_api_key'] = resolve_openrouter_embedding_key(
                    {**embedding_config(environ), **config}, environ)
            dimensions = verify(probe_config)
        except FastEmbedProxyError as error:
            print(f"Embedding verification failed. {error} Nothing was saved.", file=stderr)
            return 1
        except Exception:
            stderr.write("Embedding verification failed. Check the model, credentials and provider availability; nothing was saved.\n")
            return 1
        stdout.write(f"\nWorks: {dimensions} dimensions.\n")  # after any download bar, on its own line
    path = update_settings(config, environ)
    stdout.write(f"Saved to {path}\nEmbedding: {describe_embedding(config)}\n")
    return 0
