"""Retrieve passages and answer questions over an explicit document scope."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import redirect_stdout
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import sys
from typing import Any, cast

from rag import scope as document_scope
from rag import tracing
from rag.engine_runtime import SERVER_SOURCE_SHA256
from rag.index_lifecycle import workspace_scope
from rag.settings import embedding_config, retrieval_config
from rag.workspaces import WorkspaceStore


NO_ANSWER_KEY_NOTE = (
    'Best matching passages (candidate relevance is unverified). For written answers, sign in to Codex '
    'with `codex login` or add an OpenRouter key with `rag key set`:'
)


def _passages_without_answer(passages: list[Mapping[str, Any]]) -> str:
    """Without an answer key, the evidence itself is the result: an agent reads it, a person skims it."""
    from rag.passage_answers import citation_location, citation_name

    blocks: list[str] = []
    for rank, passage in enumerate(passages, 1):
        name = citation_name(passage) or '?'
        location = citation_location(passage, name)
        text = str(passage.get('original_content') or passage.get('content') or '').strip()
        blocks.append(f"[{rank}] {name}{f' ({location})' if location else ''}\n{text}")
    return NO_ANSWER_KEY_NOTE + '\n\n' + '\n\n'.join(blocks)


def _query_failure(stage: str, exc: Exception, advice: str) -> dict[str, str]:
    # Exception messages and provider payloads must never enter logs or traces.
    known = (ValueError, TypeError, RuntimeError, OSError, ImportError, TimeoutError, UnicodeDecodeError)
    error_class = type(exc).__name__ if type(exc) in known else 'OtherError'
    tracing.annotate(failure_stage=stage, failure_class=error_class)
    tracing.fail_current()
    return {'error': f'RAG {stage} failed ({error_class}). {advice} Use rag runs, then rag runs RUN_ID, to inspect local diagnostics.'}


def query_documents(
    query: str,
    doc_path: str = "",
    extensions: list[str] | None = None,
    workspace_id: str = "",
    *, selected_files: list[str] | None = None, all_sources: bool = False,
    cite_sources: bool = False, name_sources: bool = False, retrieval_only: bool = False,
    answer_model: str | None = None, workspace_store: bool = False, source_names: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Run retrieval and optional answer synthesis within a validated scope."""
    tracing.annotate(server_source_sha256_at_startup=SERVER_SOURCE_SHA256)
    tracing.content('query', query)
    query = query.strip() if isinstance(cast(object, query), str) else ""
    if not query:
        return {"error": "query must be a non-empty string"}

    has_path = isinstance(cast(object, doc_path), str) and bool(doc_path.strip())
    has_workspace = isinstance(cast(object, workspace_id), str) and bool(workspace_id.strip())
    if has_path == has_workspace:
        return {"error": "provide exactly one of doc_path or workspace_id; doc_path must name an explicit supported file or scoped folder"}
    normalized_doc_path = ''
    if has_workspace:
        try:
            normalized_doc_path = str(WorkspaceStore().resolve(workspace_id.strip()).resolve())
            tracing.annotate(workspace_id=workspace_id.strip())
        except (ValueError, OSError):
            return {"error": "workspace_id does not name an available local workspace"}
    try:
        if not has_workspace and not workspace_store:
            normalized_doc_path = document_scope.normalize_path(doc_path)
        elif workspace_store:
            normalized_doc_path = doc_path
        if has_workspace or workspace_store:
            scope = document_scope.validate_scope(Path(normalized_doc_path), None, workspace_store=True)
        else:
            scope = document_scope.validate_scope(Path(normalized_doc_path), extensions)
    except ValueError as error:
        # Scope validation owns these actionable messages; provider errors remain sanitized.
        return {'error': str(error)}
    try:
        fetch_doc_path: str | list[str] = normalized_doc_path
        fetch_scope: str | None = None
        notice = ''
        if scope is not None:
            if not scope.files:
                requested = ", ".join(sorted(document_scope.allowed_extensions(extensions)))
                raise ValueError(f"No matching documents ({requested}) found in {normalized_doc_path}")
            fetch_doc_path = list(scope.files)
            # Name the folder so its index survives files being added or removed.
            fetch_scope = normalized_doc_path
        if selected_files is not None:
            validated = set(scope.files) if scope is not None else {normalized_doc_path}
            allowed = document_scope.allowed_extensions(extensions)
            fetch_doc_path = [path for path in selected_files if path in validated
                              and (extensions is None or Path((source_names or {}).get(path, '')).suffix.lower() in allowed)]
            if not fetch_doc_path:
                raise ValueError('No selected workspace sources match the requested extensions.')
            # An index scope must not reuse a full-corpus manifest for a subset.
            fetch_scope = workspace_scope(normalized_doc_path, fetch_doc_path,
                                          complete=all_sources and len(fetch_doc_path) == len(selected_files))
        if not workspace_store and not has_workspace:
            from rag.parsing import OFFICE_EXTENSIONS
            if find_spec('unstructured') is None:
                paths = fetch_doc_path if isinstance(fetch_doc_path, list) else [fetch_doc_path]
                skipped = [path for path in paths if Path(path).suffix.lower() in OFFICE_EXTENSIONS]
                if skipped:
                    notice = f"Skipped {', '.join(skipped)}: install ragmcp-cli[office] to parse these files."
                    if scope is None:
                        return {'error': notice.replace('Skipped ', 'Cannot parse ', 1)}
                    fetch_doc_path = [path for path in paths if path not in skipped]
                    if not fetch_doc_path:
                        return {'error': notice}
        # Keep retrieval diagnostics off the client output stream.
        with redirect_stdout(sys.stderr):
            module = import_module("rag.fetch")
            fetch = getattr(module, "fetchExternalKnowledge", None)
            if not callable(fetch):
                return {"error": "rag.fetch has no fetchExternalKnowledge function"}
            try:
                from rag.query_decomposition import balanced_passages, decompose_query

                facets = decompose_query(query)
                tracing.annotate(facet_count=len(facets))
                if len(facets) == 1:
                    value = fetch(query=facets[0], doc_path=fetch_doc_path, scope=fetch_scope)
                else:
                    groups: list[list[Mapping[str, Any]]] = []
                    for facet in facets:
                        facet_value = fetch(
                            query=facet,
                            doc_path=fetch_doc_path,
                            scope=fetch_scope,
                        )
                        if isinstance(facet_value, list):
                            groups.append(cast(list[Mapping[str, Any]], facet_value))
                    with tracing.span('selection.balance'):
                        value = balanced_passages(groups, limit=max(1, int(retrieval_config()['top_k'])))
                        tracing.passages('selected', value)
            except Exception as exc:
                return _query_failure('retrieval', exc, 'Check the document scope, index and embedding settings.')
        tracing.checkpoint()
        # Older retrieval adapters returned this marker instead of an empty passage list.
        if isinstance(value, str) and value == 'No relevant information found.':
            value = []
        if isinstance(value, str):
            answer = value
        else:
            from rag.openrouter_pipeline import synthesize_answer
            from rag.passage_answers import ABSTENTION, PassageAnswerError, name_cited_sources

            if value and not retrieval_only:
                answer_context = retrieval_config()
                radius = int(answer_context['context_radius'])
                whole = int(answer_context['whole_document_chars'])
                if radius or whole:
                    value = module.expand_answer_context(value, fetch_doc_path, fetch_scope, radius, whole)
            tracing.passages('synthesis_evidence', value)
            if retrieval_only:
                return {'result': 'Retrieval completed.'}
            if not value:
                tracing.annotate(skipped_reason='no_passages')
                return {'result': ABSTENTION + (f'\n\n{notice}' if notice else '')}
            if source_names:
                named_passages: list[Mapping[str, Any]] = []
                for passage in cast(list[Mapping[str, Any]], value):
                    path = str(passage.get('file_path') or passage.get('source'))
                    named_passages.append({**passage, **({'name': source_names[path]} if path in source_names else {})})
                value = named_passages
            from rag.settings import answer_provider

            provider = answer_provider()
            if provider == 'none':
                tracing.annotate(skipped_reason='no_answer_key')
                passages = _passages_without_answer(cast(list[Mapping[str, Any]], value))
                return {'result': passages + (f'\n\n{notice}' if notice else '')}
            try:
                answer = synthesize_answer(
                    query,
                    cast(list[Mapping[str, Any]], value),
                    {**embedding_config(), **retrieval_config(), 'answer_provider': provider, 'cite_sources': cite_sources,
                     **({'answer_model': answer_model} if answer_model is not None else {})},
                )
                if name_sources:
                    answer = name_cited_sources(answer, cast(list[Mapping[str, Any]], value))
            except PassageAnswerError:
                return {'error': 'RAG answer synthesis returned an invalid or unsupported quote.'}
            except Exception as exc:
                return _query_failure('answer synthesis', exc, 'Check the configured OpenRouter model and availability.')
        if not isinstance(cast(object, answer), str) or not answer.strip():
            raise RuntimeError("Answer synthesis returned invalid output.")
        return {"result": answer.strip() + (f'\n\n{notice}' if notice else '')}
    except Exception as exc:
        return _query_failure('query', exc, 'Check the document scope and engine settings.')
