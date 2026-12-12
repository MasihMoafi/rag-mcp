"""One orchestration entry point for CLI, MCP, and the paired Studio gateway."""
from __future__ import annotations

from typing import Any

import time
import math
import json
import re
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
import uuid
import hashlib
from filelock import FileLock, Timeout

from rag import tracing
from rag.settings import frozen_settings
from rag.answer_contract import decode_answer_payload
from rag.passage_answers import ABSTENTION
from rag.workspaces import WorkspaceStore
from rag.run_results import RunResultStore


# A query that arrives while another runs waits its turn this long, then reports engine_busy
# (Masih, 28 Oct 2026: accept multiple requests instead of refusing them).
ENGINE_WAIT_SECONDS = 600


@contextmanager
def _engine_lock(path: Path, cancelled: Event | None):
    lock = FileLock(path)
    if cancelled is None:
        with lock.acquire(timeout=ENGINE_WAIT_SECONDS):
            yield
        return
    deadline = time.monotonic() + ENGINE_WAIT_SECONDS
    while True:
        tracing.checkpoint()
        try:
            lock.acquire(timeout=0)
            break
        except Timeout:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            cancelled.wait(min(0.05, remaining))
    try:
        tracing.checkpoint()
        yield
    finally:
        lock.release()


class RunInputError(ValueError):
    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


@contextmanager
def _runtime_manifest_recorded(result):
    """Record the runtime manifest beside the run, not before it.

    A process's first capture reads the Studio bundle (about 1.5 s); in a thread it overlaps
    the search's network waits. The run's result and trace get it however the run ends.
    """
    from rag.provenance import runtime_manifest
    captured = {}

    def capture():
        try:
            captured['value'] = runtime_manifest()
        except Exception:
            pass

    worker = Thread(target=capture, daemon=True)
    worker.start()
    try:
        yield
    finally:
        worker.join()
        if 'value' in captured:
            result['runtime_manifest'] = captured['value']
            tracing.annotate(runtime_manifest_sha256=captured['value']['sha256'])
        else:
            result['runtime_manifest_status'] = 'unavailable'
            tracing.annotate(runtime_manifest_status='unavailable')


def request_fingerprint(query, doc_path='', extensions=None, workspace_id='', source_ids=None, workspace_revision=None, mode='answer', answer_model=None, configuration_revision=None, conversation_id=None, conversation_revision=None):
    payload = [query, doc_path, extensions, workspace_id, source_ids, workspace_revision]
    if mode != 'answer':
        payload.append(mode)
    if answer_model is not None or configuration_revision is not None:
        payload.append({'answer_model': answer_model, 'configuration_revision': configuration_revision})
    if conversation_id is not None:
        payload.append({'conversation_id': conversation_id, 'conversation_revision': conversation_revision})
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


# Text extracted from these formats has its own line breaks, so its lines are not
# lines of the file a reader would open.
_EXTRACTED_TYPES = {'pdf', 'docx', 'html'}


def public_response(result: dict[str, Any]) -> str:
    if result['status'] != 'success':
        return json.dumps({'error': result['error']})
    return json.dumps({'result': result['answer'], **({'reason': result['reason']} if result.get('reason') else {})})


def retrieval_response(result: dict[str, Any], *, include_content: bool = False) -> dict[str, Any]:
    """Project a private retrieval run for a local client or MCP host."""
    if result['status'] != 'success':
        return {'error': result['error'], 'run_id': result['run_id'], 'code': result.get('code')}
    passages = []
    for item in result.get('retrieved_passages', result['evidence']):
        passage = {key: item[key] for key in
                   ('rank', 'source_id', 'name', 'source_type', 'start_offset', 'end_offset')}
        passage['location_verified'] = item.get('location_verified', type(item['start_offset']) is int)
        passage.update({key: item[key] for key in ('start_line', 'end_line') if key in item})
        if include_content:
            passage.update(content=item['content'], score=item['score'])
        passages.append(passage)
    return {'schema_version': 1, 'run_id': result['run_id'],
            'workspace_id': result['workspace_id'],
            'workspace_revision': result['workspace_revision'],
            'configuration_revision': result['configuration_revision'],
            'relevance_status': 'unverified' if passages else 'no_candidates',
            'passage_count': len(passages), 'passages': passages}


def _answer_snapshot(passages, source_paths, selected_files):
    """Keep ordered answer input from this workspace revision, without paths or ranking data."""
    snapshot = []
    selected = set(selected_files or ())
    for rank, passage in enumerate(passages, 1):
        path = str(passage.get('file_path') or passage.get('source') or '')
        source = source_paths.get(path)
        body = passage.get('original_content') or passage.get('content')
        # Dropping just one invalid item would shift all later citation numbers.
        if path not in selected or not source or not isinstance(body, str) or not body:
            return None
        start, end = passage.get('start_offset'), passage.get('end_offset')
        text = source['content']
        if type(start) is int and type(end) is int:
            if not (0 <= start < end <= len(text) and text[start:end].replace('\f', ' ') == body):
                return None
        elif body not in text.replace('\f', ' '):
            return None
        row = {key: passage[key] for key in ('content', 'location', 'heading', 'start_line',
                                             'start_offset', 'end_offset',
                                             'end_line', 'page_number') if key in passage}
        if body != passage.get('content'):
            row['original_content'] = body
        snapshot.append(dict(row, rank=rank, source_id=source['id'], name=source['name']))
    return snapshot


def execute_run(query: str, doc_path: str = "", extensions: list[str] | None = None,
                workspace_id: str = "", *, client: str = "cli", cancelled: Event | None = None,
                run_id: str | None = None, workspace_store: WorkspaceStore | None = None,
                source_ids: list[str] | None = None, workspace_revision: str | None = None,
                result_store: RunResultStore | None = None, mode: str = 'answer',
                answer_model: str | None = None, configuration_revision: str | None = None,
                request_hash_override: str | None = None, save_answer_context: bool = False) -> dict[str, Any]:
    """Public adapters select answer/error; private callers can inspect actual evidence."""
    from rag.query import query_documents

    run_id = run_id or uuid.uuid4().hex
    if request_hash_override is not None and (not isinstance(request_hash_override, str)
            or not re.fullmatch(r'[0-9a-f]{64}', request_hash_override)):
        raise ValueError('Invalid request fingerprint.')
    request_hash = request_hash_override if request_hash_override is not None else request_fingerprint(
        query, doc_path, extensions, workspace_id, source_ids, workspace_revision, mode,
        answer_model, configuration_revision)
    evidence = []
    retrieved_passages = []
    snapshot = None
    source_paths = {}
    selected_files = None
    all_sources = False
    checked = None  # Passages that reached synthesis; None until synthesis starts.
    answer_evidence = None

    def observe(name, passages):
        nonlocal checked, answer_evidence
        if name == 'answer_context' and save_answer_context:
            answer_evidence = _answer_snapshot(passages, source_paths, selected_files)
            return
        if name == 'synthesis_evidence':
            checked = len(passages)
        if name == 'synthesis_evidence' and snapshot is None and mode == 'retrieve':
            # A file or folder search (no workspace): the passages as the index located them.
            retrieved_passages.clear()
            for rank, passage in enumerate(passages, 1):
                path = Path(str(passage.get('file_path') or passage.get('source') or ''))
                text = passage.get('original_content') or passage.get('content')
                if not isinstance(text, str):
                    continue
                score = passage.get('score')
                row = {'rank': rank, 'source_id': None, 'name': str(path), 'source_type': path.suffix.lstrip('.'),
                       'content': text, 'start_offset': None, 'end_offset': None, 'location_verified': False,
                       'score': score if type(score) in (int, float) and math.isfinite(score) else None}
                row.update({key: passage[key] for key in ('start_line', 'end_line')
                            if type(passage.get(key)) is int and passage[key] > 0})
                retrieved_passages.append(row)
            return
        if name != 'synthesis_evidence' or snapshot is None:
            return
        evidence.clear()
        retrieved_passages.clear()
        for rank, passage in enumerate(passages, 1):
            path = passage.get('file_path', passage.get('source'))
            source = source_paths.get(str(path))
            text = passage.get('original_content') or passage.get('content')
            if source is None or not isinstance(text, str):
                continue
            score = passage.get('score')
            row = {'rank': rank, 'source_id': source['id'], 'name': source['name'],
                   'source_type': source['sourceType'], 'content': text,
                   'start_offset': None, 'end_offset': None, 'location_verified': False,
                   'score': score if type(score) in (int, float) and math.isfinite(score) else None}
            content = source['content']
            start, end = passage.get('start_offset'), passage.get('end_offset')
            exact = (type(start) is int and type(end) is int and
                     0 <= start < end <= len(content) and
                     content[start:end].replace('\f', ' ') == text)
            if not exact:
                # Older indexes have only line locations. Never guess when a
                # repeated passage could point at another occurrence.
                normalized = content.replace('\f', ' ')
                line = passage.get('start_line', 0)
                lower = sum(len(part) for part in normalized.splitlines(keepends=True)[:line - 1]) if type(line) is int and line > 0 else 0
                start = normalized.find(text, lower)
                if start < 0:
                    retrieved_passages.append(row)
                    continue
                next_match = normalized.find(text, start + 1)
                if next_match >= 0 and (not line or normalized.count('\n', start, next_match) == 0):
                    retrieved_passages.append(row)
                    continue
                end = start + len(text)
            original = content[start:end]
            # JavaScript source navigation indexes UTF-16 code units.
            browser_start = len(content[:start].encode('utf-16-le')) // 2
            row.update(content=original, start_offset=browser_start,
                       end_offset=browser_start + len(original.encode('utf-16-le')) // 2,
                       location_verified=True)
            if source['sourceType'] not in _EXTRACTED_TYPES:
                # 1-based, inclusive: the lines a coding agent or a person opens the file at.
                row.update(start_line=content.count('\n', 0, start) + 1,
                           end_line=content.count('\n', 0, max(start, end - 1)) + 1)
            retrieved_passages.append(row)
            evidence.append({key: value for key, value in row.items()
                             if key not in ('location_verified', 'start_line', 'end_line')})

    result = {'schema_version': 1, 'run_id': run_id, 'workspace_id': workspace_id or None,
              'workspace_revision': None, 'client': client, 'status': 'error',
              'mode': mode,
              'request_hash': request_hash,
              'answer': None, 'error': None, 'evidence': evidence,
              'retrieved_passages': retrieved_passages}
    try:
        store = workspace_store or WorkspaceStore()
        store.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tracing.execution_context(observe, cancelled), tracing.request_trace(run_id), _engine_lock(store.root / '.execution.lock', cancelled), frozen_settings(), _runtime_manifest_recorded(result):
            tracing.annotate(client=client, workspace_id=workspace_id or None)
            if mode not in {'answer', 'retrieve'}:
                raise RunInputError('Unsupported run mode.', 'invalid_mode')
            tracing.annotate(mode=mode)
            from rag.control import read_config
            result['configuration'] = read_config()
            result['configuration_revision'] = hashlib.sha256(json.dumps(result['configuration'], sort_keys=True).encode()).hexdigest()
            tracing.annotate(configuration_revision=result['configuration_revision'])
            if configuration_revision is not None and configuration_revision != result['configuration_revision']:
                raise RunInputError('Engine settings changed during comparison. Run it again with the current settings.', 'configuration_conflict')
            if answer_model is not None:
                if not isinstance(answer_model, str) or not answer_model.strip() or len(answer_model) > 200 or any(ord(c) < 32 for c in answer_model):
                    raise RunInputError('Invalid answer model.', 'invalid_model')
                result['configuration']['retrieval']['answer_model'] = answer_model
            tracing.annotate(embedding_model=result['configuration']['embedding']['model'],
                             model=result['configuration']['retrieval']['answer_model'],
                             reranker_model=result['configuration']['retrieval']['reranker_model'])
            if workspace_id and doc_path:
                raise RunInputError('provide exactly one of doc_path or workspace_id', 'invalid_scope')
            if workspace_id:
                try:
                    snapshot, root, source_paths = store.local_snapshot(workspace_id)
                    canonical_root = root.resolve()
                    source_paths = {str(canonical_root / Path(path).relative_to(root)): source
                                    for path, source in source_paths.items()}
                except (ValueError, OSError) as exc:
                    raise RunInputError('workspace_id does not name an available local workspace',
                                        'workspace_unavailable') from exc
                if workspace_revision is not None and snapshot['revision'] != workspace_revision:
                    raise RunInputError('Workspace changed. Sync sources before querying.', 'workspace_conflict')
                tracing.annotate(workspace_revision=snapshot['revision'])
                selected_files = list(source_paths)
                if source_ids is not None:
                    requested = set(source_ids)
                    if not requested or not requested.issubset(source['id'] for source in source_paths.values()):
                        raise RunInputError('Select available workspace sources before querying.', 'invalid_sources')
                    selected_files = [path for path, source in source_paths.items() if source['id'] in requested]
                doc_path = str(canonical_root)
                all_sources = len(selected_files) == len(source_paths)
                result['workspace_revision'] = snapshot['revision']
            response = query_documents(
                query, doc_path, extensions,
                selected_files=selected_files, all_sources=all_sources,
                cite_sources=client in ('studio', 'cli', 'mcp'), name_sources=client in ('cli', 'mcp'),
                retrieval_only=mode == 'retrieve', answer_model=answer_model,
                save_answer_context=save_answer_context,
                source_names={path: source['name'] for path, source in source_paths.items()},
            )
            with tracing.span('public.boundary'):
                answer, failed = decode_answer_payload(response)
                tracing.annotate(is_error=failed)
            if failed:
                tracing.fail_current()
                result['error'] = answer
            else:
                result.update(status='success', answer=answer if mode == 'answer' else None)
                if save_answer_context:
                    result['answer_evidence'] = answer_evidence
                # An empty search may also carry a skipped-file notice.
                if mode == 'answer' and checked is not None and (
                    answer == ABSTENTION or (checked == 0 and answer.startswith(ABSTENTION + '\n\n'))
                ):
                    result['reason'] = ("The answer model declined to answer after reviewing "
                                        f"{checked} passage{'s' if checked != 1 else ''}." if checked
                                        else 'Search found no passages in the selected sources.')
            tracing.content('public_result', json.dumps(response))
    except tracing.RunCancelled:
        result.update(status='cancelled', error='Query cancelled.', answer=None)
        evidence.clear()
        retrieved_passages.clear()
    except RunInputError as error:
        result.update(error=str(error), code=error.code)
    except Timeout:
        result.update(error='Another engine query is still running after the wait limit. Retry when it finishes or cancel it.', code='engine_busy')
    except Exception:
        result.update(status='error', error='Query execution failed. Check the local engine diagnostics.', answer=None)
        evidence.clear()
        retrieved_passages.clear()
    try:
        (result_store or RunResultStore()).save(result)
    except (OSError, ValueError):
        result['persistence_error'] = 'Run result could not be saved; the answer is available in this response.'
    return result
