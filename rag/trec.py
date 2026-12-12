"""Exchange local Pyserini collections and ranked document runs."""

import argparse
import json
from pathlib import Path
from typing import Any

from rag.evaluation_runs import EvaluationRunStore
from rag.evaluation_sets import MAX_QUESTIONS, EvaluationSetStore
from rag.run_results import RunResultStore
from rag.workspaces import WorkspaceStore


def _identifier(value: object) -> str:
    if not isinstance(value, str) or not value.isprintable() or not value or any(c.isspace() for c in value):
        raise ValueError('TREC identifiers must be nonempty strings without whitespace or control characters.')
    return value


def import_collection(workspace: str, corpus: Path, topics: Path) -> dict[str, str]:
    """Create a fresh workspace, preserving external identifiers for qrels."""
    store = WorkspaceStore()
    documents = []
    size = 0
    with corpus.open(encoding='utf-8') as stream:
        for line in stream:
            if len(documents) >= store.max_documents:
                raise ValueError(f'Collection exceeds the {store.max_documents}-document limit.')
            record = json.loads(line)
            if not isinstance(record, dict) or not isinstance(record.get('contents'), str):
                raise ValueError('Expected one JSON object with id and text contents per line.')
            identifier = _identifier(record.get('id'))
            size += len(record['contents'].encode('utf-8'))
            if size > store.max_total_bytes:
                raise ValueError('Collection exceeds workspace storage limits.')
            documents.append({'id': identifier, 'name': identifier + '.txt',
                              'sourceType': 'text', 'content': record['contents']})
    questions = []
    with topics.open(encoding='utf-8') as stream:
        for line in stream:
            if len(questions) >= MAX_QUESTIONS:
                raise ValueError(f'Supply at most {MAX_QUESTIONS} topics.')
            identifier, _, question = line.rstrip('\r\n').partition('\t')
            questions.append({'id': _identifier(identifier), 'question': question})
    if not documents or not questions:
        raise ValueError('Supply at least one document and one question.')
    EvaluationSetStore.prepare(workspace, questions)
    snapshot = store.replace(workspace, workspace, documents, expected_revision=None)
    saved = EvaluationSetStore(store).replace(workspace, questions, expected_revision=None)
    return {'workspace_id': workspace, 'workspace_revision': snapshot['revision'], 'question_revision': saved['revision']}


def export_run(workspace: str, batch_id: str) -> dict[str, Any]:
    """Keep the first occurrence of each document and encode its rank as a decreasing score."""
    batch = EvaluationRunStore().get(workspace, batch_id)
    if batch['status'] != 'success' or len(batch['questions']) != len(batch['rows']):
        raise ValueError('Export requires a completed evaluation.')
    results = RunResultStore()
    sources = set(batch['source_ids'])
    lines = []
    empty = []
    for row in batch['rows']:
        qid = _identifier(row['question_id'])
        result = results.read(row['run_id'])
        if (row['status'] != 'success' or not result or result.get('status') != 'success'
                or result.get('workspace_id') != workspace
                or result.get('workspace_revision') != batch['workspace_revision']
                or result.get('configuration_revision') != batch['configuration_revision']):
            raise ValueError('Saved evaluation results are missing or inconsistent.')
        passages = result.get('retrieved_passages')
        if not isinstance(passages, list):
            raise ValueError('Saved retrieval rankings are unavailable.')
        seen = set()
        for position, passage in enumerate(passages, 1):
            if not isinstance(passage, dict) or passage.get('rank') != position:
                raise ValueError('Invalid saved passage ranking.')
            source = _identifier(passage.get('source_id'))
            if source not in sources:
                raise ValueError('Ranked document is outside the evaluation sources.')
            if source not in seen:
                seen.add(source)
                rank = len(seen)
                lines.append(f'{qid} Q0 {source} {rank} {1 / rank:.12g} rag-mcp\n')
        if not seen:
            empty.append(qid)
    return {'batch_id': batch_id, 'run': ''.join(lines), 'empty_queries': empty}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest='command')
    load = commands.add_parser('import')
    load.add_argument('workspace')
    load.add_argument('corpus', type=Path)
    load.add_argument('topics', type=Path)
    export = commands.add_parser('export')
    export.add_argument('workspace')
    export.add_argument('batch_id')
    try:
        args = parser.parse_args()
        if args.command == 'import':
            print(json.dumps(import_collection(args.workspace, args.corpus, args.topics)))
        else:
            print(export_run(args.workspace, args.batch_id)['run'], end='')
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
