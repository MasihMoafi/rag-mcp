"""Measure passage retrieval through a persistent MCP server on public project files."""

import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    'docs': ['pyserini', 'retrieval-evaluation', 'VERIFYING', 'ENVIRONMENT', 'MCP', 'observability'],
    'rag': ['execution', 'query', 'workspaces', 'trec', 'evaluation_scores', 'evaluation_sets',
            'evaluation_runs', 'run_results'],
}
# Match an answer-bearing fragment, not just the right file.
LABEL_RULE = 'Labels carry over only when the workspace revision, selected source IDs'
CASES = [
    ('scoring', 'How do I score queries with no hits in Pyserini?', 'counts judged queries missing from the ranking as zero'),
    ('error', 'Where does workspace_unavailable come from?', 'workspace_id does not name an available local workspace'),
    ('paraphrase', 'If I restrict the experiment to fewer files, will my old ratings still count?', LABEL_RULE),
    ('terminology', 'Do evaluation labels carry over when selected sources change?', LABEL_RULE),
    ('retention', 'How long are operational traces kept?', 'seven days or when retaining'),
    ('cancel', 'Does cancelling a tool call guarantee it stops immediately?', 'already running may finish'),
    ('limits', 'Can I import all of NFCorpus into a workspace?', '500 documents or 200 questions'),
    ('tracing', 'How can I disable tracing?', 'dedicated directory or `off` to disable tracing'),
    ('protocol', 'Which protocol versions does the server advertise?', 'The advertised revisions are'),
    ('import', 'What files do I need for trec import?', 'import study documents.jsonl topics.tsv'),
    ('food', 'How long should I bake sourdough bread?', None),
    ('travel', 'Which trains go from Paris to Berlin?', None),
    ('unrelated', 'Which planet has the largest moon?', None),
]


RERANK = dict(RERANKER_TYPE='fastembed', RERANKER_MODEL='Xenova/ms-marco-MiniLM-L-6-v2')
PROFILES = {
    'keyword': dict(EMBED_PROVIDER='none'),
    'hybrid': {},
    'short': dict(CHUNK_SIZE=400, CHUNK_OVERLAP=60),
    'long': dict(CHUNK_SIZE=1400, CHUNK_OVERLAP=200),
    'fusion': dict(RRF_K=5),
    'rerank12': dict(**RERANK, CANDIDATE_K=12),
    'rerank40': dict(**RERANK, CANDIDATE_K=40),
}


def measure(root, corpus, profile):
    env = {key: value for key, value in os.environ.items() if not key.startswith('RAG_MCP_')}
    env.update(RAG_MCP_CONFIG=str(root / 'config.json'), RAG_MCP_DATA_DIR=str(root / 'index'),
               RAG_MCP_WORKSPACE_DIR=str(root / 'workspaces'), RAG_MCP_TRACE_DIR=str(root / 'traces'),
               RAG_MCP_EMBED_PROVIDER='fastembed', RAG_MCP_EMBED_MODEL='BAAI/bge-small-en-v1.5',
               RAG_MCP_RERANKER_TYPE='off', RAG_MCP_CONTEXTUAL_RETRIEVAL='off', RAG_MCP_ANSWER_PROVIDER='off')
    env.update({f"RAG_MCP_{k}": str(v) for k, v in PROFILES[profile].items()})
    requests = [('initialize', {'protocolVersion': '2025-06-18', 'capabilities': {},
                                'clientInfo': {'name': 'eval', 'version': '1'}}),
                ('tools/call', {'name': 'add_workspace_sources', 'arguments': {
                    'workspace_id': 'sample', 'path': str(corpus), 'revision': None}})]
    requests.extend(('tools/call', {'name': 'search_workspace', 'arguments': {
        'workspace_id': 'sample', 'query': query, 'include_content': True}}) for _, query, _ in CASES)
    ranks, times = [], []
    with subprocess.Popen([sys.executable, '-m', 'rag.cli', 'mcp'], cwd=ROOT, env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as server:
        for i, (method, params) in enumerate(requests):
            started = time.monotonic()
            print(json.dumps(dict(jsonrpc='2.0', id=i, method=method, params=params)), file=server.stdin, flush=True)
            response = json.loads(server.stdout.readline())
            elapsed = time.monotonic() - started
            assert response['id'] == i and 'result' in response, response
            if i == 0:
                continue
            result = json.loads(response['result']['content'][0]['text'])
            if 'error' in result:
                raise RuntimeError(result['error'])
            if i == 1:
                assert result['document_count'] == sum(map(len, FILES.values()))
                continue
            name, _, expected = CASES[i - 2]
            hits = result['passages'][:5]
            times.append(elapsed)
            if expected is None:
                print(profile, name, 'passages:', len(hits))
                continue
            rank = next((p['rank'] for p in hits if expected in ' '.join(p['content'].split())), None)
            print(profile, name, 'rank:', rank, 'files:', [p['name'] for p in hits])
            ranks.append(rank)
        server.stdin.close()
        assert server.wait(timeout=30) == 0
    print(profile, 'questions:', len(ranks), 'first:', ranks.count(1), 'top five:', sum(map(bool, ranks)),
          'first search incl. indexing (s):', round(times[0], 3), 'warm median (s):', round(statistics.median(times[1:]), 3))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        corpus = root / 'corpus'
        corpus.mkdir()
        for folder, stems in FILES.items():
            for stem in stems:
                shutil.copy(ROOT / folder / (stem + ('.md' if folder == 'docs' else '.py')), corpus)
        for profile in sys.argv[1:] or ('keyword', 'hybrid'):
            measure(root / profile, corpus, profile)
