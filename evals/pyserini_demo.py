"""Check rag rankings on Castorini's tiny collection with Pyserini's trec_eval."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen


SAMPLE = ('https://raw.githubusercontent.com/castorini/pyserini/'
          '319c3fd15d6916c0c313dbbbe404367f4584abdc/tests/resources/')
# Our judgments: literal whole-word matches for each of the four sample queries.
RELEVANT = {'1': ['doc2', 'doc3'], '2': ['doc1'], '3': ['doc1', 'doc2'], '4': ['doc3']}


def main():
    with tempfile.TemporaryDirectory(prefix='rag-pyserini-') as directory:
        root = Path(directory)
        env = {key: value for key, value in os.environ.items() if not key.startswith('RAG_MCP_')}
        env.update(RAG_MCP_CONFIG=str(root / 'config.json'), RAG_MCP_DATA_DIR=str(root / 'index'),
                   RAG_MCP_WORKSPACE_DIR=str(root / 'workspaces'), RAG_MCP_TRACE_DIR=str(root / 'traces'),
                   RAG_MCP_EMBED_PROVIDER='none', RAG_MCP_RERANKER_TYPE='off',
                   RAG_MCP_CONTEXTUAL_RETRIEVAL='off', RAG_MCP_ANSWER_PROVIDER='off')
        for path in ('sample_collection_jsonl/documents.jsonl', 'sample_queries.tsv'):
            with urlopen(SAMPLE + path, timeout=20) as response:
                (root / Path(path).name).write_bytes(response.read())
        qrels = root / 'qrels.txt'
        qrels.write_text(''.join(f'{qid} 0 {doc} 1\n' for qid, docs in RELEVANT.items() for doc in docs))

        def run(*command):
            return subprocess.check_output(command, env=env, text=True, timeout=60)

        run(sys.executable, '-m', 'rag.trec', 'import', 'demo', root / 'documents.jsonl', root / 'sample_queries.tsv')
        batch = json.loads(run(sys.executable, '-m', 'rag.cli', 'evaluations', 'demo', '--run', '--json'))
        ranking = root / 'run.txt'
        ranking.write_text(run(sys.executable, '-m', 'rag.trec', 'export', 'demo', batch['batch_id']))
        print(ranking.read_text())
        jar = env.get('PYSERINI_EVAL_JAR')
        evaluator = ['java', '-cp', jar, 'trec_eval'] if jar else [sys.executable, '-m', 'pyserini.eval.trec_eval']
        score = run(*evaluator, '-c', '-m', 'ndcg_cut.10', qrels, ranking)
        print(score)
        if not any(line.split() == ['ndcg_cut_10', 'all', '1.0000'] for line in score.splitlines()):
            raise SystemExit('Expected full coverage of the literal matches in the four sample queries.')


if __name__ == '__main__':
    main()
