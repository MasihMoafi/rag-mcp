"""Independent workspace with code, short policies and everyday prose."""

import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]


def validation_corpus(corpus):
    for stem in ('keys', 'ingestion', 'cli_agents', 'formats', 'chunking', 'tracing'):
        shutil.copy(ROOT / 'rag' / f'{stem}.py', corpus)
    cases = [
        ('timeout', 'How long does checking the OpenRouter key wait?', 'urlopen(request, timeout=20)'),
        ('mask', 'Which part of my saved key is visible?', 'key[-4:]'),
        ('location', 'How does locate_chunk label a notebook cell?', 'else "cell "'),
        ('formats', 'Which spreadsheet formats can I index?', "'.xlsx'"),
        ('overlap', 'Can chunk overlap exceed chunk size?', '0 <= chunk_overlap < chunk_size'),
        ('agents', 'Which environment variables are safe for agent integration?', '_SAFE_ENV ='),
    ]
    examples = json.loads((ROOT / 'evals/experiments/bge-relevance/cases.json').read_text())['held_out']
    passages = examples['passages']
    for i, passage in enumerate(passages):
        (corpus / f'guide{i}.txt').write_text(passage)
    for i, (query, target) in enumerate(examples['queries']):
        cases.append((f'guide{i}', query, None if target is None else passages[target]))
    fixtures = ROOT / 'evals/benchmarks/fixtures'
    for line in (fixtures / 'documents.jsonl').read_text().splitlines():
        doc = json.loads(line)
        (corpus / (doc['key'] + '.txt')).write_text(doc['body'])
    for line in (fixtures / 'questions.jsonl').read_text().splitlines():
        item = json.loads(line)
        cases.append((item['group'], item['prompt'], item['answer']))
    cases.extend([
        ('weather', 'What is the average winter temperature in Oslo?', None),
        ('paint', 'How do I remove oil paint from linen?', None),
        ('rail', 'When does the last train depart for Lisbon?', None),
    ])
    return cases


def transfer_corpus(corpus):
    """Plain-language requests mixed with unfamiliar source files and shared vocabulary."""
    for stem in ('settings', 'index_config', 'fetch', 'reranking', 'parsers/text'):
        shutil.copy(ROOT / 'rag' / f'{stem}.py', corpus)
    examples = [
        ('How late can a visitor arrive?', 'Guest admission ends at half past four, even on weekends.'),
        ('Can I get my money back for unused tickets?', 'Refunds for unredeemed passes require the purchase receipt.'),
        ('Where can I lock up my bike?', 'Cycle parking is beside the south entrance.'),
        ('What happens to parcels nobody collects?', 'Unclaimed packages go back to the sender after ten days.'),
        ('Who is in charge of restoring backups?', 'The continuity team owns recovery from archived snapshots.'),
        ('What if my train is delayed?', 'Late rail arrivals may exchange a seat reservation at the station.'),
        ('When does a temporary login stop working?', 'Guest credentials expire at midnight on Friday.'),
        ('How many times can I change my booking?', 'Each reservation permits two amendments without a fee.'),
    ]
    cases = []
    for i, (query, passage) in enumerate(examples):
        (corpus / f'note{i}.txt').write_text(passage)
        cases.append((f'note{i}', query, passage))
    cases.extend([
        ('config', 'Where is RAG_MCP_CHUNK_OVERLAP set?', 'RAG_MCP_CHUNK_OVERLAP'),
        ('weight', 'What weights does rank fusion use?', 'ensemble_weights'),
        ('glacier', 'How quickly do glaciers move?', None),
        ('books', 'When is the annual book fair?', None),
        ('fruit', 'How can I remove stains from blueberries?', None),
        ('poetry', 'Poetic meter in ancient Greek drama', None),
        ('clouds', 'What type of clouds produce hail?', None),
        ('nonsense', 'trazzle flomquat', None),
    ])
    return cases
