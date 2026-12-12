"""Bind generated claims to text from the current answer's evidence."""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .passage_answers import ABSTENTION, PassageAnswerError

INSTRUCTIONS = (
    "Cite supporting passages for every factual claim. Return JSON with a claims array. "
    "Each claim has text and a nonempty support array. Each support item has the integer passage "
    "number and an anchor copied verbatim from that passage, usually 4 to 12 consecutive words "
    "containing the supporting fact. Use the body, never a filename or location header. "
    "Check all passages, including lower ranks, for each part of the question. Include each "
    "independent fact with its own support. Preserve conflicting evidence and qualifications. "
    "Write no citation numbers or source list in the text. The application adds them. "
    "If only part is supported, give the supported claims and set partial to true. "
    "If no passage addresses any part of the question, return an empty claims array. "
    "Do not cite an abstention."
)


def _object(**fields: dict) -> dict:
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


def claim_format() -> dict:
    support = _object(passage={'type': 'integer'}, anchor={'type': 'string'})
    claim = _object(text={'type': 'string'}, support={'type': 'array', 'minItems': 1, 'items': support})
    schema = _object(claims={'type': 'array', 'items': claim}, partial={'type': 'boolean'})
    return {'type': 'json_schema', 'json_schema': {'name': 'grounded_answer', 'strict': True, 'schema': schema}}


def _rank(item: dict, sources: list[str]) -> int:
    if not isinstance(item, dict) or set(item) not in ({'passage', 'anchor'}, {'anchor'}):
        raise ValueError
    rank, anchor = item.get('passage', 0), item['anchor']
    if type(rank) is not int or not isinstance(anchor, str) or not any(c.isalnum() for c in anchor):
        raise ValueError
    anchor = ' '.join(anchor.split())
    # Do not match fragments of words or numbers such as "5" in "50".
    pattern = re.compile(r'(?<!\w)' + re.escape(anchor) + r'(?!\w)')
    matches = [i for i, body in enumerate(sources, 1) if pattern.search(body)]
    if rank in matches:
        return rank
    # Correct a misnumbered reference only when its text identifies exactly one passage.
    if len(matches) == 1 and len(anchor.split()) >= 2:
        return matches[0]
    raise ValueError


def render_claims(raw: str, passages: Sequence[Mapping[str, Any]]) -> str:
    if raw == ABSTENTION:
        return raw
    sources = [' '.join(str(p.get('original_content') or p.get('content') or '').split()) for p in passages]
    try:
        data = json.loads(raw)
        if (not isinstance(data, dict) or set(data) != {'claims', 'partial'}
                or type(data['partial']) is not bool or not isinstance(data['claims'], list)):
            raise ValueError
        lines = []
        for claim in data['claims']:
            if not isinstance(claim, dict) or set(claim) != {'text', 'support'}:
                raise ValueError
            text, support = claim['text'], claim['support']
            if (not isinstance(text, str) or not text.strip() or re.search(r'\[\d+\]', text)
                    or not isinstance(support, list) or not support):
                raise ValueError
            ranks = dict.fromkeys(_rank(item, sources) for item in support)
            lines.append(text.strip() + ' ' + ' '.join(f'[{rank}]' for rank in ranks))
        if not lines:
            return ABSTENTION
        if data['partial']:
            lines.append('The supplied passages do not answer the rest of the question.')
        return '\n'.join(lines)
    except ValueError as exc:
        raise PassageAnswerError('Could not verify the cited passage text.') from exc
