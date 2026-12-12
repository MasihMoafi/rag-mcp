"""Bind generated claims to text from the current answer's evidence."""

from collections import defaultdict
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .claim_support import check_support, cuts_number
from .passage_answers import ABSTENTION, PassageAnswerError, name_cited_sources

INSTRUCTIONS = (
    "Cite supporting passages for every factual claim. Return JSON with a claims array. "
    "Each claim has text and a nonempty support array. Each support item has the integer passage "
    "number and an anchor copied verbatim from that passage, usually 4 to 12 consecutive words "
    "containing the supporting fact. Use the body, never a filename or location header. "
    "Check all passages, including lower ranks, for each part of the question. Include each "
    "independent fact with its own support. Preserve conflicting evidence and qualifications. "
    "Include all stated numeric values, weekdays and negations in each claim's own anchors. "
    "Keep the original units and numeric notation. Do not invent totals or conversions. "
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


def _same_occurrence(pattern, ranks, sources, passages):
    """Two overlapping windows can show the same quote at one absolute source position."""
    positions = set()
    for rank in ranks:
        passage, text = passages[rank - 1], sources[rank - 1]
        source = passage.get('file_path') or passage.get('source_id')
        start, end = passage.get('start_offset'), passage.get('end_offset')
        if (not isinstance(source, str) or not source or type(start) is not int or start < 0
                or type(end) is not int or end - start != len(text)):
            return False
        for match in pattern.finditer(text):
            if cuts_number(match):
                return False
            positions.add((source, start + match.start(), start + match.end()))
            if len(positions) > 1:
                return False
    return len(positions) == 1


def _reference(item: dict, sources: list[str], passages) -> tuple[int, re.Match[str] | None]:
    if not isinstance(item, dict) or set(item) not in ({'passage', 'anchor'}, {'anchor'}):
        raise ValueError
    rank, anchor = item.get('passage', 0), item['anchor']
    if type(rank) is not int or not isinstance(anchor, str) or not any(c.isalnum() for c in anchor):
        raise ValueError
    # Match wrapped lines, but never a fragment such as "5" in "50".
    phrase = r'\s+'.join(map(re.escape, anchor.split()))
    pattern = re.compile(r'(?<!\w)' + phrase + r'(?!\w)')
    if not 1 <= rank <= len(sources) or not pattern.search(sources[rank - 1]):
        matches = [i for i, body in enumerate(sources, 1) if pattern.search(body)]
        if not matches or len(anchor.split()) < 2:
            raise ValueError
        if len(matches) > 1 and not _same_occurrence(pattern, matches, sources, passages):
            raise ValueError
        rank = matches[0]
    occurrences = pattern.finditer(sources[rank - 1])
    first = next(occurrences)
    if cuts_number(first):
        raise ValueError
    return rank, first if next(occurrences, None) is None else None


def _located(passage, matches):
    """Narrow line ranges only when every quote has a unique position in the passage."""
    location = re.fullmatch(r'L([1-9]\d*)-L?([1-9]\d*)', str(passage.get('location', '')))
    if not location or not matches or None in matches:
        return passage
    start, end = map(int, location.groups())
    body = matches[0].string
    if start + body.count('\n') != end:
        return passage
    first = start + body.count('\n', 0, min(m.start() for m in matches))
    last = start + body.count('\n', 0, max(m.end() for m in matches))
    return {**passage, 'location': f'L{first}-L{last}' if last > first else f'L{first}'}


def render_claims(raw: str, passages: Sequence[Mapping[str, Any]], *, name_sources: bool = False) -> str:
    if raw == ABSTENTION:
        return raw
    sources = [str(p.get('original_content') or p.get('content') or '') for p in passages]
    references = defaultdict(list)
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
            ranks = {}
            for item in support:
                rank, match = _reference(item, sources, passages)
                references[rank].append(match)
                ranks[rank] = None
            check_support(text, [item['anchor'] for item in support])
            lines.append(text.strip() + ' ' + ' '.join(f'[{rank}]' for rank in ranks))
        if not lines:
            return ABSTENTION
        if data['partial']:
            lines.append('The supplied passages do not answer the rest of the question.')
        answer = '\n'.join(lines)
        if name_sources:
            located = [_located(p, references.get(i)) for i, p in enumerate(passages, 1)]
            return name_cited_sources(answer, located)
        return answer
    except ValueError as exc:
        raise PassageAnswerError('Could not verify the cited passage text.') from exc
