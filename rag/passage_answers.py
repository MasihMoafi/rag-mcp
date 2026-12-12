"""Check quoted anchors and derive their locations from retrieved evidence."""

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


ABSTENTION = "I don't have enough information to answer that question."
_NUMBERS = dict(zip(('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'), range(1, 11)))


class PassageAnswerError(RuntimeError):
    """The answer contains an invalid or unsupported passage selection."""


def selection_limits(query: str) -> tuple[int, int]:
    number = r'(\d+|' + '|'.join(_NUMBERS) + r')'
    count = re.search(r'\b(?:find|select|return|give|provide)\s+' + number + r'\b[^?.]*\bpassages?\b', query, re.I)
    words = re.search(r'\b(?:at most|up to|no more than)\s+' + number + r'\s+words\b', query, re.I)

    def value(match, default):
        text = match[1].lower() if match else ''
        return int(text) if text.isdigit() else _NUMBERS.get(text, default)

    return max(1, min(5, value(count, 2))), max(1, min(10, value(words, 10)))


_MODIFIERS = r'(?:me|us|of|the|a|an|its|their|your|some|any|all|more|other|few|several|short|brief|useful|' \
    r'relevant|key|best|exact|specific|distinct|separate|supporting|direct|original|pdf|printed|source|\d+|' \
    + '|'.join(_NUMBERS) + r')'


def _requested(verbs: str, nouns: str, query: str) -> bool:
    # The noun must be the thing requested, not a word later in a question about something else.
    return bool(re.search(rf'\b(?:{verbs})(?:\s+{_MODIFIERS}){{0,4}}\s+(?:{nouns})\b', query, re.I))


def requests_passages(query: str) -> bool:
    return _requested('which|find|select|return|give|provide', 'passages?', query)


def requests_references(query: str) -> bool:
    """Quotes, pages or sources requested by name; a passage request needs them too."""
    return requests_passages(query) or bool(re.search(r'\bcite\b', query, re.I)) or _requested(
        'which|find|select|return|give|provide|include|add|show|list|state|quote',
        r'quotes?|quotations?|excerpts?|anchors?|citations?|references?|sources|source references?|'
        r'page numbers?|page ranges?|pages', query)


def selection_format(max_passages: int) -> dict:
    fields = {'passage': {'type': 'integer'}, 'anchor': {'type': 'string'},
              'paraphrase': {'type': 'string'}, 'caveat': {'type': 'string'},
              'addresses_request': {'type': 'boolean'}}
    return {'type': 'json_schema', 'json_schema': {
        'name': 'passage_selections', 'strict': True, 'schema': {
            'type': 'object', 'properties': {'selections': {
                'type': 'array', 'maxItems': max_passages, 'items': {
                    'type': 'object', 'properties': fields,
                    'required': list(fields), 'additionalProperties': False}}},
            'required': ['selections'], 'additionalProperties': False}}}


def citation_name(passage: Mapping[str, Any]) -> str:
    """The printable source filename, without its storage path."""
    source = passage.get('name') or passage.get('file_path') or passage.get('source') or ''
    name = Path(str(source).replace('\\', '/')).name
    return name if name.isprintable() else ''


def citation_location(passage: Mapping[str, Any], name: str) -> str:
    """Use only locations a reader can find in the original file."""
    suffix = Path(name).suffix.lower()
    location = str(passage.get('location') or '')
    if suffix == '.pdf':
        if re.fullmatch(r'p\.[1-9]\d*(?:-[1-9]\d*)?', location):
            return location
        page = passage.get('page_number')
        return f'p.{page}' if type(page) is int and page > 0 else ''
    if suffix == '.ipynb':
        return location if re.fullmatch(r'cell [1-9]\d*(?:-[1-9]\d*)?', location) else ''
    if suffix in {'.docx', '.pptx', '.xlsx', '.html', '.json', '.csv'}:
        return ''
    if re.fullmatch(r'L[1-9]\d*(?:-L?[1-9]\d*)?', location):
        return location
    start, end = passage.get('start_line'), passage.get('end_line')
    if type(start) is int and start > 0:
        return f'L{start}-L{end}' if type(end) is int and end > start else f'L{start}'
    return ''


def citation_label(location: str) -> str:
    if location.startswith('L'):
        return f'Source lines: {location}'
    return f'Source location: {location or "unavailable"}'


def cited_ranks(answer: str) -> set[str]:
    """Use the same passage markers for displayed sources and evaluation."""
    return set(re.findall(r'\[([1-9]\d*)\]', answer))


def name_cited_sources(answer: str, passages: Sequence[Mapping[str, Any]]) -> str:
    """Append the file and available location for each passage cited in the answer."""
    cited = cited_ranks(answer)
    groups: dict[tuple[str, str], list[str]] = {}
    for rank, passage in enumerate(passages, 1):
        if str(rank) not in cited:
            continue
        source = str(passage.get('file_path') or passage.get('source') or '')
        name = citation_name(passage)
        if not name:
            continue
        details = []
        heading = str(passage.get('heading') or '').strip()
        if heading and heading.isprintable() and '/' not in heading and '\\' not in heading:
            details.append(f'section: {heading}')
        location = citation_location(passage, name)
        if location:
            details.append(f'location: {location}')
        entry = f'  [{rank}]'
        if details:
            entry += ' ' + ' — '.join(details)
        groups.setdefault((source, name), []).append(entry)
    if not groups:
        return answer
    sources = ['\n'.join([f'{name}:', *entries]) for (_, name), entries in groups.items()]
    return answer + '\n\nSources:\n' + '\n'.join(sources)


def render_selections(answer: str, passages: Sequence[Mapping[str, Any]],
                      evidence: Sequence[str], *, cite_sources: bool,
                      max_passages: int = 2, max_anchor_words: int = 10) -> str:
    try:
        data = json.loads(answer)
        selections = data['selections']
        if set(data) != {'selections'} or not isinstance(selections, list) or len(selections) > max_passages:
            raise ValueError
        rendered = []
        seen = set()
        unsupported_quote = False
        for item in selections:
            if set(item) != {'passage', 'anchor', 'paraphrase', 'caveat', 'addresses_request'}:
                raise ValueError
            if type(item['addresses_request']) is not bool:
                raise ValueError
            if not item['addresses_request']:
                continue
            rank = item['passage']
            if type(rank) is not int or not 1 <= rank <= len(passages):
                raise ValueError
            if any(not isinstance(item[key], str) or not item[key].strip()
                   for key in ('anchor', 'paraphrase', 'caveat')):
                raise ValueError
            anchor = ' '.join(item['anchor'].split())
            sources = [' '.join(str(passage.get('original_content') or passage.get('content') or '').split())
                       for passage in passages]
            punctuation = str.maketrans({'’': "'", '‘': "'", '“': '"', '”': '"'})

            def find(source):
                return source.translate(punctuation).lower().find(anchor.translate(punctuation).lower())

            start = find(sources[rank - 1])
            if start < 0:
                matches = [(index + 1, find(source)) for index, source in enumerate(sources) if find(source) >= 0]
                if len(matches) != 1:
                    unsupported_quote = True
                    continue
                rank, start = matches[0]
            anchor = sources[rank - 1][start:start + len(anchor)]
            # A shorter prefix remains a verbatim quote and respects the word cap.
            anchor = ' '.join(anchor.split()[:max_anchor_words])
            if anchor in seen:
                continue
            seen.add(anchor)
            passage = passages[rank - 1]
            name = citation_name(passage)
            if name.lower().endswith('.pdf'):
                page_parts = re.split(r'\[PDF page ([1-9]\d*)\]\n', evidence[rank - 1])
                pages = [int(page_parts[i]) for i in range(1, len(page_parts), 2)
                         if anchor in ' '.join(page_parts[i + 1].split())]
                if len(set(pages)) == 1:
                    location = f'PDF page {pages[0]}'
                else:
                    location = 'Exact PDF page: unavailable'
                    match = re.search(r'PDF page range: ([0-9]+-[0-9]+)', evidence[rank - 1])
                    if match:
                        location += f' (source range {match[1]})'
            else:
                location = citation_label(citation_location(passage, name))
            reference = f'{name}. {location}' if name else location
            citation = f' [{rank}]' if cite_sources else ''
            rendered.append(
                f'{len(rendered) + 1}. {reference}.\n'
                f'Anchor: “{anchor}”\nParaphrase: {item["paraphrase"].strip()}{citation}\n'
                f'Context: {item["caveat"].strip()}'
            )
        if not rendered:
            if unsupported_quote:
                raise ValueError
            return ABSTENTION
        result = '\n\n'.join(rendered)
        if len(rendered) < max_passages:
            result += f'\n\nThe supplied evidence supports only {len(rendered)} selection(s).'
        return result
    except (ValueError, KeyError, TypeError, IndexError) as error:
        raise PassageAnswerError('Passage synthesis returned invalid or unsupported quoted text.') from error
