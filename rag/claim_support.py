"""Conservative checks for contradictions between a claim and its quoted text."""

import re
import unicodedata

# Keep signs, decimal parts and percentages attached to the value. Treat common
# English and Persian thousands separators as formatting, without parsing floats.
_NUMBER = re.compile(r'(?<!\w)[+−-]?(?:\d{1,3}(?:[,٬]\d{3})+|\d+)(?:[.٫]\d+)?(?:[ \t]*[%٪])?')
_FORMAT = str.maketrans({'−': '-', '٫': '.', '٪': '%', ',': None, '٬': None, ' ': None, '\t': None})
_WEEKDAYS = re.compile(r'\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b')
_NEGATIONS = {'not', 'never'}


def _values(text: str) -> set[str]:
    return {''.join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in value.translate(_FORMAT))
            for value in _NUMBER.findall(text)}


def cuts_number(match: re.Match[str]) -> bool:
    """A quote starting inside a signed value or ending inside a decimal changes the evidence."""
    start, end = match.span()
    return any(m.start() < start < m.end() or m.start() < end < m.end()
               for m in _NUMBER.finditer(match.string))


def check_support(claim: str, quotes: list[str]) -> None:
    """Check only the current claim's anchors. Other passages cannot supply missing facts."""
    evidence = '\n'.join(quotes).casefold()
    claim = claim.casefold()
    if not _values(claim) <= _values(evidence):
        raise ValueError('Unverified numeric value')
    if not set(_WEEKDAYS.findall(claim)) <= set(_WEEKDAYS.findall(evidence)):
        raise ValueError('Unverified weekday')
    # Only flag near-verbatim inversions. In paraphrases negation can be expressed
    # by word choice, so counting negative words alone would reject valid answers.
    if len(quotes) == 1:
        words = re.findall(r'\w+', claim)
        source = re.findall(r'\w+', evidence)
        if bool(_NEGATIONS.intersection(words)) != bool(_NEGATIONS.intersection(source)):
            if [w for w in words if w not in _NEGATIONS] == [w for w in source if w not in _NEGATIONS]:
                raise ValueError('Reversed negation')
