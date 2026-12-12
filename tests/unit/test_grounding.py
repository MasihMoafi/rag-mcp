"""Public answers must resolve their evidence against the actual supplied passages."""

import json
from types import SimpleNamespace

import pytest

from rag import codex_answers, openrouter_pipeline as hosted
from rag.grounding import render_claims
from rag.passage_answers import ABSTENTION, PassageAnswerError, name_cited_sources
from rag.reranking import rerank_documents

PASSAGES = [
    {'name': 'draft.txt', 'content': 'The draft says Tuesday.', 'location': 'L2'},
    {'name': 'final.txt', 'content': 'The release is now Thursday.', 'location': 'L9'},
]


def claim(text, *refs):
    return {'text': text, 'support': [{'passage': i, 'anchor': anchor} for i, anchor in refs]}


def reply(*claims, partial=False):
    return json.dumps({'claims': claims, 'partial': partial})


@pytest.mark.parametrize('provider', ['openrouter', 'codex'])
def test_cited_answer_uses_each_claims_verified_source(monkeypatch, provider):
    def respond(request, config):
        assert request['response_format']['json_schema']['strict']
        raw = reply(claim('Originally Tuesday.', (1, 'draft says Tuesday')),
                    claim('Now Thursday.', (1, 'now Thursday'), (2, 'release is now')))
        return {'choices': [{'finish_reason': 'stop', 'message': {'content': raw}}]}

    monkeypatch.setattr(codex_answers, 'complete', respond)
    monkeypatch.setattr(hosted, '_post', lambda path, request, **kw: respond(request, {}))
    answer = hosted.synthesize_answer('What changed?', PASSAGES, {
        'answer_provider': provider, 'openrouter_api_key': 'fixture', 'cite_sources': True})
    assert name_cited_sources(answer, PASSAGES) == (
        'Originally Tuesday. [1]\nNow Thursday. [2]\n\nSources:\n'
        'draft.txt:\n  [1] location: L2\nfinal.txt:\n  [2] location: L9')


@pytest.mark.parametrize('raw', [
    'Thursday.', reply(claim('Thursday.')), reply(claim('Thursday.', (2, 'Wednesday'))),
    reply(claim('Thursday.', (2, 'final.txt'))), reply(claim('Thursday.', (3, 'The'))),
    reply(claim('Thursday. [99]', (2, 'now Thursday'))), reply(claim('Thursday.', (1, 'day'))),
    reply(claim('Thursday.', (True, 'now Thursday'))),
])
def test_unverified_or_ambiguous_evidence_is_never_published(raw):
    with pytest.raises(PassageAnswerError):
        render_claims(raw, PASSAGES)


def test_missing_number_is_recovered_from_unique_quote_only():
    item = {'text': 'Thursday.', 'support': [{'anchor': 'now Thursday'}]}
    assert render_claims(reply(item), PASSAGES) == 'Thursday. [2]'
    with pytest.raises(PassageAnswerError):
        render_claims(reply(item), PASSAGES + [PASSAGES[1]])


def test_partial_support_and_abstention():
    assert render_claims(reply(), PASSAGES) == ABSTENTION
    text = render_claims(reply(claim('Thursday.', (2, 'now Thursday')), partial=True), PASSAGES)
    assert text.startswith('Thursday. [2]') and 'rest of the question' in text


@pytest.mark.parametrize('model,scores,count', [
    (hosted.COHERE_RERANK_4_FAST, [.07, .06, .05], 0),
    (hosted.COHERE_RERANK_4_FAST, [.67, .14, .13], 3),
    (hosted.COHERE_RERANK_4_FAST, [.13, .04, .02], 3),
    (hosted.COHERE_RERANK_4_FAST, [.07, .06], 2),
    ('different/model', [.07, .06, .05], 3),
])
def test_weak_cluster_screen_is_model_specific(model, scores, count):
    pipeline = SimpleNamespace(reranker_type='openrouter',
                               reranker=SimpleNamespace(model_name=model, predict=lambda pairs: scores))
    docs = [{'content': str(i)} for i in range(len(scores))]
    assert rerank_documents(pipeline, docs, 'query', 5) == docs[:count]


def test_whole_document_points_to_wrapped_quote_and_keeps_repeated_text_ambiguous():
    passage = {'name': 'terms.md', 'location': 'L10-L14',
               'original_content': 'Opening\nTerms\nPay within\nten days.\nTerms'}
    raw = reply(claim('Ten days.', (1, 'Pay within ten days')))
    assert render_claims(raw, [passage], name_sources=True).endswith('location: L12-L13')
    repeated = reply(claim('Terms.', (1, 'Terms')))
    assert render_claims(repeated, [passage], name_sources=True).endswith('location: L10-L14')


@pytest.mark.parametrize('text,anchor', [
    ('The budget is 65 credits.', 'The budget is 40 credits.'),
    ('The meeting is Friday.', 'The meeting is Thursday.'),
    ('Badges are transferable.', 'Badges are not transferable.'),
    ('The rate is 5%.', 'The rate is 15%.'),
    ('The change is 12 degrees.', 'The change is -12 degrees.'),
    ('مهلت ۱۵ روز است.', 'مهلت ۵ روز است.'),
])
def test_real_quote_cannot_back_a_changed_detail(text, anchor):
    # The wrong detail also occurs elsewhere in this document. Only the cited quote counts.
    passage = {'content': anchor + '\nEarlier draft: ' + text}
    with pytest.raises(PassageAnswerError):
        render_claims(reply(claim(text, (1, anchor))), [passage])


@pytest.mark.parametrize('text,anchor', [
    ('The budget is 1,500 credits.', 'Approved budget: 1500 credits.'),
    ('مهلت ۱۵ روز است.', 'مهلت 15 روز است.'),
    ('Badges cannot be shared.', 'Badges are not transferable.'),
    ('The meeting has a new date.', 'The meeting is now Thursday.'),
])
def test_valid_rewording_retains_its_citation(text, anchor):
    answer = render_claims(reply(claim(text, (1, anchor))), [{'content': anchor}])
    assert answer == text + ' [1]'


@pytest.mark.parametrize('content,anchor', [
    ('Forecast: -12 degrees', '12 degrees'),
    ('The price is 42.50 euros', 'The price is 42'),
    ('The fee was 15%', 'fee was 15'),
])
def test_anchor_cannot_cut_a_number(content, anchor):
    with pytest.raises(PassageAnswerError):
        render_claims(reply(claim(anchor, (1, anchor))), [{'content': content}])


def test_claims_cannot_borrow_numbers_from_another_citation():
    sources = [{'content': 'Old limit: 40.'}, {'content': 'New limit: 65.'}]
    old = claim('The old limit was 40.', (1, 'Old limit: 40'))
    new = claim('The new limit is 65.', (2, 'New limit: 65'))
    assert render_claims(reply(old, new), sources) == 'The old limit was 40. [1]\nThe new limit is 65. [2]'
    old['text'] = 'The old limit was 65.'
    with pytest.raises(PassageAnswerError):
        render_claims(reply(old, new), sources)


def overlapping_sources():
    text = 'Context.\nThe renewal period ends Friday.\nDetails.'
    start = text.index('The')
    end = text.index('\nDetails')
    return [
        {'file_path': 'a/terms.txt', 'content': text[:end], 'location': 'L1-L2',
         'start_offset': 0, 'end_offset': end},
        {'file_path': 'a/terms.txt', 'content': text[start:], 'location': 'L2-L3',
         'start_offset': start, 'end_offset': len(text)},
    ]


@pytest.mark.parametrize('provided,expected', [(None, 1), (99, 1), (2, 2)])
def test_overlapping_windows_can_identify_one_source_occurrence(provided, expected):
    support = {'anchor': 'renewal period ends Friday'}
    if provided is not None:
        support['passage'] = provided
    raw = reply({'text': 'Friday.', 'support': [support]})
    answer = render_claims(raw, overlapping_sources(), name_sources=True)
    assert answer == f'Friday. [{expected}]\n\nSources:\nterms.txt:\n  [{expected}] location: L2'


@pytest.mark.parametrize('change', ['same_name', 'different_position', 'no_offsets', 'repeated', 'bad_span'])
def test_overlap_recovery_requires_proof_of_one_occurrence(change):
    passages = overlapping_sources()
    second = passages[1]
    if change == 'same_name':
        second['file_path'] = 'b/terms.txt'
    elif change == 'different_position':
        second['start_offset'] += 100
        second['end_offset'] += 100
    elif change == 'no_offsets':
        del second['start_offset']
    elif change == 'repeated':
        second['content'] += ' The renewal period ends Friday.'
        second['end_offset'] = second['start_offset'] + len(second['content'])
    else:
        second['end_offset'] += 1
    with pytest.raises(PassageAnswerError):
        render_claims(reply(claim('Friday.', (99, 'renewal period ends Friday'))), passages)
