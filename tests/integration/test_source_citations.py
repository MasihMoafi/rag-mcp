"""Real storage/search/reopen checks, without models or external services."""

import fitz
import pytest
import json
from pathlib import Path

from rag import fetch
from rag.core import BM25Index


@pytest.fixture(autouse=True)
def isolated_index(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_MCP_DATA_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("RAG_MCP_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("RAG_MCP_EMBED_PROVIDER", "none")
    monkeypatch.setenv("RAG_MCP_RERANKER_TYPE", "off")
    monkeypatch.setenv("RAG_MCP_CONTEXTUAL_RETRIEVAL", "off")
    fetch.reset_pipelines()
    yield
    fetch.reset_pipelines()


def test_markdown_citations_survive_search_and_reopening(tmp_path):
    source = tmp_path / "chapter.md"
    source.write_text("Preamble.\n\n# Chapter\n\n## Retrieval\n\nCedar retrieval preserves original evidence.\n")
    for _ in range(2):
        result = fetch.fetchExternalKnowledge("Cedar", str(source))[0]
        assert result["file_path"] == str(source)
        assert result["heading"] == "Chapter > Retrieval"
        assert result["location"] == "L5-L7"
        assert (result["start_line"], result["end_line"]) == (5, 7)
        assert result["original_content"] in source.read_text()
        assert source.read_text()[result["start_offset"]:result["end_offset"]] == result["original_content"]
        fetch.reset_pipelines()


def test_notebook_citation_counts_empty_original_cells(tmp_path):
    source = tmp_path / "notes.ipynb"
    source.write_text(json.dumps({"cells": [
        {"cell_type": "code", "source": []},
        {"cell_type": "markdown", "source": "  "},
        {"cell_type": "code", "source": "Cedar = 42", "outputs": [{"text": "JUNK"}]},
    ]}))
    for _ in range(2):
        result = fetch.fetchExternalKnowledge("Cedar", str(source))[0]
        assert result["location"] == "cell 3"
        assert result["original_content"] == "Cedar = 42"
        fetch.reset_pipelines()


@pytest.mark.parametrize('client, provider, query', [
    ('cli', 'off', 'zirconium'),
    ('mcp', 'openrouter', 'zirconium'),
    ('mcp', 'off', 'Which zircons are blue? Where does quartz grow?'),
])
def test_no_hits_give_the_same_refusal_and_reason(client, provider, query, monkeypatch, tmp_path):
    import io
    from rag import cli, openrouter_pipeline, server
    from rag.passage_answers import ABSTENTION

    monkeypatch.setenv('RAG_MCP_TRACE_DIR', str(tmp_path / 'traces'))
    monkeypatch.setenv('RAG_MCP_WORKSPACE_DIR', str(tmp_path / 'workspaces'))
    monkeypatch.setenv('RAG_MCP_ANSWER_PROVIDER', provider)
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-only')
    monkeypatch.setattr(openrouter_pipeline, 'synthesize_answer',
                        lambda *args: pytest.fail('An empty search must not invoke synthesis'))
    source = tmp_path / 'notes.txt'
    source.write_text('Cedar Lantern.')
    if client == 'cli':
        output = io.StringIO()
        assert cli.main(['query', query, '--path', str(source), '--format', 'json'],
                        stdin=io.StringIO(), stdout=output, stderr=io.StringIO()) == 0
        assert json.loads(output.getvalue()) == {'result': ABSTENTION + '\nSearch found no passages in the selected sources.'}
    else:
        assert json.loads(server.query_knowledge_base(query, str(source))) == {
            'result': ABSTENTION, 'reason': 'Search found no passages in the selected sources.'}


def test_html_retrieves_content_without_navigation_or_scripts(tmp_path):
    source = tmp_path / 'guide.html'
    source.write_text('<nav>Decoy navigation</nav>\n<script>Decoy payload</script>\n'
                      '<p>Cedar retrieval preserves evidence.</p>\n')
    for _ in range(2):
        result = fetch.fetchExternalKnowledge('Cedar', str(source))[0]
        assert result['original_content'] == 'Cedar retrieval preserves evidence.'
        assert result['location'] == 'L3'
        assert fetch.fetchExternalKnowledge('Decoy', str(source)) == []
        fetch.reset_pipelines()


def test_pdf_caption_keeps_its_page_after_storage_and_reopen(tmp_path):
    source = tmp_path / 'caption.pdf'
    with fitz.open() as pdf:
        pdf.new_page().insert_text((72, 72), 'Introduction.')
        page = pdf.new_page()
        page.insert_text((72, 72), 'Diagram labels and repeated words.')
        page.insert_text((72, 120), 'Figure 4: Cedar anaphora resolution.')
        pdf.new_page().insert_text((72, 72), 'Juniper neighboring diagram labels.')
        pdf.save(source)
    for _ in range(2):
        caption = fetch.fetchExternalKnowledge('Cedar', str(source))[0]
        assert caption['original_content'] == 'Figure 4: Cedar anaphora resolution.'
        assert caption['location'] == 'p.2'
        assert caption['page_number'] == 2
        neighbor = fetch.fetchExternalKnowledge('Juniper', str(source))[0]
        assert neighbor['location'] == 'p.3'
        assert 'Cedar' not in neighbor['original_content']
        fetch.reset_pipelines()


def test_older_pdf_parser_stamp_rebuilds_into_a_new_generation(tmp_path):
    source = tmp_path / 'caption-upgrade.pdf'
    with fitz.open() as pdf:
        pdf.new_page().insert_text((72, 72), 'Figure 4: Cedar caption.')
        pdf.save(source)
    previous = fetch.get_rag_pipeline_v2(str(source))
    old_directory = Path(previous.config['persist_dir'])
    manifest = old_directory / 'source-manifest.json'
    old_stamp = json.loads(manifest.read_text())
    old_stamp['parsing_version'] = 5
    manifest.write_text(json.dumps(old_stamp))
    fetch.reset_pipelines()
    current = fetch.get_rag_pipeline_v2(str(source))
    new_directory = Path(current.config['persist_dir'])
    assert new_directory != old_directory
    assert old_directory.is_dir()
    assert json.loads(manifest.read_text())['parsing_version'] == 5
    assert json.loads((new_directory/'source-manifest.json').read_text())['parsing_version'] == 9
    assert current.search('Cedar')[0]['location'] == 'p.1'


@pytest.mark.parametrize('extension,location', [('.pdf', 'p.1-2'), ('.ipynb', 'cell 1-2')])
def test_multisegment_passage_cites_its_full_range(tmp_path, extension, location):
    source = tmp_path / ('evidence' + extension)
    if extension == '.pdf':
        with fitz.open() as pdf:
            pdf.new_page().insert_text((72, 72), 'Cedar premise.')
            pdf.new_page().insert_text((72, 72), 'Cedar conclusion.')
            pdf.save(source)
    else:
        source.write_text(json.dumps({'cells': [
            {'cell_type': 'markdown', 'source': 'Cedar premise.'},
            {'cell_type': 'markdown', 'source': 'Cedar conclusion.'},
        ]}))
    for _ in range(2):
        result = fetch.fetchExternalKnowledge('Cedar', str(source))[0]
        assert 'premise' in result['content'] and 'conclusion' in result['content']
        assert result['location'] == location
        assert result['page_number'] == (1 if extension == '.pdf' else 0)
        fetch.reset_pipelines()


def test_same_named_sources_keep_distinct_ids_across_storage_and_fusion(tmp_path):
    corpus = tmp_path / "corpus"
    for name, detail in [("alpha", "Cedar grows in the north."), ("beta", "Cedar grows in the south.")]:
        directory = corpus / name
        directory.mkdir(parents=True)
        (directory / "notes.txt").write_text(detail)
    for _ in range(2):
        pipeline = fetch.get_rag_pipeline_v2([str(path) for path in sorted(corpus.rglob("*.txt"))])
        # Qdrant's lexical arm is rebuilt from this same persisted source cache;
        # LanceDB itself uses its FTS index instead of the in-memory BM25 class.
        documents = json.loads((Path(pipeline.config["persist_dir"]) / "docs.json").read_text())
        lexical_index = BM25Index()
        for document in documents:
            lexical_index.add_document(document)
        lexical = lexical_index.search("Cedar", k=5)
        stored = pipeline.vector_db.search_fts("Cedar", top_k=5)
        assert len({doc["id"] for doc, _score in lexical}) == 2
        assert {doc["id"] for doc in stored} == {doc["id"] for doc, _score in lexical}
        # Feed real stored documents as the dense arm, with controlled ranks;
        # no model is needed to verify fusion identity and score accumulation.
        fused = pipeline._rrf_fusion([(doc, 0.1) for doc in stored], lexical)
        assert len(fused) == 2
        assert len({doc["file_path"] for doc in fused}) == 2
        fetch.reset_pipelines()


def test_pdf_page_citation_survives_search_and_reopening(tmp_path):
    source = tmp_path / "chapter.pdf"
    with fitz.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Introduction.")
        pdf.new_page().insert_text((72, 72), "\n".join(
            ["General background for this chapter."] * 25
            + ["Cedar retrieval preserves source evidence."]
        ))
        pdf.save(source)
    for _ in range(2):
        result = fetch.fetchExternalKnowledge("Cedar", str(source))[0]
        assert result["page_number"] == 2
        assert result["location"] == "p.2"
        assert result["file_path"] == str(source)
        fetch.reset_pipelines()
