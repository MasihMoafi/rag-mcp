# Check document rankings with Pyserini

From a checkout with rag and [Pyserini](https://github.com/castorini/pyserini) installed in the same Python environment, run

```bash
python -m evals.pyserini_demo
```

The [example](../evals/pyserini_demo.py) downloads the three documents and four
queries from [Castorini's Pyserini test resources](https://github.com/castorini/pyserini/tree/319c3fd15d6916c0c313dbbbe404367f4584abdc/tests/resources)
under the [Apache 2.0 license](https://github.com/castorini/pyserini/blob/319c3fd15d6916c0c313dbbbe404367f4584abdc/LICENSE.txt).
It runs keyword retrieval in temporary local storage and scores the resulting
document ranking with Pyserini's evaluator. We supplied the judgments by
matching each query word to documents containing it. These four queries check
that identifiers and rankings survive the round trip. They cannot establish
retrieval quality on a research benchmark.

## Use your own collection

Use a fresh workspace name. Each line of the [collection](https://github.com/castorini/pyserini/blob/master/docs/usage-index.md)
must be a JSON object with string fields `id` and `contents`. Each topics
line contains a query identifier, one tab and the query text. Omit headers.
Use unique identifiers without whitespace. The importer refuses more than
500 documents or 200 questions. This excludes the full
[NFCorpus collection](https://github.com/castorini/pyserini/blob/master/docs/experiments-nfcorpus.md).

```bash
python -m rag.trec import study documents.jsonl topics.tsv
```

The command creates a saved workspace and question set. Pass the entire
printed object to the `run_evaluation` tool in a server using the same stores.
This pins both revisions. Retrieval uses the server's configured embedding,
reranking and contextual retrieval providers. Use local settings for private data.

Call `get_evaluation_runs` with the returned batch identifier and the following arguments.

```json
{"workspace_id":"study","batch_id":"<batch_id>","format":"trec"}
```

The `run` field contains six-column TREC text. The first passage from each
document determines its position. The score is reciprocal document rank so
that sorting by score preserves the order. The `empty_queries` field lists
queries with no hits. The export contains identifiers and ranks only.

You can also run the comparison from the terminal. Replace `BATCH_ID` with
the identifier printed by the first command. Keep the same query and document
identifiers in your relevance judgments (`qrels.txt`).

```bash
rag evaluations study --run
python -m rag.trec export study BATCH_ID > run.txt
python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 qrels.txt run.txt
```

Use a judgments file covering exactly the evaluated queries. The `-c` flag
counts judged queries missing from the ranking as zero. If all queries miss,
the run file is empty. Record zero hits instead of feeding an empty file to
the evaluator. Export before saved results expire. Incomplete batches and
missing results produce an error.

For judgments on specific passages, use the [passage scoring walkthrough](retrieval-evaluation.md).
