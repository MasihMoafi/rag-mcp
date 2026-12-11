# Weak-match calibration for local BGE retrieval

The public fixture contains two disjoint English scopes of six short documents each.
Each scope has six paraphrased retrieval queries, two invented-word queries and four
fluent queries on unrelated topics. These are small scoped-search regression cases,
not a representative corpus or a guarantee that retained passages answer a question.

The remote workflow uses the production FastEmbed encoder, LanceDB cosine search,
lexical search, fusion and selection with the reranker disabled. For each calibration
query it takes the strongest incorrect vector neighbor. On a grid of hundredths it
balances correct targets admitted against strongest incorrect neighbors rejected and
selects the middle optimal grid point. The workflow evaluates the disjoint scope only
when the shipped floor agrees with that choice. Every positive must rank its target
first, at least one target must require semantic retrieval and every negative must
return zero passages. The report includes all raw cosine scores, lexical candidates,
returned passages, the fixture hash and the version of FastEmbed.

Cosine admission acts on the vector channel. A passage that independently matches the
lexical search can still be returned. Unknown encoders and other distance metrics
retain their existing behavior.

At the fitted floor of 0.58, the first held-out run ranked all six paraphrases
first and rejected the two nonsense queries. Three fluent negatives still returned
passages because the raw identifier field matched only “in” or “on”. The fixture
and fitted floor were frozen for the replay after correcting prose keyword search.

The [recorded replay](result-8deec68.json) ranked 6/6 paraphrases first (all six
required semantic retrieval) and returned no passages for 6/6 irrelevant queries.
The installed CLI also retained the luggage paraphrase and rejected `xyzzy quuxblort`.
Calibration positives and incorrect neighbors overlapped, so this cutoff screens
weak matches; it does not establish that every retained passage answers a query.
