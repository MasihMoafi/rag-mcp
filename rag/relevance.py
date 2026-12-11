"""Admission to dense retrieval, before fusion changes the meaning of a score."""

# Calibrated with evals/experiments/bge-relevance; this is a cosine similarity
# for this FastEmbed encoder, not a probability or a threshold for other models.
BGE_SMALL_EN_COSINE_FLOOR = 0.60


def cosine_floor(provider, model, metric):
    if (provider == 'fastembed' and model == 'BAAI/bge-small-en-v1.5'
            and metric == 'cosine'):
        return BGE_SMALL_EN_COSINE_FLOOR
    return None
