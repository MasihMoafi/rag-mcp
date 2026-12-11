"""Admission to dense retrieval, before fusion changes the meaning of a score."""

# Calibrated with evals/experiments/bge-relevance; this is a cosine similarity
# for this FastEmbed encoder, not a probability or a threshold for other models.
BGE_SMALL_EN_COSINE_FLOOR = 0.58


def cosine_floor(provider, model, metric):
    if (str(provider).lower() == 'fastembed' and str(model).lower() == 'baai/bge-small-en-v1.5'
            and str(metric).lower() == 'cosine'):
        return BGE_SMALL_EN_COSINE_FLOOR
    return None
