"""Admission to dense retrieval, before fusion changes the meaning of a score."""

# Calibrated with evals/experiments/bge-relevance; this is a cosine similarity
# for this FastEmbed encoder, not a probability or a threshold for other models.
BGE_SMALL_EN_COSINE_FLOOR = 0.58


def cosine_floor(provider, model, metric):
    if (str(provider).lower() == 'fastembed' and str(model).lower() == 'baai/bge-small-en-v1.5'
            and str(metric).lower() == 'cosine'):
        return BGE_SMALL_EN_COSINE_FLOOR
    return None


def dense_admission_floor(provider, model, metric, ranked, has_keywords):
    """Raise the BGE floor for a flat cluster of weak semantic-only neighbors."""
    floor = cosine_floor(provider, model, metric)
    # Keep the small-scope calibration when fewer than ten neighbors are available.
    if floor is None or has_keywords or len(ranked) < 10:
        return floor
    # The strongest incorrect neighbor in the calibration scope scored 0.612.
    # Within this overlap band, allow one runner-up (e.g. overlapping chunks)
    # but require separation from the third result.
    ceiling = 0.62
    peak = ranked[0][1]
    if peak < ceiling and peak - ranked[2][1] < ceiling - floor:
        return ceiling
    return floor
