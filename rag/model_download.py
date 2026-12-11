"""Download FastEmbed files in an isolated process; never run model inference."""
from __future__ import annotations

import sys


def main() -> None:
    kind, model_name, cache_dir = sys.argv[1:]
    if kind == 'embedding':
        from fastembed import TextEmbedding as model_class
    elif kind == 'reranker':
        from fastembed.rerank.cross_encoder import TextCrossEncoder as model_class
    else:
        raise ValueError('Unknown model kind')
    model_class(model_name=model_name, cache_dir=cache_dir, lazy_load=True)


if __name__ == '__main__':
    main()
