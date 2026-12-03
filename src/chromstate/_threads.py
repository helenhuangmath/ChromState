"""Thread control for the tree-model steps (expression ranking, enhancer ranking, transfer).

scikit-learn's histogram gradient boosting runs many very short OpenMP parallel regions.
On the small tables these steps usually see (a few thousand genes), one thread is faster
than four, and a waiting team of threads can lose minutes when the node is busy: the
same command took between 40 s and more than 25 min, and stack dumps of two stalled
runs were both inside the gradient-boosting OpenMP code (debug_120126.txt, E5). Small
tables are therefore fitted and predicted with one OpenMP thread; larger ones keep the
library default.

``CHROMSTATE_MODEL_THREADS`` overrides the choice (an integer; ``0`` means "do not
limit").
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator, Optional

#: number of rows below which the model steps use a single OpenMP thread
SMALL_TABLE_ROWS = 50_000


def model_threads(n_rows: int, n_cols: int = 1) -> Optional[int]:
    """OpenMP threads for a model on an ``n_rows x n_cols`` table; None = no limit."""
    env = os.environ.get("CHROMSTATE_MODEL_THREADS")
    if env is not None and env.strip():
        try:
            n = int(env)
        except ValueError:
            raise ValueError(f"CHROMSTATE_MODEL_THREADS must be an integer, got {env!r}") from None
        return n if n > 0 else None
    return 1 if int(n_rows) < SMALL_TABLE_ROWS else None


@contextmanager
def model_thread_limit(n_rows: int, n_cols: int = 1) -> Iterator[Optional[int]]:
    """Limit OpenMP threads while a model is fitted and used on a table of this size."""
    n = model_threads(n_rows, n_cols)
    if n is None:
        yield None
        return
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # threadpoolctl ships with scikit-learn; without it, no limit
        yield None
        return
    with threadpool_limits(limits=n, user_api="openmp"):
        yield n
