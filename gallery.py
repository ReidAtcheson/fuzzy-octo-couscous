"""Utility functions for building sparse matrix galleries.

This module generates two example sparse matrices that both contain a full
random diagonal. The first includes additional entries whose *indices* are
normally distributed around the diagonal. The second adds uniformly sampled
entries within a configurable bandwidth. In both cases the numerical values
are uniformly distributed in the interval ``[-1, 1]``.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import sparse


def _rng(random_state: Optional[int | np.random.Generator]) -> np.random.Generator:
    """Return a NumPy random generator from an int seed or generator."""

    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def gaussian_diagonal_matrix(
    size: int,
    nnz_per_row: int = 5,
    std: float = 1.5,
    random_state: Optional[int | np.random.Generator] = None,
) -> sparse.csr_matrix:
    """Return a sparse matrix with Gaussian-distributed off-diagonal indices.

    Parameters
    ----------
    size:
        Dimension of the resulting square matrix.
    nnz_per_row:
        Desired number of non-zero entries per row, including the diagonal
        entry. This value is capped so it never exceeds the number of columns.
    std:
        Standard deviation for the Gaussian governing column indices around the
        diagonal. Larger values spread the off-diagonal probability mass.
    random_state:
        Optional seed or ``np.random.Generator`` for reproducibility.

    Returns
    -------
    scipy.sparse.csr_matrix
        Sparse matrix with a full diagonal and normally distributed non-zero
        indices around it.
    """

    if size <= 0:
        raise ValueError("size must be positive")
    if nnz_per_row <= 0:
        raise ValueError("nnz_per_row must be positive")
    if std <= 0:
        raise ValueError("std must be positive")

    rng = _rng(random_state)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for row in range(size):
        rows.append(row)
        cols.append(row)
        data.append(rng.uniform(-1.0, 1.0))

        target = min(max(nnz_per_row - 1, 0), size - 1)
        if target == 0:
            continue

        selected: set[int] = {row}
        attempts = 0
        while len(selected) - 1 < target and attempts < 10 * size:
            needed = target - (len(selected) - 1)
            samples = rng.normal(loc=row, scale=std, size=max(needed * 2, 4))
            candidates = np.clip(np.rint(samples).astype(int), 0, size - 1)
            for col in candidates:
                if col in selected:
                    continue
                selected.add(col)
                rows.append(row)
                cols.append(col)
                data.append(rng.uniform(-1.0, 1.0))
                if len(selected) - 1 >= target:
                    break
            attempts += 1

        if len(selected) - 1 < target:
            available = [c for c in range(size) if c not in selected]
            rng.shuffle(available)
            for col in available[: target - (len(selected) - 1)]:
                rows.append(row)
                cols.append(col)
                data.append(rng.uniform(-1.0, 1.0))

    matrix = sparse.coo_matrix((data, (rows, cols)), shape=(size, size))
    return matrix.tocsr()


def uniform_band_matrix(
    size: int,
    bandwidth: int,
    nnz_per_row: int = 5,
    random_state: Optional[int | np.random.Generator] = None,
) -> sparse.csr_matrix:
    """Return a sparse matrix with uniformly distributed non-zeros in a band.

    Parameters
    ----------
    size:
        Dimension of the resulting square matrix.
    bandwidth:
        Maximum distance from the diagonal that off-diagonal entries may take.
        A bandwidth of ``0`` produces a purely diagonal matrix.
    nnz_per_row:
        Desired number of non-zero entries per row, including the diagonal
        entry. The effective number is bounded by the available neighbours in
        the band.
    random_state:
        Optional seed or ``np.random.Generator`` for reproducibility.

    Returns
    -------
    scipy.sparse.csr_matrix
        Sparse matrix with a full diagonal and uniformly distributed entries
        within the specified bandwidth.
    """

    if size <= 0:
        raise ValueError("size must be positive")
    if bandwidth < 0:
        raise ValueError("bandwidth must be non-negative")
    if nnz_per_row <= 0:
        raise ValueError("nnz_per_row must be positive")

    rng = _rng(random_state)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for row in range(size):
        rows.append(row)
        cols.append(row)
        data.append(rng.uniform(-1.0, 1.0))

        start = max(0, row - bandwidth)
        stop = min(size - 1, row + bandwidth)
        candidates = np.array([c for c in range(start, stop + 1) if c != row])
        if candidates.size == 0:
            continue

        target = min(max(nnz_per_row - 1, 0), candidates.size)
        if target == 0:
            continue

        chosen = rng.choice(candidates, size=target, replace=False)
        for col in chosen:
            rows.append(row)
            cols.append(int(col))
            data.append(rng.uniform(-1.0, 1.0))

    matrix = sparse.coo_matrix((data, (rows, cols)), shape=(size, size))
    return matrix.tocsr()


__all__ = [
    "gaussian_diagonal_matrix",
    "uniform_band_matrix",
]
