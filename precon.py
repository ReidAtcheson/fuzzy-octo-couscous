"""Block-structured sparse preconditioners built from SciPy factorizations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph, identity
from scipy.sparse.linalg import LinearOperator, SuperLU, eigsh, splu


def _as_csc(matrix: sparse.spmatrix) -> sparse.csc_matrix:
    """Return the matrix in CSC format (copying only when necessary)."""

    return matrix if sparse.isspmatrix_csc(matrix) else matrix.tocsc()


def _validate_inputs(matrix: sparse.spmatrix, block_size: int) -> None:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")


def _lu_linear_operator(factor: SuperLU) -> LinearOperator:
    """Wrap an LU factorisation as a linear operator applying the inverse."""

    shape = factor.shape

    def matvec(x):
        return factor.solve(x)

    def rmatvec(x):
        return factor.solve(x, "T")

    return LinearOperator(shape, matvec=matvec, rmatvec=rmatvec)


@dataclass(frozen=True)
class NestedDissectionStructure:
    """Partition metadata produced by nested-dissection grouping."""

    labels: np.ndarray  # block identifier for each row/column under the current ordering
    parents: np.ndarray  # parent index for each block (shape: (n_blocks,))
    ordering: np.ndarray  # permutation that maps original indices to nested-dissection order
    inverse_ordering: np.ndarray  # inverse permutation mapping nested order back to original


def _make_rng(random_state: Optional[int | np.random.Generator]) -> np.random.Generator:
    return np.random.default_rng(random_state)


def _structural_adjacency(matrix: sparse.spmatrix) -> sparse.csr_matrix:
    csr = matrix.tocsr(copy=False)
    sym = (csr + csr.transpose()).tocsr()
    sym.data[:] = 1.0
    sym.setdiag(0)
    sym.eliminate_zeros()
    return sym


def _fiedler_vector(laplacian: sparse.csr_matrix, rng: np.random.Generator) -> np.ndarray:
    size = laplacian.shape[0]
    if size <= 1 or laplacian.nnz == 0:
        return np.zeros(size, dtype=float)

    if size <= 2:
        dense = laplacian.toarray()
        values, vectors = np.linalg.eigh(dense)
        order = np.argsort(values)
        index = order[1] if size > 1 else order[0]
        return np.asarray(vectors[:, index], dtype=float)

    eps = 1e-8
    try:
        shifted = (laplacian + eps * identity(size, format="csc")).tocsc()
        lu = splu(shifted)
        op_inv = _lu_linear_operator(lu)
        k = 2
        ncv = min(size, max(2 * k + 1, k + 5, 6))
        if ncv <= k:
            ncv = min(size, k + 1)
        values, vectors = eigsh(
            laplacian,
            k=k,
            sigma=0.0,
            which="LM",
            OPinv=op_inv,
            ncv=ncv,
        )
        order = np.argsort(values)
        return np.asarray(vectors[:, order[1]], dtype=float)
    except Exception:
        try:
            dense = laplacian.toarray()
            values, vectors = np.linalg.eigh(dense)
            order = np.argsort(values)
            return np.asarray(vectors[:, order[1]], dtype=float)
        except Exception:
            return rng.standard_normal(size)


def _attempt_split(
    adjacency: sparse.csr_matrix,
    indices: np.ndarray,
    rng: np.random.Generator,
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    size = indices.size
    if size <= 1:
        return False, indices, indices[:0], indices[:0]

    subgraph = adjacency[indices][:, indices]
    laplacian = csgraph.laplacian(subgraph, normed=False)

    fiedler = _fiedler_vector(laplacian, rng)

    median = np.median(fiedler)
    left_mask = fiedler <= median
    right_mask = ~left_mask

    if not left_mask.any() or not right_mask.any():
        ordering = np.argsort(fiedler, kind="mergesort")
        half = size // 2
        left_mask = np.zeros(size, dtype=bool)
        left_mask[ordering[:half]] = True
        right_mask = ~left_mask

    left_idx = np.flatnonzero(left_mask)
    right_idx = np.flatnonzero(right_mask)
    if left_idx.size == 0 or right_idx.size == 0:
        return False, indices, indices[:0], indices[:0]

    cross_from_left = subgraph[left_idx][:, right_idx]
    cross_from_right = subgraph[right_idx][:, left_idx]

    separator_mask = np.zeros(size, dtype=bool)
    if cross_from_left.nnz:
        separator_mask[left_idx[cross_from_left.getnnz(axis=1) > 0]] = True
    if cross_from_right.nnz:
        separator_mask[right_idx[cross_from_right.getnnz(axis=1) > 0]] = True

    child_left_mask = left_mask & ~separator_mask
    child_right_mask = right_mask & ~separator_mask

    separator = indices[separator_mask]
    left_child = indices[child_left_mask]
    right_child = indices[child_right_mask]

    if separator.size == 0 or left_child.size == 0 or right_child.size == 0:
        return False, indices, indices[:0], indices[:0]

    return True, separator, left_child, right_child


def compute_nested_dissection_structure(
    matrix: sparse.spmatrix,
    leaf_size: int,
    *,
    random_state: Optional[int | np.random.Generator] = None,
) -> NestedDissectionStructure:
    """Compute a nested-dissection grouping for the structural pattern of ``matrix``."""

    _validate_inputs(matrix, leaf_size)
    adjacency = _structural_adjacency(matrix)
    count = adjacency.shape[0]
    labels = np.empty(count, dtype=np.int32)
    parents: list[int] = []

    rng = _make_rng(random_state)
    next_block = 0

    def assign(indices: np.ndarray, parent: int) -> None:
        nonlocal next_block
        size = indices.size
        if size == 0:
            return

        subgraph = adjacency[indices][:, indices]

        if size <= leaf_size or subgraph.nnz == 0:
            block_id = next_block
            next_block += 1
            parents.append(parent)
            labels[indices] = block_id
            return

        components, comp_labels = csgraph.connected_components(subgraph, directed=False)
        if components > 1:
            for comp_id in range(components):
                assign(indices[comp_labels == comp_id], parent)
            return

        success, separator, left_child, right_child = _attempt_split(adjacency, indices, rng)
        if not success:
            block_id = next_block
            next_block += 1
            parents.append(parent)
            labels[indices] = block_id
            return

        block_id = next_block
        next_block += 1
        parents.append(parent)
        labels[separator] = block_id

        assign(left_child, block_id)
        assign(right_child, block_id)

    assign(np.arange(count, dtype=np.int32), -1)

    ordering = np.argsort(labels, kind="mergesort")
    inverse = np.empty_like(ordering)
    inverse[ordering] = np.arange(count)

    return NestedDissectionStructure(
        labels=labels,
        parents=np.asarray(parents, dtype=np.int32),
        ordering=ordering.astype(np.int32),
        inverse_ordering=inverse.astype(np.int32),
    )


def _ancestor_sets(parents: np.ndarray) -> list[set[int]]:
    ancestor_sets: list[set[int]] = []
    for node in range(parents.size):
        chain: set[int] = set()
        current = node
        while current != -1:
            chain.add(current)
            current = parents[current]
        ancestor_sets.append(chain)
    return ancestor_sets


def nested_dissection_block_jacobi_preconditioner(
    matrix: sparse.spmatrix,
    leaf_size: int,
    *,
    structure: Optional[NestedDissectionStructure] = None,
    random_state: Optional[int | np.random.Generator] = None,
    permc_spec: str = "NATURAL",
    diag_pivot_thresh: Optional[float] = None,
) -> LinearOperator:
    """Block Jacobi preconditioner using nested-dissection groupings."""

    if structure is None:
        structure = compute_nested_dissection_structure(
            matrix,
            leaf_size,
            random_state=random_state,
        )

    coo = sparse.coo_matrix(matrix)
    row_blocks = structure.labels[coo.row]
    col_blocks = structure.labels[coo.col]
    mask = row_blocks == col_blocks
    filtered = sparse.coo_matrix((coo.data[mask], (coo.row[mask], coo.col[mask])), shape=coo.shape)

    factor = splu(
        _as_csc(filtered),
        permc_spec=permc_spec,
        diag_pivot_thresh=diag_pivot_thresh if diag_pivot_thresh is not None else 1.0,
    )
    return _lu_linear_operator(factor)


def nested_dissection_block_gauss_seidel_preconditioner(
    matrix: sparse.spmatrix,
    leaf_size: int,
    *,
    structure: Optional[NestedDissectionStructure] = None,
    random_state: Optional[int | np.random.Generator] = None,
    permc_spec: str = "NATURAL",
    diag_pivot_thresh: Optional[float] = None,
) -> LinearOperator:
    """Block Gauss-Seidel preconditioner retaining ancestor couplings."""

    if structure is None:
        structure = compute_nested_dissection_structure(
            matrix,
            leaf_size,
            random_state=random_state,
        )

    ancestors = _ancestor_sets(structure.parents)
    coo = sparse.coo_matrix(matrix)
    row_blocks = structure.labels[coo.row]
    col_blocks = structure.labels[coo.col]
    mask = np.fromiter(
        (col_blocks[idx] in ancestors[row_blocks[idx]] for idx in range(coo.nnz)),
        dtype=bool,
        count=coo.nnz,
    )

    filtered = sparse.coo_matrix((coo.data[mask], (coo.row[mask], coo.col[mask])), shape=coo.shape)

    factor = splu(
        _as_csc(filtered),
        permc_spec=permc_spec,
        diag_pivot_thresh=diag_pivot_thresh if diag_pivot_thresh is not None else 1.0,
    )
    return _lu_linear_operator(factor)


def block_jacobi_preconditioner(
    matrix: sparse.spmatrix,
    block_size: int,
    *,
    permc_spec: str = "NATURAL",
    diag_pivot_thresh: Optional[float] = None,
) -> LinearOperator:
    """Return a block Jacobi preconditioner based on ``splu``.

    The input matrix is partitioned into contiguous square blocks of size
    ``block_size`` along the diagonal (the last block may be smaller). All
    entries outside these diagonal blocks are discarded before computing the
    LU factorisation. The resulting preconditioner applies the inverse of this
    block-diagonal approximation.
    """

    _validate_inputs(matrix, block_size)

    coo = sparse.coo_matrix(matrix)
    row_blocks = coo.row // block_size
    col_blocks = coo.col // block_size
    mask = row_blocks == col_blocks
    filtered = sparse.coo_matrix((coo.data[mask], (coo.row[mask], coo.col[mask])), shape=coo.shape)

    factor = splu(
        _as_csc(filtered),
        permc_spec=permc_spec,
        diag_pivot_thresh=diag_pivot_thresh if diag_pivot_thresh is not None else 1.0,
    )
    return _lu_linear_operator(factor)


def block_gauss_seidel_preconditioner(
    matrix: sparse.spmatrix,
    block_size: int,
    *,
    permc_spec: str = "NATURAL",
    diag_pivot_thresh: Optional[float] = None,
) -> LinearOperator:
    """Return a block Gauss-Seidel preconditioner factorised via ``splu``.

    The matrix is reduced to its block lower-triangular portion defined by
    ``block_size``. Entire diagonal blocks are preserved, and all blocks below
    the diagonal are retained, while blocks above the diagonal are discarded.
    """

    _validate_inputs(matrix, block_size)

    coo = sparse.coo_matrix(matrix)
    row_blocks = coo.row // block_size
    col_blocks = coo.col // block_size
    mask = col_blocks <= row_blocks
    filtered = sparse.coo_matrix((coo.data[mask], (coo.row[mask], coo.col[mask])), shape=coo.shape)

    factor = splu(
        _as_csc(filtered),
        permc_spec=permc_spec,
        diag_pivot_thresh=diag_pivot_thresh if diag_pivot_thresh is not None else 1.0,
    )
    return _lu_linear_operator(factor)


__all__ = [
    "NestedDissectionStructure",
    "compute_nested_dissection_structure",
    "nested_dissection_block_jacobi_preconditioner",
    "nested_dissection_block_gauss_seidel_preconditioner",
    "block_jacobi_preconditioner",
    "block_gauss_seidel_preconditioner",
]
