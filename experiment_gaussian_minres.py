#!/usr/bin/env python3
"""Symmetric MINRES experiment with Gaussian sparse matrices."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import LinearOperator, minres

from gallery import gaussian_diagonal_matrix
from precon import (
    NestedDissectionStructure,
    block_gauss_seidel_preconditioner,
    block_jacobi_preconditioner,
    compute_nested_dissection_structure,
    nested_dissection_block_gauss_seidel_preconditioner,
    nested_dissection_block_jacobi_preconditioner,
)


@dataclass
class ExperimentConfig:
    size: int
    std: float
    nnz_per_row: int
    block_size: int
    block_mode: str
    seed: Optional[int]
    tol: float
    maxiter: Optional[int]
    plot_path: Optional[str]
    use_rcm: bool
    spy_path: Optional[str]


@dataclass
class SolverResult:
    label: str
    info: int
    iterations: int
    final_error: float
    history: list[float]


def parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="Run MINRES on a symmetrised system built from a Gaussian sparse matrix.",
    )
    parser.add_argument("--size", type=int, required=True, help="Dimension of the square test matrix.")
    parser.add_argument(
        "--std",
        type=float,
        default=1.5,
        help="Standard deviation for the Gaussian governing off-diagonal indices.",
    )
    parser.add_argument(
        "--nnz-per-row",
        dest="nnz_per_row",
        type=int,
        default=5,
        help="Approximate number of non-zeros per row (including the diagonal).",
    )
    parser.add_argument(
        "--block-size",
        dest="block_size",
        type=int,
        default=4,
        help="Block size for the preconditioners.",
    )
    parser.add_argument(
        "--block-mode",
        choices=("contiguous", "nested-dissection"),
        default="contiguous",
        help="Choose between contiguous blocks or nested-dissection grouping.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed for reproducible randomness.")
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-8,
        help="Relative convergence tolerance passed to MINRES.",
    )
    parser.add_argument(
        "--maxiter",
        type=int,
        default=None,
        help="Optional iteration cap for MINRES.",
    )
    parser.add_argument(
        "--plot",
        dest="plot_path",
        default=None,
        help="Optional output path for a semilogy error history plot (SVG recommended).",
    )
    parser.add_argument(
        "--spy",
        dest="spy_path",
        default=None,
        help="Optional SVG path for a spy plot of the reordered matrix.",
    )
    parser.add_argument(
        "--rcm",
        action="store_true",
        help="Apply a Reverse Cuthill-McKee ordering to the generated matrix before solving.",
    )
    args = parser.parse_args()
    return ExperimentConfig(
        size=args.size,
        std=args.std,
        nnz_per_row=args.nnz_per_row,
        block_size=args.block_size,
        block_mode=args.block_mode,
        seed=args.seed,
        tol=args.tol,
        maxiter=args.maxiter,
        plot_path=args.plot_path,
        use_rcm=args.rcm,
        spy_path=args.spy_path,
    )


def _stack(arrays: Iterable[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.asarray(vec, dtype=float) for vec in arrays])


def _symmetrized_system(matrix: sparse.spmatrix) -> sparse.csr_matrix:
    zero = sparse.csr_matrix(matrix.shape)
    return sparse.bmat(
        [[zero, matrix.transpose()], [matrix, zero]],
        format="csr",
    )


def _maybe_apply_rcm(matrix: sparse.spmatrix, enabled: bool) -> sparse.csr_matrix:
    csr_matrix = matrix.tocsr(copy=False)
    if not enabled:
        csr_matrix.sort_indices()
        return csr_matrix

    permutation = reverse_cuthill_mckee(csr_matrix, symmetric_mode=True)
    permuted = csr_matrix[permutation, :]
    permuted = permuted[:, permutation]
    permuted.sort_indices()
    return permuted


def _apply_nested_dissection_order(
    matrix: sparse.spmatrix,
    structure: NestedDissectionStructure,
) -> tuple[sparse.csr_matrix, NestedDissectionStructure]:
    permutation = np.asarray(structure.ordering, dtype=np.int64)
    csr_matrix = matrix.tocsr(copy=False)
    permuted = csr_matrix[permutation, :]
    permuted = permuted[:, permutation]
    permuted.sort_indices()

    ordered_labels = structure.labels[permutation]
    updated_structure = NestedDissectionStructure(
        labels=ordered_labels,
        parents=structure.parents,
        ordering=structure.ordering,
        inverse_ordering=structure.inverse_ordering,
    )

    return permuted, updated_structure


def _preconditioned_operator(matrix: sparse.spmatrix, base: LinearOperator) -> LinearOperator:
    size = matrix.shape[0]
    matrix_T = matrix.transpose().tocsr()
    doubled = 2 * size

    def matvec(vec: np.ndarray) -> np.ndarray:
        vec = np.asarray(vec, dtype=float)
        top = vec[:size]
        bottom = vec[size:]
        top_result = base.rmatvec(matrix_T @ bottom)
        bottom_result = matrix @ base.matvec(top)
        return _stack((top_result, bottom_result))

    return LinearOperator((doubled, doubled), matvec=matvec, rmatvec=matvec, dtype=float)


def _save_error_plot(results: list[SolverResult], path: str) -> None:
    plt.figure(figsize=(6, 4))
    for result in results:
        iterations = np.arange(1, len(result.history) + 1)
        plt.semilogy(iterations, result.history, marker='o', label=result.label)
    plt.xlabel('Iteration')
    plt.ylabel('Relative error')
    plt.title('MINRES error histories')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, format='svg')
    plt.close()


def _save_spy_plot(matrix: sparse.spmatrix, path: str) -> None:
    plt.figure(figsize=(6, 6))
    plt.spy(matrix, markersize=1)
    plt.title('Spy plot of reordered matrix')
    plt.tight_layout()
    plt.savefig(path, format='svg')
    plt.close()


def run_minres_experiment(config: ExperimentConfig) -> list[SolverResult]:
    rng = np.random.default_rng(config.seed)
    matrix = gaussian_diagonal_matrix(
        config.size,
        nnz_per_row=config.nnz_per_row,
        std=config.std,
        random_state=rng,
    )
    matrix = _maybe_apply_rcm(matrix, config.use_rcm)

    nd_structure = None
    if config.block_mode == "nested-dissection":
        nd_structure = compute_nested_dissection_structure(
            matrix,
            config.block_size,
            random_state=config.seed,
        )
        matrix, nd_structure = _apply_nested_dissection_order(matrix, nd_structure)

    if config.spy_path:
        _save_spy_plot(matrix, config.spy_path)

    x_true = rng.standard_normal(config.size)
    b = matrix @ x_true

    system = _symmetrized_system(matrix)
    rhs = _stack((np.zeros(config.size), b))

    norm_reference = np.linalg.norm(x_true)
    if norm_reference == 0.0:
        norm_reference = 1.0

    def solve(
        label: str,
        operator: sparse.spmatrix | LinearOperator,
        extractor: Callable[[np.ndarray], np.ndarray],
    ) -> SolverResult:
        errors: list[float] = []

        def callback(approx: np.ndarray) -> None:
            approx_x = extractor(approx)
            rel_error = np.linalg.norm(x_true - approx_x) / norm_reference
            errors.append(rel_error)

        solution, info = minres(
            operator,
            rhs,
            rtol=config.tol,
            maxiter=config.maxiter,
            callback=callback,
        )
        approx_x = extractor(solution)
        final_error = np.linalg.norm(x_true - approx_x) / norm_reference
        return SolverResult(
            label=label,
            info=info,
            iterations=len(errors),
            final_error=final_error,
            history=errors,
        )

    size = config.size
    extract_unpreconditioned = lambda vec: np.asarray(vec[:size], dtype=float)
    results: list[SolverResult] = []
    results.append(solve('unpreconditioned', system, extract_unpreconditioned))

    if config.block_mode == "nested-dissection":
        jacobi_base = nested_dissection_block_jacobi_preconditioner(
            matrix,
            config.block_size,
            structure=nd_structure,
        )
    else:
        jacobi_base = block_jacobi_preconditioner(matrix, config.block_size)
    jacobi_operator = _preconditioned_operator(matrix, jacobi_base)

    def extract_jacobi(vec: np.ndarray) -> np.ndarray:
        leading = np.asarray(vec[:size], dtype=float)
        return np.asarray(jacobi_base.matvec(leading), dtype=float)

    results.append(solve('block_jacobi', jacobi_operator, extract_jacobi))

    if config.block_mode == "nested-dissection":
        gauss_seidel_base = nested_dissection_block_gauss_seidel_preconditioner(
            matrix,
            config.block_size,
            structure=nd_structure,
        )
    else:
        gauss_seidel_base = block_gauss_seidel_preconditioner(matrix, config.block_size)
    gauss_operator = _preconditioned_operator(matrix, gauss_seidel_base)

    def extract_gauss(vec: np.ndarray) -> np.ndarray:
        leading = np.asarray(vec[:size], dtype=float)
        return np.asarray(gauss_seidel_base.matvec(leading), dtype=float)

    results.append(solve('block_gauss_seidel', gauss_operator, extract_gauss))

    return results



def main() -> None:
    config = parse_args()
    results = run_minres_experiment(config)

    print("Experiment configuration:")
    print(
        f"  size={config.size}, std={config.std}, nnz_per_row={config.nnz_per_row}, "
        f"block_size={config.block_size}, block_mode={config.block_mode}, tol={config.tol}, maxiter={config.maxiter}"
    )

    for result in results:
        status = "converged" if result.info == 0 else f"stopped(info={result.info})"
        formatted_history = ", ".join(f"{err:.3e}" for err in result.history)
        print(f"\nCase: {result.label}")
        print(f"  status: {status}")
        print(f"  iterations recorded: {result.iterations}")
        print(f"  final relative error: {result.final_error:.3e}")
        print(f"  error history: [{formatted_history}]")

    if config.plot_path:
        _save_error_plot(results, config.plot_path)
        print(f"Saved semilogy plot to {config.plot_path}")

    if config.spy_path:
        print(f"Saved spy plot to {config.spy_path}")


if __name__ == "__main__":
    main()
