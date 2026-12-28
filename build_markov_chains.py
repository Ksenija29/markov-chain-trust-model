"""Calculate and save the Markov chain for one set of model parameters.

Place the model implementation containing make_transition_matrix_fast_memory
beside this file as ABMCM.py. From a terminal, run a small example with

    python build_markov_chains.py 4 4 2 1 2

The five numbers are n, k, a, b and p, in that order. By default, results go
in data/markov_chain_results next to this script. Use --output-dir to choose
another location. Relative overrides start in the current working directory.
Use --overwrite to replace existing results.
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, save_npz

import ABMCM


BASE_DIR = Path(__file__).resolve().parent / "data" / "markov_chain_results"


def nkabp_tag(n, k, a, b, p):
    """Use the same parameter order in all three filenames."""
    return f"{n}_{k}_{a}_{b}_{p}"


def get_paths(n, k, a, b, p, base_dir=BASE_DIR):
    """Return the paths for the matrix, stationary vector and macrostate list."""
    base_dir = Path(base_dir)
    tag = nkabp_tag(n, k, a, b, p)
    return (
        base_dir / f"P_{tag}.npz",
        base_dir / f"pi_{tag}.npy",
        base_dir / f"states_{tag}.npy",
    )


def chain_already_saved(n, k, a, b, p, base_dir=BASE_DIR):
    """Check that all three files exist. This does not check their contents."""
    return all(path.is_file() for path in get_paths(n, k, a, b, p, base_dir))


def power_method_sparse(P, tol=1e-12, maxit=10000):
    """Estimate the stationary distribution by repeatedly applying P.

    At stationarity, one more step leaves the distribution unchanged.
    Stop when the sum of absolute changes across all states is below tol.
    This tolerance measures convergence of the iteration. The precision of
    the stored matrix also limits the accuracy of the result.
    """
    P = csr_matrix(P)
    size = P.shape[0]
    if size == 0 or P.shape[1] != size:
        raise ValueError("P must be a nonempty square matrix.")

    # Start with equal probability for each macrostate.
    pi = np.full(size, 1.0 / size)
    for _ in range(maxit):
        # P[i, j] gives the probability of moving from state i to state j.
        new = pi @ P

        # Small rounding errors in the stored probabilities can accumulate.
        # Keep the total probability equal to one before comparing two steps.
        total = new.sum()
        if not np.isfinite(total) or total <= 0 or new.min() < 0:
            raise ValueError("The iteration produced invalid probabilities.")
        new /= total
        if np.linalg.norm(new - pi, 1) < tol:
            # Check stationarity against the matrix exactly as it will be saved.
            residual = np.linalg.norm(new @ P - new, 1)
            if residual > tol:
                warnings.warn(
                    f"Normalized iteration converged, but ||pi @ P - pi||_1 "
                    f"is {residual:.3g} (tolerance {tol:g}). Check matrix precision.",
                    RuntimeWarning,
                )
            return new
        pi = new

    raise RuntimeError(f"Power iteration did not converge within {maxit} steps.")


def build_and_save_chain(n, k, a, b, p, BASE_DIR=BASE_DIR, *, overwrite=False):
    """Return P, pi, states and the matrix construction time in seconds.

    n is the number of neighbors and k is the number of trust levels.
    Each of the p draws raises the selected neighbor's trust by a,
    up to level k - 1. An unselected neighbor loses b units, down to zero.
    This model implementation supports only b = 1.

    The timer covers parameter setup, the initial state and matrix construction.
    It excludes power iteration, conversion of the state list and file writes.
    """
    if b != 1:
        raise ValueError("This ABMCM implementation assumes b = 1.")
    paths = get_paths(n, k, a, b, p, BASE_DIR)
    P_path, pi_path, states_path = paths
    if not overwrite:
        for path in paths:
            if path.exists():
                raise FileExistsError(f"{path} already exists. Choose another directory "
                                      "or set overwrite=True to replace the results.")
    # Create both folders on the first run. Reuse them on later runs.
    Path(BASE_DIR).mkdir(parents=True, exist_ok=True)
    print(f"Building chain for n={n}, k={k}, a={a}, b={b}, p={p}")

    start = time.perf_counter()
    mp = ABMCM.ModelParams.create(k, a, p, n)
    # One neighbor starts at maximum trust and all others start at zero.
    # Only macrostates reachable from this reference state enter the matrix.
    initial = ABMCM.make_one_max_macrostate(mp)
    P, indices = ABMCM.make_transition_matrix_fast_memory(mp, initial)
    timer = time.perf_counter() - start

    P = csr_matrix(P)
    pi = power_method_sparse(P)

    # Keep the same ordering in all three files. For example, pi[i] is the
    # stationary probability of states[i], and row i of P gives its next steps.
    # Column r of states counts the neighbors at trust level r.
    states = np.empty((len(indices), k), dtype=int)
    for state, idx in indices.items():
        states[idx] = state

    save_npz(P_path, P)
    np.save(pi_path, pi)
    np.save(states_path, states)
    for path in paths:
        print(f"Saved {path}")
    return P, pi, states, timer


def run_task(params, base_dir=BASE_DIR, *, overwrite=False):
    """Accept the original batch tuple order (n, a, b, k, p)."""
    n, a, b, k, p = params
    return build_and_save_chain(n, k, a, b, p, base_dir, overwrite=overwrite)


def run_batch(base_dir=BASE_DIR, *, overwrite=False):
    """Run the original parameter sweep only when explicitly called."""
    for p in (1, 2, 3, 4, 5):
        for n in (10, 15, 20, 25, 30):
            run_task((n, 10, 1, 11, p), base_dir, overwrite=overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and save one trust model chain.")
    for name in ("n", "k", "a", "b", "p"):
        parser.add_argument(name, type=int)
    parser.add_argument("--output-dir", default=BASE_DIR)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing results.")
    args = parser.parse_args()
    build_and_save_chain(args.n, args.k, args.a, args.b, args.p,
                         args.output_dir, overwrite=args.overwrite)
