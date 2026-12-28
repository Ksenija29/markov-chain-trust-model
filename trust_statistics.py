"""Recurrent macrostate counts, stationary entropy and total trust statistics.

Pass a one-dimensional probability vector in the same order as the saved
macrostates. Both entropy functions use natural logarithms and leave the input intact.

Example
-------
>>> entropy_unnorm([0.5, 0.5, 0.0, 0.0])
0.6931471805599453
>>> entropy_norm([0.5, 0.5, 0.0, 0.0])
0.5
"""

from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent / "data" / "markov_chain_results"


def _probabilities(pi):
    """Reject invalid probabilities before removing any zero entries."""
    pi = np.asarray(pi, dtype=np.float64)
    if pi.ndim != 1 or pi.size == 0:
        raise ValueError("pi must be a nonempty one-dimensional vector.")
    if not np.isfinite(pi).all() or np.any(pi < 0):
        raise ValueError("Probabilities must be finite and nonnegative.")
    total = pi.sum()
    if not np.isclose(total, 1.0, rtol=0.0, atol=1e-7):
        raise ValueError("Probabilities must sum to one.")
    # Correct small rounding errors without modifying the caller's vector.
    return pi if total == 1.0 else pi / total


def entropy_unnorm(pi):
    """Return the Shannon entropy of the stationary probability vector in nats.

    H = -sum(pi[i] * log(pi[i])) over positive entries.
    A distribution concentrated on one macrostate has entropy zero.
    """
    pi = _probabilities(pi)
    # A zero probability contributes zero. Skip it to avoid evaluating log(0).
    positive = pi[pi > 0]
    return float(-np.sum(positive * np.log(positive)))


def entropy_norm(pi):
    """Return H / log(M), where M is the full length of the supplied vector.

    M includes zero entries. For a vector indexed by recurrent macrostates,
    this compares H with the maximum entropy over those recurrent macrostates.
    Use the same state selection rule when comparing different chains.

    The result is zero for a single occupied state and one for a uniform
    distribution over M > 1 states. For M = 1, return zero by convention.
    """
    entropy = entropy_unnorm(pi)
    m = len(pi)
    if m == 1:
        return 0.0
    return float(entropy / np.log(m))


def average_trust(states, pi, levels):
    """Return the stationary mean of the total trust across all neighbors.

    Each row of states contains the counts of neighbors at levels 0 to k-1.
    pi[idx] is the stationary probability of row idx. Pass np.arange(k)
    as levels. The average is over macrostates, with no division by n.

    Example
    -------
    >>> float(average_trust([[2, 0, 1], [1, 1, 1]], [0.25, 0.75], [0, 1, 2]))
    2.75
    """
    total_trust = 0.0
    for idx, state in enumerate(states):
        # Multiply each trust level by the number of neighbors at that level.
        trust_state = np.dot(levels, state)

        # Weight the total by the probability of this macrostate.
        contrib = pi[idx] * trust_state
        total_trust += contrib
    return total_trust


def trust_std(states, pi, levels):
    """Return the stationary standard deviation of total trust.

    Each row of states counts the neighbors at each trust level.
    pi[i] is the probability of row i. Pass np.arange(k) as levels.
    The variation is across macrostates, with no division by n.

    Example
    -------
    >>> trust_std([[2, 0, 1], [1, 1, 1]], [0.25, 0.75], [0, 1, 2])
    0.4330127018922193
    """
    pi = _probabilities(pi)
    states = np.asarray(states)
    levels = np.asarray(levels)
    if levels.ndim != 1 or states.shape != (pi.size, levels.size):
        raise ValueError("Expected one row per probability and one column per level.")

    mean = average_trust(states, pi, levels)
    # Sum squared deviations directly to avoid subtracting two large moments.
    variance = 0.0
    for state, probability in zip(states, pi):
        total = np.dot(levels, state)
        variance += probability * (total - mean) ** 2
    return float(np.sqrt(variance))


def count_recurrent_macrostates(n, k, a, b, p, base_dir=BASE_DIR, *, assume_unique=False):
    """Count distinct rows in a file containing only recurrent macrostates.

    Use the states file generated from the reference macrostate. The rows
    alone cannot tell us whether a state is recurrent or transient.

    Return NaN for a missing file so missing data are distinct from zero.
    For large files with one row per state by construction, set
    assume_unique=True to read the count without sorting the rows.
    """
    path = Path(base_dir) / f"states_{n}_{k}_{a}_{b}_{p}.npy"
    try:
        # Map numeric arrays so a row count does not require loading all states.
        states = np.load(path, mmap_mode="r", allow_pickle=False)
    except FileNotFoundError:
        print(f"File not found: {path}")
        return np.nan

    if states.ndim != 2 or states.shape[1] != k:
        raise ValueError(f"Expected a matrix with {k} trust levels in {path}.")
    if assume_unique:
        return states.shape[0]

    # Different rows can have the same total trust. Compare all k counts.
    return np.unique(states, axis=0).shape[0]
