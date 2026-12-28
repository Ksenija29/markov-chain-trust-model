"""Find transient macrostates reachable from the all-zero trust state.

First generate the recurrent states for the same parameters using the
reference state. This script reads that file and saves a separate array.
It does not calculate transition probabilities or change the recurrent file.

Example
-------
python generate_transient_states.py 4 4 2 1 2
"""

import argparse
from collections import Counter, deque
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent / "data" / "markov_chain_results"


def _successors(current, k, a, b, p):
    """Yield possible next macrostates. Several choices can give the same result."""
    # Expand the counts into one representative list of individual trust levels.
    # For example, (2, 0, 1) becomes [0, 0, 2].
    levels = [level for level, count in enumerate(current) for _ in range(count)]

    # Draw order does not affect the update. For reachability we only need
    # each selection pattern once, regardless of how many orders produce it.
    for choice in combinations_with_replacement(range(len(levels)), p):
        hits = Counter(choice)
        destination = [0] * k
        for i, level in enumerate(levels):
            if i in hits:
                new_level = min(level + a * hits[i], k - 1)
            else:
                new_level = max(level - b, 0)
            destination[new_level] += 1
        yield tuple(destination)


def generate_transient_states(n, k, a, b, p, base_dir=BASE_DIR):
    """Save and return the set of transient states reachable from zero trust.

    The input must list the complete recurrent class for these parameters.
    Each row contains the number of neighbors at levels 0 through k - 1.
    A missing input raises FileNotFoundError so it cannot be mistaken for
    a calculation that found no transient states.

    The output has k columns, even when there are no transient states.
    Running this function again replaces the previous transient file.
    """
    if n < 1 or k < 2 or min(a, b, p) < 1:
        raise ValueError("Expected n, a, b and p >= 1 and k >= 2.")

    directory = Path(base_dir)
    tag = f"{n}_{k}_{a}_{b}_{p}"
    source = directory / f"states_{tag}.npy"
    output = directory / f"states_transient_{tag}.npy"
    if not source.is_file():
        raise FileNotFoundError(f"Generate the recurrent states first. Missing {source}")

    rows = np.load(source, mmap_mode="r", allow_pickle=False)
    if rows.ndim != 2 or rows.shape[1] != k or not len(rows):
        raise ValueError(f"Expected a nonempty array with {k} columns in {source}")
    if not np.issubdtype(rows.dtype, np.integer):
        raise ValueError(f"Expected integer counts in {source}")
    recurrent = {tuple(row) for row in rows}
    reference = (n - 1,) + (0,) * (k - 2) + (1,)
    if reference not in recurrent:
        raise ValueError(f"The reference macrostate is missing from {source}")

    initial = (n,) + (0,) * (k - 1)
    transient = set()
    queue = deque()
    if initial not in recurrent:
        transient.add(initial)
        queue.append(initial)

    while queue:
        current = queue.popleft()
        for target in _successors(current, k, a, b, p):
            # The recurrent class is closed. Once we enter it, we cannot
            # reach any more transient states along that path.
            if target in recurrent or target in transient:
                continue
            # Mark each state when we queue it so we process it just once.
            transient.add(target)
            queue.append(target)

    # Sorting gives the same row order each time the calculation is repeated.
    states = np.asarray(sorted(transient), dtype=np.int64).reshape(-1, k)
    np.save(output, states)
    print(f"Saved {len(transient)} reachable transient macrostates to {output}")
    return transient


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("n", "k", "a", "b", "p"):
        parser.add_argument(name, type=int)
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    args = parser.parse_args()
    generate_transient_states(args.n, args.k, args.a, args.b, args.p, args.base_dir)
