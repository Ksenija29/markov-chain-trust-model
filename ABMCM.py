"""Build transition matrices for a model of trust reinforcement and decay.

At each step, draw p times from n neighbors. Each draw is independent and
every neighbor has the same chance of being selected. Each selection raises
trust by a, up to k - 1. A neighbor missed by all draws loses b levels,
down to zero. The functions that accept ModelParams use b = 1.

A microstate lists each neighbor's trust level. A macrostate counts how
many neighbors are at each level, starting at zero. For example, [0, 2, 0]
and [2, 0, 0] both give the macrostate (2, 0, 1).

The matrix builders return P and indices. P[i, j] is the probability of
moving from state i to state j in one step. Each row sums to one, up to
rounding. The dictionary indices maps each macrostate to its position.
The matrix uses compressed sparse row (CSR) storage to save space.

Small example
-------------
>>> params = ModelParams.create(k=3, a=1, p=1, n=3)
>>> start = make_one_max_macrostate(params)
>>> start
(2, 0, 1)
>>> P, indices = make_transition_matrix_fast(params, start)
>>> round(float(P[indices[start], indices[(1, 2, 0)]]), 4)
0.6667

Two of the three neighbors start at zero. Selecting either raises it to
level one while the neighbor at level two drops to one.

The generate_transition_matrix functions start from the reference state
used above. The make_transition_matrix functions let you choose a start.
Only states reachable from that start are included.
"""

from collections import Counter, defaultdict
from collections.abc import Hashable
from itertools import product
from scipy.sparse import coo_matrix
from typing import Callable
from typing import NamedTuple
import numpy as np
import operator
from functools import reduce
from math import factorial, lgamma, log, exp
from collections import Counter
from fractions import Fraction
from typing import Tuple, Union
from itertools import product
from functools import lru_cache
from collections import deque
from array import array

# Selection counts and their probabilities

def  distributions(p, n):
    """Yield every way to distribute p selections among n neighbors.

    Entry i counts how often neighbor i was selected. For two draws and
    three neighbors, (2, 0, 0) and (1, 1, 0) are both possible."""
    # The last neighbor receives all remaining draws.
    if n == 1:
        yield (p,)
        return
    # Choose a count for the first neighbor and distribute the rest.
    for i in range(p + 1):
        for tail in distributions(p - i, n - 1):
            yield (i,) + tail


def weight(t, p):
    """Count the ordered draws represented by the selection counts t.

    For p = 2, (1, 1, 0) represents two orders, while (2, 0, 0) represents
    only one. Each order has probability 1 / n**p, so the probability of t
    is weight(t, p) / n**p."""
    w = factorial(p)
    for x in t:
        w //= factorial(x)
    return w


# Method 1. Follow individual neighbors, then count how many end at each level.

def generate_transition_matrix_microstates(n, k, a, b, p):

    """Build the transition matrix by trying every ordered sequence of draws.

    This is the simplest method to follow and a useful check for small cases.
    It examines n**p sequences for each reachable macrostate."""
    # Start with one neighbor at the highest level and all others at zero.
    initial_macrostate = (n - 1,) + tuple([0] * (k - 2)) + (1,)

    indices = {initial_macrostate: 0}
    next_index = 1
    transitions = defaultdict(Counter)
    queue = [initial_macrostate]

    # Each state in the queue still needs a row in the matrix.
    while queue:
        current_macrostate = queue.pop(0)

        # One representative is enough because every neighbor is equally likely to be
        # drawn.
        state = []
        for level, count in enumerate(current_macrostate):
            state.extend([level] * count)


        # Draws allow repeats. For example, (0, 0) selects the first neighbor twice.
        for choice in product(range(n), repeat=p):
            counter = Counter(choice)

            new_state = state.copy()


            # A selected neighbor gains a for each draw, up to the maximum level.
            for idx, times in counter.items():
                new_state[idx] = min(new_state[idx] + a * times, k - 1)

            # An unselected neighbor loses b only once during this step.
            for idx in range(n):
                if idx not in counter:
                    new_state[idx] = max(new_state[idx] - b, 0)


            # Count neighbors at each level to recover the destination macrostate.
            macro = [0] * k
            for value in new_state:
                macro[value] += 1

            new_macrostate = tuple(macro)

            # Assign a new state a row number when it first appears.
            if new_macrostate not in indices:
                indices[new_macrostate] = next_index
                next_index += 1
                queue.append(new_macrostate)

            # Different draw sequences can lead to the same destination.
            transitions[indices[current_macrostate]][indices[new_macrostate]] += 1

    dim = len(indices)
    rows, cols, data = [], [], []

    # Divide each count by the number of ordered sequences from this state.
    for i, counter in transitions.items():
        total = sum(counter.values())
        for j, count in counter.items():
            rows.append(i)
            cols.append(j)
            data.append(count / total)

    # Store only the listed entries, then group them by row for later calculations.
    P = coo_matrix((data, (rows, cols)), shape=(dim, dim)).tocsr()
    return (P, indices)


def generate_transition_matrix_microstates_2(n, k, a, b, p):
    """Group ordered draws by how often each neighbor is selected.

    Generate the count vectors one at a time for each source macrostate.
    Use their weights to recover the same probabilities as ordered draws."""
    initial_macrostate = (n - 1,) + (0,) * (k - 2) + (1,)
    indices = {initial_macrostate: 0}
    next_index = 1
    transitions = defaultdict(Counter)
    queue = [initial_macrostate]

    while queue:
        current_macrostate = queue.pop(0)
        i_cur = indices[current_macrostate]

        # For example, (2, 1, 1) gives the representative [0, 0, 1, 2].
        state = []
        for level, count in enumerate(current_macrostate):
            state.extend([level] * count)

        # Only the number of selections per neighbor affects the update.
        for t in distributions(p, n):
            w = weight(t, p)

            new_state = state.copy()

            for i in range(n):
                if t[i] > 0:
                    new_state[i] = min(new_state[i] + a * t[i], k - 1)
                else:
                    new_state[i] = max(new_state[i] - b, 0)

            macro = [0] * k
            for v in new_state:
                macro[v] += 1

            # A tuple can serve as a dictionary key for looking up a state.
            new_macrostate = tuple(macro)

            if new_macrostate not in indices:
                indices[new_macrostate] = next_index
                next_index += 1
                queue.append(new_macrostate)

            # Count all draw orders represented by this vector.
            transitions[i_cur][indices[new_macrostate]] += w
    dim = len(indices)
    rows, cols, data = [], [], []

    for i, counter in transitions.items():
        total = sum(counter.values())
        for j, count in counter.items():
            rows.append(i)
            cols.append(j)
            data.append(count / total)

    P = coo_matrix((data, (rows, cols)), shape=(dim, dim)).tocsr()
    return (P, indices)


def generate_transition_matrix_microstates_3(n, k, a, b, p):
    """Store the selection vectors once and reuse them for every macrostate.

    This avoids generating the same vectors repeatedly, but the list stays
    in memory. Each vector's weight is still calculated inside the loop."""
    initial_macrostate = (n - 1,) + (0,) * (k - 2) + (1,)
    indices = {initial_macrostate: 0}
    next_index = 1
    transitions = defaultdict(Counter)
    queue = [initial_macrostate]
    # The possible draws depend only on p and n.
    distributions_list = list(distributions(p, n))

    while queue:
        current_macrostate = queue.pop(0)
        i_cur = indices[current_macrostate]

        state = []
        for level, count in enumerate(current_macrostate):
            state.extend([level] * count)

        # Reuse the stored vectors for this row.
        for t in distributions_list:
            w = weight(t, p)

            new_state = state.copy()

            for i in range(n):
                if t[i] > 0:
                    new_state[i] = min(new_state[i] + a * t[i], k - 1)
                else:
                    new_state[i] = max(new_state[i] - b, 0)

            # For example, [2, 0, 2, 1, 0, 1, 1] gives the counts (2, 3, 2).
            macro = [0] * k
            for v in new_state:
                macro[v] += 1

            new_macrostate = tuple(macro)

            if new_macrostate not in indices:
                indices[new_macrostate] = next_index
                next_index += 1
                queue.append(new_macrostate)

            transitions[i_cur][indices[new_macrostate]] += w
    dim = len(indices)
    rows, cols, data = [], [], []

    # Each row describes the possible outcomes from one starting state.
    for i, counter in transitions.items():
        total = sum(counter.values())
        for j, count in counter.items():
            rows.append(i)
            cols.append(j)
            data.append(count / total)

    P = coo_matrix((data, (rows, cols)), shape=(dim, dim)).tocsr()
    return (P, indices)


def distributions_list_and_weights(p, n):
    """Return one row of selection counts per outcome and its matching weight.

    The first array has n columns. The second has one weight per row."""
    def _gen(p, n):
        """Generate the counts one neighbor at a time."""
        if n == 1:
            yield (p,)
            return
        for i in range(p + 1):
            for tail in _gen(p - i, n - 1):
                yield (i,) + tail

    fp = factorial(p)
    dlist, wlist = [], []
    for t in _gen(p, n):
        w = fp
        for x in t:
            w //= factorial(x)
        dlist.append(t)
        wlist.append(w)
    return np.array(dlist, dtype=np.int32), np.array(wlist, dtype=np.int64)


def generate_transition_matrix_optimized(n, k, a, b, p):
    """Use NumPy to update all selection vectors together for each macrostate.

    The count vectors and weights are the same for every source state.
    Processing them together requires space for several arrays of size D by n,
    where D is the number of different selection vectors."""
    darray, warray = distributions_list_and_weights(p, n)
    D = darray.shape[0]
    # Give each outcome its own block of k counters.
    row_offsets = np.arange(D, dtype=np.int64)[:, None] * k

    initial_macrostate = (n - 1,) + (0,) * (k - 2) + (1,)
    indices = {initial_macrostate: 0}
    next_index = 1
    transitions = defaultdict(Counter)
    queue = deque([initial_macrostate])

    while queue:
        current_macrostate = queue.popleft()
        i_cur = indices[current_macrostate]

        # Expand the level counts into one trust value per neighbor.
        state = np.array(
            [lv for lv, cnt in enumerate(current_macrostate) for _ in range(cnt)],
            dtype=np.int32
        )

        # Each row represents a possible selection vector. Each column represents a
        # neighbor.
        chosen = darray > 0
        new_states = np.where(
            chosen,
            np.minimum(state[np.newaxis, :] + a * darray, k - 1),
            np.maximum(state[np.newaxis, :] - b, 0)
        )

        # Offset the levels so a single count operation keeps the outcomes separate.
        flat = new_states + row_offsets
        macros = np.bincount(flat.ravel(), minlength=D * k).reshape(D, k).astype(np.int32)

        # Add the weights of outcomes that produce the same macrostate.
        for mac_row, w in zip(macros, warray):
            nm = tuple(mac_row)
            if nm not in indices:
                indices[nm] = next_index
                next_index += 1
                queue.append(nm)
            transitions[i_cur][indices[nm]] += int(w)

    dim = len(indices)
    rows, cols, data = [], [], []
    for i, counter in transitions.items():
        total = sum(counter.values())
        for j, count in counter.items():
            rows.append(i)
            cols.append(j)
            data.append(count / total)

    P = coo_matrix((data, (rows, cols)), shape=(dim, dim)).tocsr()
    return P, indices


def coo_allclose(a: coo_matrix,
                 b: coo_matrix,
                 rtol: float = 1e-05,
                 atol: float = 1e-08) -> bool:
    """Check that two sparse matrices store the same entries with similar values.

    Use the same state order for both matrices before comparing them.
    Stored zeros count as entries. The tolerances allow for rounding errors."""
    if a.shape != b.shape:
        return False

    a2 = a.tocsr().sorted_indices()
    b2 = b.tocsr().sorted_indices()

    # Check that both matrices store values at the same positions.
    if a2.nnz != b2.nnz:
        return False
    if not np.array_equal(a2.indices, b2.indices):
        return False
    if not np.array_equal(a2.indptr, b2.indptr):
        return False

    return np.allclose(a2.data, b2.data, rtol=rtol, atol=atol)


# Model parameters and starting states

class ModelParams(NamedTuple):
    """Store the model parameters for calculations grouped by trust level.

    k is the number of trust levels, a is the gain per selection, p is the
    number of draws per step, and n is the number of neighbors. These
    calculations use a fixed decay of one level per step (b = 1)."""

    k: int
    a: int
    p: int
    n: int

    @classmethod
    def create(cls, k: int, a: int, p: int, n: int) -> "ModelParams":

        """Check the parameter values and return them as a ModelParams object."""
        assert isinstance(k,int) and k > 0, "k must be a positive integer"
        assert isinstance(a,int) and a > 0, "a must be a positive integer"
        assert isinstance(p,int) and p > 0, "p must be a positive integer"
        assert isinstance(n,int) and n > 0, "n must be a positive integer"
        assert k>= 2, "k must be at least 2"
        assert n >= 1, "n must be at least 1"
        assert a < k, "a must be less than k"

        return cls(k, a, p, n)


def invert_dict_mapping(d: dict) -> dict:
    """Reverse a one-to-one mapping, for example to look up a state by row number."""

    assert isinstance(d, dict), "Input must be a dictionary"
    assert all(isinstance(v, Hashable) for v in d.values()), "All keys in the dictionary must be hashable"
    assert len(set(d.values())) == len(d.values()), "Values in the dictionary must be unique to ensure a valid inversion"

    return {v: k for k, v in d.items()}


def is_macrostate(model_parameters:ModelParams, macrostate: tuple)-> bool:
    """Check that k nonnegative integer counts add up to n neighbors."""
    assert isinstance(macrostate, tuple), "Macrostate must be a tuple"
    assert isinstance(model_parameters, ModelParams), "model_parameters must be an instance of ModelParams"

    return all((isinstance(c, int) or isinstance(c, np.int64))  and c >= 0 for c in macrostate) and \
            len(macrostate) == model_parameters.k and \
             sum(macrostate) == model_parameters.n


def make_zero_trust_macrostate(model_parameters: ModelParams) -> tuple:
    """Return the macrostate in which all n neighbors have zero trust."""
    assert isinstance(model_parameters, ModelParams), "model_parameters must be an instance of ModelParams"

    return (model_parameters.n,) + tuple([0] * (model_parameters.k - 1))


def make_one_max_macrostate(model_parameters: ModelParams) -> tuple:
    """Return the reference state with one neighbor at maximum trust and all others at zero."""
    assert isinstance(model_parameters, ModelParams), "model_parameters must be an instance of ModelParams"

    return (model_parameters.n - 1,) + tuple([0] * (model_parameters.k - 2)) + (1,)


# Method 2. Group neighbors by their current trust level.

def from_macrostate_for_choice(model_parameters:ModelParams, initial_macrostate: tuple, choice_counts: tuple, choice_distributions)->tuple:
    """Return the next macrostate and the probability of one selection pattern.

    choice_counts[i] gives the number of draws at level i. The entries in
    choice_distributions[i] tell us how those draws are shared among the
    selected neighbors at that level. For example, (2, 1) means that one
    neighbor was selected twice and another once. An empty tuple means
    that nobody at that level was selected.

    Several patterns can lead to the same next state. The caller adds their
    probabilities to get the total transition probability."""

    # These optional checks are inactive in this version.
    """
    assert isinstance(model_parameters, ModelParams), "model_parameters must be an instance of ModelParams"
    assert isinstance(initial_macrostate, tuple), "initial_macrostate must be a tuple"
    assert isinstance(choice_counts, tuple), "choice_counts must be a tuple"
    assert len(initial_macrostate) == model_parameters.k, "initial_macrostate must have length equal to k"
    assert len(choice_counts) == model_parameters.k, "choice_counts must have length equal to k"
    assert sum(choice_counts) == model_parameters.p, "Sum of choice_counts must be equal to p"
    assert np.all(initial_macrostate >= len(inner) for inner in choice_distributions), "Each element of initial_macrostate must be greater than or equal to \
                                                                        the lengts of the corresponding choice_distributions (zeros are counted as lenght zero), \
                                                                        meaning that the number of chosen different neighbors \
                                                                        at each level does not exceed the count of neighbors at that level in the initial macrostate"
    assert all(isinstance(cd, tuple) for cd in choice_distributions), "Each element of choice_distributions must be a tuple"
    assert all(all(isinstance(x, int) and x >= 0 for x in cd) for cd in choice_distributions), "All elements of choice_distributions must be tuples of non-negative integers"
    assert all(sum(cd) == choice_counts[i] for i, cd in enumerate(choice_distributions)), "Each tuple in choice_distributions must sum to the corresponding element in choice_counts"
    """
    def trust_waning(c:np.ndarray)->np.ndarray:
        """Move every neighbor down one level, keeping zero as the minimum."""
        k = c.size

        # Neighbors at levels zero and one both end up at zero after decay.
        c[0] = c[0] + c[1]
        c[1:k-1] = c[2:]
        c[k-1] = 0

        return c

    def trust_gaining(a: int, c:np.ndarray, choice_counts:tuple, choice_distributions:tuple)->np.ndarray:
        """Replace the provisional decay of each selected neighbor with its gain."""
        k = c.size
        idx = np.nonzero(choice_counts)[0]
        for i in idx:
            for j in choice_distributions[i]:
                # Remove the neighbor from the provisional level and apply the gain from
                # level i.
                c[max(i-1,0)]-= 1
                c[min(i + a*j, k - 1)] += 1

        return c

    def interaction_probability(
        n_vec: Tuple[int, ...],
        c_vec: Tuple[int, ...],
        d_vec: Tuple[Tuple[int, ...], ...]) -> float:
        """Calculate the probability of a pattern using logarithms.

        n_vec counts neighbors, c_vec counts draws, and d_vec describes how
        the draws are shared at each level. Logarithms let us combine large
        factors before converting the result back to a probability."""

        k = len(n_vec)
        n = sum(n_vec)
        p = sum(c_vec)

        if len(c_vec) != k or len(d_vec) != k:
            raise ValueError("n_vec, c_vec, d_vec must have equal length")

        # Start with p! / n**p in logarithmic form.
        log_prob = lgamma(p + 1) - p * log(n)

        for j in range(k):
            if c_vec[j] == 0:
                continue

            nj = n_vec[j]
            dj = d_vec[j]
            sj = len(dj)

            # A pattern cannot select more distinct neighbors than this level contains.
            if sj > nj:
                return 0.0

            # Count the ways to assign the pattern to distinct neighbors.
            for i in range(sj):
                log_prob += log(nj - i)

            # Correct for repeated draws of one neighbor and equal counts across
            # neighbors.
            for t, a_t in Counter(dj).items():
                log_prob -= a_t * lgamma(t + 1)
                log_prob -= lgamma(a_t + 1)

        return exp(log_prob)

    return (tuple(map(int,((trust_gaining(model_parameters.a, trust_waning(np.array(initial_macrostate)), choice_counts, choice_distributions))))),\
            interaction_probability(initial_macrostate, choice_counts, choice_distributions))


# Entry i holds the logarithm of i factorial, including 0! = 1.
_lgamma_cache = [lgamma(i + 1) for i in range(200)]
def interaction_probability_fast(n_vec, c_vec, d_vec):
    """Compute a pattern's probability using a table of log factorials.

    The counts in each partition must be sorted so equal values are adjacent.
    The table supports p up to 199."""
    n, p = sum(n_vec), sum(c_vec)
    log_prob = _lgamma_cache[p] - p * log(n)
    for nj, cj, dj in zip(n_vec, c_vec, d_vec):
        if not cj:
            continue
        sj = len(dj)
        if sj > nj:
            return 0.0
        for i in range(sj):
            log_prob += log(nj - i)
        # Count consecutive equal parts to apply the same corrections as above.
        prev, run = dj[0], 1
        for t in dj[1:]:
            if t == prev:
                run += 1
            else:
                log_prob -= run * _lgamma_cache[prev] + _lgamma_cache[run]
                prev, run = t, 1
        log_prob -= run * _lgamma_cache[prev] + _lgamma_cache[run]
    return exp(log_prob)


def transitions_from_macrostate(model_parameters: ModelParams, initial_macrostate: tuple) -> dict:
    """Return the probability of each next macrostate after one time step.

    First distribute the draws among trust levels. Then consider how many
    times each selected neighbor at a given level was chosen."""

    # These optional checks are inactive in this version.
    """
    assert isinstance(model_parameters, ModelParams), "model_parameters must be an instance of ModelParams"
    assert isinstance(initial_macrostate, tuple), "initial_macrostate must be a tuple"
    assert is_macrostate(model_parameters, initial_macrostate), "initial_macrostate must be a valid macrostate according to the model parameters"
    """

    transitions = defaultdict(float)

    def make_choice_distributions(macrostate: tuple[int, ...],
                              choice_counts: tuple[int, ...]) -> tuple[tuple[tuple[int, ...], ...], ...]:
        """Combine the possible ways to share draws at each trust level.

        For example, two draws at a level with two neighbors can select one
        neighbor twice or both once. A level with no draws contributes ()."""

        per_position_options = []
        for m, c in zip(macrostate, choice_counts):
            if c == 0:
                per_position_options.append(((),))
            else:
                per_position_options.append(partitions_with_max_size(c, m))

        return tuple(product(*per_position_options))

    for choice_counts in _bounded_partitions_cached(model_parameters.p, tuple(model_parameters.p if occupation_number>0 else 0 for occupation_number in initial_macrostate )):
        for choice_distributions in make_choice_distributions(initial_macrostate, choice_counts):
            prob_interaction = 1.0
            (target_macrostate, prob) = from_macrostate_for_choice(model_parameters, initial_macrostate, choice_counts, choice_distributions)
            prob_interaction *= prob
            # Combine patterns that lead to the same state.
            transitions[target_macrostate] += prob_interaction

    return transitions


def transitions_from_macrostate_fast(model_parameters, initial_macrostate):
    """Calculate one row of the transition matrix, keyed by destination state.

    Reuse the same provisional decay for all possible selections."""
    k, a = model_parameters.k, model_parameters.a

    # First work out where everyone would be if nobody were selected.
    waned = list(initial_macrostate)
    waned[0] += waned[1]
    waned[1:k-1] = waned[2:]
    waned[k-1] = 0

    # Any occupied level can receive all p draws because draws allow repeats.
    caps = tuple(model_parameters.p if occ > 0 else 0 for occ in initial_macrostate)
    transitions = {}

    for choice_counts in _bounded_partitions_cached(model_parameters.p, caps):
        per_pos = [((),) if c == 0 else partitions_with_max_size(c, m)
                   for m, c in zip(initial_macrostate, choice_counts)]
        for choice_distributions in product(*per_pos):
            # Start each pattern from a fresh copy so earlier patterns cannot affect it.
            c = list(waned)
            for i, (cnt_i, dist_i) in enumerate(zip(choice_counts, choice_distributions)):
                if cnt_i:
                    lo = max(i - 1, 0)
                    for j in dist_i:
                        # Use the original level i for the gain and undo the provisional
                        # decay at lo.
                        hi = min(i + a * j, k - 1)
                        c[lo] -= 1
                        c[hi] += 1
            target = tuple(c)
            prob = interaction_probability_fast(initial_macrostate, choice_counts, choice_distributions)
            transitions[target] = transitions.get(target, 0.0) + prob

    return transitions


# Exploring all states reachable from a starting point

def make_transition_dictionary(model_parameters: ModelParams, initial_macrostate: tuple)->dict:
    """Explore the states reachable from the supplied starting state.

    The result is a nested dictionary. For a possible transition from C to
    C_next, transitions[C][C_next] is its one-step probability."""

    # These optional checks are inactive in this version.
    """
    assert isinstance(model_parameters, ModelParams), "model_parameters must be an instance of ModelParams"
    assert isinstance(initial_macrostate, tuple), "initial_macrostate must be a tuple"
    assert is_macrostate(model_parameters, initial_macrostate), "initial_macrostate must be a valid macrostate according to the model parameters"
    """

    transitions = {}
    queue = [initial_macrostate]

    while queue:
        current_macrostate = queue.pop(0)
        transitions[current_macrostate]=transitions_from_macrostate(model_parameters, current_macrostate)
        for new_macrostate in transitions[current_macrostate].keys():
            if new_macrostate not in transitions.keys():
                queue.append(new_macrostate)

    return transitions


def make_transition_dictionary_fast(model_parameters, initial_macrostate):
    """Build the same nested dictionary while scheduling each state only once."""
    transitions = {}
    queue = deque([initial_macrostate])
    # Mark states when they enter the queue so they cannot be added twice.
    visited = {initial_macrostate}

    while queue:
        current = queue.popleft()
        trans = transitions_from_macrostate_fast(model_parameters, current)
        transitions[current] = trans
        for new_state in trans:
            if new_state not in visited:
                visited.add(new_state)
                queue.append(new_state)

    return transitions


def make_transition_matrix_fast(model_parameters: ModelParams, initial_macrostate: tuple):
    """Build a sparse transition matrix from the supplied starting state.

    Process states in the order they are discovered (breadth-first search).
    Return the matrix P and a dictionary mapping each reachable macrostate
    to its row and column number. Only possible transitions need entries."""
    indices = {initial_macrostate: 0}
    next_index = 1
    queue = deque([initial_macrostate])
    visited = {initial_macrostate}

    # Each entry needs a source row, a destination column and a probability.
    rows, cols, data = [], [], []

    while queue:
        current = queue.popleft()
        i_cur = indices[current]

        trans = transitions_from_macrostate_fast(model_parameters, current)

        for new_state, prob in trans.items():
            if new_state not in visited:
                indices[new_state] = next_index
                next_index += 1
                visited.add(new_state)
                queue.append(new_state)

            rows.append(i_cur)
            cols.append(indices[new_state])
            data.append(prob)

    dim = len(indices)
    P = coo_matrix((data, (rows, cols)), shape=(dim, dim)).tocsr()
    return P, indices

def make_transition_matrix_fast_memory(model_parameters: ModelParams, initial_macrostate: tuple):
    """Build the same matrix using compact arrays in RAM.

    The returned probabilities use single precision (float32). This saves
    memory but can introduce more rounding error than double precision.
    The state lookup dictionary is returned alongside the matrix."""
    indices = {initial_macrostate: 0}
    next_index = 1
    queue = deque([initial_macrostate])
    visited = {initial_macrostate}

    # Use unsigned integers for positions and single-precision floats for probabilities.
    rows = array('I')
    cols = array('I')
    data = array('f')

    while queue:
        current = queue.popleft()
        i_cur = indices[current]

        trans = transitions_from_macrostate_fast(model_parameters, current)

        for new_state, prob in trans.items():
            if new_state not in visited:
                indices[new_state] = next_index
                next_index += 1
                visited.add(new_state)
                queue.append(new_state)

            rows.append(i_cur)
            cols.append(indices[new_state])
            data.append(prob)

    dim = len(indices)

    # Read the existing buffers as NumPy arrays without copying their contents.
    rows_np = np.frombuffer(rows, dtype=np.uint32)
    cols_np = np.frombuffer(cols, dtype=np.uint32)
    data_np = np.frombuffer(data, dtype=np.float32)

    P = coo_matrix((data_np, (rows_np, cols_np)), shape=(dim, dim)).tocsr()
    return P, indices


# Helpers for distributing draws among levels and neighbors

def bounded_partitions_generator(p, y):
    """Yield all ways to share p draws across positions with limits y.

    Each result x sums to p and satisfies 0 <= x[i] <= y[i]. In this model,
    a limit of zero prevents a draw from going to an empty trust level."""
    n = len(y)
    x = [0] * n

    def backtrack(i, remaining):
        """Try each allowed count and pass the remaining draws to the next position."""
        if i == n - 1:
            # Only the last position remains, so its count is already determined.
            if 0 <= remaining <= y[i]:
                x[i] = remaining
                yield tuple(x)
            return

        max_xi = min(y[i], remaining)
        for v in range(max_xi + 1):
            x[i] = v
            yield from backtrack(i + 1, remaining - v)

    yield from backtrack(0, p)


# Both caches below keep previous results in RAM until cleared or the process exits.
@lru_cache(maxsize=None)
def _bounded_partitions_cached(p: int, caps: tuple) -> tuple:
    """Reuse the same draw allocations whenever the limits match."""
    return tuple(bounded_partitions_generator(p, caps))


@lru_cache(maxsize=None)
def partitions_with_max_size(n: int, max_partition_size: int) -> tuple:
    """Split n draws among at most max_partition_size selected neighbors.

    For three draws and two available neighbors, the possible patterns are
    (3,) and (2, 1). The probability calculation accounts for which neighbor
    received each count, so we list each pattern only once."""
    if n < 0 or max_partition_size <= 0:
        return ()
    if n == 0:
        return ((0,),)
    def _helper(remaining, max_part, k_left, prefix):
        """Keep the parts in descending order to avoid counting rearrangements twice."""
        if remaining == 0:
            yield prefix
            return
        if k_left == 0:
            return
        for x in range(min(remaining, max_part), 0, -1):
            yield from _helper(remaining - x, x, k_left - 1, prefix + (x,))
    return tuple(_helper(n, n, max_partition_size, ()))
