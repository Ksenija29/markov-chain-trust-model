 Markov Chain Trust Model

This repository contains Python code and numerical examples for a discrete-time Markov chain model of trust reinforcement and decay.

The code enumerates recurrent macrostates, constructs a sparse transition probability matrix and computes the stationary probability vector using the power method. A separate script identifies transient macrostates reachable when all neighbours start with zero trust.

The analysis functions calculate the mean and standard deviation of total trust, the normalised and unnormalised stationary state entropy, and the number of recurrent macrostates.

## Repository structure

```text
.
├── data/
│   ├── examples/                 # Selected numerical results
│   └── markov_chain_results/     # Created when the scripts run
├── ABMCM.py
├── build_markov_chains.py
├── generate_transient_states.py
├── trust_statistics.py
├── .gitignore
└── README.md
```

## Contents

| Path | Description |
|---|---|
| `ABMCM.py` | Implements the trust update rules and several methods for constructing the transition matrix, including enumeration of ordered draws, selection counts and interactions grouped by trust level. |
| `build_markov_chains.py` | Builds the recurrent chain, computes its stationary distribution and saves the matrix, probability vector and corresponding macrostates. |
| `generate_transient_states.py` | Starts from zero trust and uses the saved recurrent macrostates to identify and save reachable transient macrostates. |
| `trust_statistics.py` | Computes trust statistics and stationary state entropy, and counts distinct rows in a recurrent-state file. |
| `data/examples/` | Contains selected results that can be analysed without rebuilding the chains. |
| `data/markov_chain_results/` | Default output directory for newly generated results. |

## Model

| Parameter | Meaning |
|---|---|
| $n$ | Number of neighbours |
| $k$ | Number of trust levels, from $0$ to $k-1$ |
| $a$ | Increase in trust per selection |
| $b$ | Decrease in trust per time step for an unselected neighbour |
| $p$ | Number of selections per time step |

At each time step, $p$ neighbours are drawn independently and uniformly with replacement. A neighbour selected $j$ times gains $aj$ trust units, up to a maximum of $k-1$. An unselected neighbour loses $b$ units, down to a minimum of zero. The chain construction script uses $b=1$.

A **microstate** lists the trust level of each neighbour. A **macrostate** $C=(c_0,\ldots,c_{k-1})$ counts the neighbours at each level. For example, the microstate $(0,2,0,1)$ corresponds to the macrostate $(2,1,1)$.

The two enumeration procedures use different starting states.

- **Recurrent macrostates** are reached from $C_{\mathrm{ref}}=(n-1,0,\ldots,0,1)$, where one neighbour has maximum trust and the others have zero trust.
- **Reachable transient macrostates** are reached from $C_0=(n,0,\ldots,0)$ and lie outside the recurrent class. Once a path enters the recurrent class, the search stops following that path.

## Installation

The four Python modules require NumPy and SciPy. From the repository root, install them in your Python environment.

```bash
python -m pip install numpy scipy
```

## Numerical examples

The example selection covers 18 parameter combinations with $n=10$ and $b=1$. Each row includes all combinations of the listed $a$ and $p$ values.

| Trust levels $k$ | Reinforcement $a$ | Selections $p$ |
|---:|---|---|
| 4 | 1, 2, 3 | 1, 2 |
| 7 | 1, 3, 6 | 1, 2 |
| 10 | 1, 5, 9 | 1, 2 |

### File formats

The five numbers in each filename follow the order `n_k_a_b_p`. For example, `10_4_2_1_2` means $n=10$, $k=4$, $a=2$, $b=1$ and $p=2$.

Let $M$ be the number of recurrent macrostates and $L$ the number of transient macrostates reachable from zero trust.

| Filename | Shape | Contents |
|---|---|---|
| `P_{n}_{k}_{a}_{b}_{p}.npz` | `(M, M)` | Sparse transition probability matrix in compressed sparse row (CSR) format |
| `pi_{n}_{k}_{a}_{b}_{p}.npy` | `(M,)` | Stationary probability vector |
| `states_{n}_{k}_{a}_{b}_{p}.npy` | `(M, k)` | Recurrent macrostates |
| `states_transient_{n}_{k}_{a}_{b}_{p}.npy` | `(L, k)` | Reachable transient macrostates, when available |

The first three files share the same ordering. If `states[i]` is a macrostate, `pi[i]` is its stationary probability and `P[i, j]` is the probability of moving to `states[j]` in one step. The transient states are stored separately and have no rows in this matrix.

### Analyse an existing example

Run the following Python code from the repository root.

```python
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from trust_statistics import (
    average_trust, trust_std, entropy_unnorm, entropy_norm,
    count_recurrent_macrostates,
)

folder = Path("data/examples")
n, k, a, b, p = 10, 4, 2, 1, 2
tag = f"{n}_{k}_{a}_{b}_{p}"

P = load_npz(folder / f"P_{tag}.npz")
pi = np.load(folder / f"pi_{tag}.npy")
states = np.load(folder / f"states_{tag}.npy")
levels = np.arange(k)

print("Matrix shape", P.shape)
print("Recurrent states", count_recurrent_macrostates(n, k, a, b, p, base_dir=folder))
print("Mean total trust", average_trust(states, pi, levels))
print("Standard deviation of total trust", trust_std(states, pi, levels))
print("Stationary entropy in nats", entropy_unnorm(pi))
print("Normalised entropy", entropy_norm(pi))
print("Stationarity residual", np.linalg.norm(pi @ P - pi, ord=1))

transient_file = folder / f"states_transient_{tag}.npy"
if transient_file.is_file():
    print("Reachable transient states", len(np.load(transient_file)))
```

For this example, the transition matrix has shape `(38, 38)`. There are 38 recurrent macrostates and 2 transient macrostates reachable from zero trust.

## Generate new results

Run the following commands in order from the repository root. The second script reads the recurrent-state file written by the first.

```bash
python build_markov_chains.py 10 4 2 1 2
python generate_transient_states.py 10 4 2 1 2
```

Both scripts use `data/markov_chain_results/` by default. To analyse the new results, change `folder` in the example above to `Path("data/markov_chain_results")`.

To choose a different directory, pass `--output-dir PATH` to the first command and `--base-dir PATH` to the second. The first script requires `--overwrite` to replace existing outputs. The second replaces the matching transient-state file when run again.

### Numerical precision

The builder uses `make_transition_matrix_fast_memory()`, which stores probabilities in single precision. The power method normalises the probability vector after each iteration. Its stopping criterion compares successive normalised vectors. The script also checks the residual $\lVert \pi P-\pi\rVert_1$ against the stored matrix. Rounding can leave this residual above the default tolerance of $10^{-12}$ even after the iteration converges. The script issues a warning in that case.

## Statistical quantities

For a macrostate $C$, let $c_r$ be the number of neighbours
at trust level $r$. The total trust is defined as

$$
T(C)=\sum_{r=0}^{k-1} r c_r.
$$

The stationary mean of total trust is

$$
\langle T\rangle=\sum_C \pi(C)T(C).
$$

The standard deviation of total trust is

$$
\sigma_T=\sqrt{\sum_C \pi(C)(T(C)-\langle T\rangle)^2}.
$$

The stationary state entropy is calculated using the natural
logarithm and is expressed in nats.

$$
H=-\sum_{C:\,\pi(C)>0}\pi(C)\ln\pi(C).
$$

The normalised stationary state entropy is defined as

$$
H_{\mathrm{norm}}=\frac{H}{\ln M},
$$

where $M$ is the number of recurrent macrostates.
For $M=1$, the normalised entropy is defined as zero.

