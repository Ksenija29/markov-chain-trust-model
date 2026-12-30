# Markov Chain Trust Model

This repository contains Python code and numerical examples for a discrete-time Markov chain model of trust reinforcement and decay.

The code enumerates recurrent macrostates, constructs a sparse transition probability matrix and computes the stationary probability vector using the power method. A separate script identifies transient macrostates reachable when all neighbours start with zero trust.

The analysis functions calculate the mean and standard deviation of total trust, the normalised and unnormalised stationary state entropy, and the number of recurrent macrostates.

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

## Illustration of trust dynamics

[![Trust levels of 18 neighbours over nine time steps and counts of positive ties by trust level](FIGURES/trust-distinct.png)](FIGURES/trust-distinct.pdf)

**Figure 1. Distinct and repeated contacts.** Each column shows one time step. White dots mark the two selected neighbours, and the colours show their trust levels. The bars below count neighbours with positive trust, grouped by level.

In panel (a), each contact is with a different neighbour. From $t=3$ onwards, six neighbours have positive trust, two at each of levels 1, 2 and 3. In panel (b), neighbour 5 is selected again at $t=4$. Its trust rises from 3 to the maximum of 5. At that step, five neighbours have positive trust, compared with six in panel (a).

## State network graphs

Each vertex represents a macrostate. The number inside the vertex identifies that macrostate within the graph. Arrows show possible transitions in one time step, with thicker arrows indicating higher probabilities. A loop means that the macrostate can remain unchanged.

**Red** vertices are transient and **light blue** vertices are recurrent. Each graph starts from state 0, where all neighbours have zero trust. All three examples use $b=1$ and $p=1$.

| Figure | Neighbours $n$ | Trust levels $k$ | Reinforcement $a$ | Reachable transient states | Recurrent states |
|---|---:|---:|---:|---:|---:|
| 2a | 10 | 10 | 1 | 1 | 45 |
| 2b | 20 | 4 | 1 | 1 | 5 |

### Figure 2a. A recurrent class of 45 macrostates

![State 0 leads to a network of 45 recurrent macrostates](FIGURES/State_network_graph_n10_k10_a1_p1.webp)

The chain enters the recurrent class after one step. State 0 is the only transient macrostate reachable from the all-zero initial condition.

### Figure 2b. One-step transition probabilities

![Red state 0 leads to blue state 1 with probability one. Five recurrent states and their transition probabilities are shown.](FIGURES/State_network_graph_n20_k4_a1_p1.png)

From state 0, $(20,0,0,0)$, the first selection always produces state 1, $(19,1,0,0)$. Selecting the same neighbour again raises its trust to level 2, giving state 2 with probability $1/20$. Selecting any other neighbour leaves the macrostate unchanged with probability $19/20$, even though the identity of the neighbour at level 1 changes.

## Repository structure

```text
.
├── FIGURES/
├── markov_chain_examples/data/examples/
├── data/markov_chain_results/    # Created when the scripts run
├── ABMCM.py
├── build_markov_chains.py
├── generate_transient_states.py
├── trust_statistics.py
├── requirements.txt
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
| [FIGURES/](FIGURES/) | Trust dynamics, numerical results and heatmaps. |
| `requirements.txt` | Python packages required to run the model. |
| [markov_chain_examples/data/examples/](markov_chain_examples/data/examples/) | Contains selected results that can be analysed without rebuilding the chains. |
| `data/markov_chain_results/` | Default output directory for newly generated results. |

## Installation

The four Python modules require NumPy and SciPy. From the repository root, install them in your Python environment.

```bash
python -m pip install -r requirements.txt
```

## Numerical examples

The example selection covers 18 parameter combinations with $n=10$ and $b=1$. Each row includes all combinations of the listed $a$ and $p$ values.

| Trust levels $k$ | Reinforcement $a$ | Selections $p$ |
|---:|---|---|
| 4 | 1, 2, 3 | 1, 2 |
| 7 | 1, 3, 6 | 1, 2 |
| 10 | 1, 5, 9 | 1, 2 |

The repository includes transient-state files for $k=4$ and $k=7$. For $k=10$, only the recurrent macrostates, transition matrices and stationary vectors are included.

### Data availability

The complete numerical dataset is not included in this repository
due to its large storage requirements. The number of recurrent
macrostates can increase substantially with the model parameters,
resulting in large transition probability matrices, even when
stored in sparse format.

The repository therefore contains a selection of numerical results
for 18 parameter combinations, including transition matrices,
stationary probability vectors, recurrent macrostates and, where
available, transient macrostates.

The figures presented in this repository cover a broader range
of parameter combinations than the included numerical examples.
Additional datasets can be generated using the provided Python
scripts.

### File formats

The five numbers in each filename follow the order `n_k_a_b_p`. For example, `10_4_2_1_2` means $n=10$, $k=4$, $a=2$, $b=1$ and $p=2$.

Let $\mathcal{R}_n$ denote the set of recurrent macrostates.
For simplicity, we use $M=|\mathcal{R}_n|$ to denote the number
of recurrent macrostates and $L$ to denote the number of transient
macrostates reachable from the initial configuration in which
all neighbours have zero trust.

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

folder = Path("markov_chain_examples/data/examples")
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

For macrostate $C$, total trust is $T(C)=\sum_{r=0}^{k-1}r c_r$. The mean and standard deviation describe how **total trust** varies across macrostates under the stationary distribution. Neither quantity is divided by $n$.

$$
\langle T\rangle = \sum_C \pi(C)T(C), \qquad
\sigma_T = \sqrt{\sum_C \pi(C)\bigl(T(C)-\langle T\rangle\bigr)^2}.
$$

Stationary state entropy uses natural logarithms and is measured in nats.

$$
H=-\sum_{C\, :\, \pi(C)>0}\pi(C)\ln\pi(C).
$$

The normalised stationary state entropy is defined as

$$
\widehat{H}_n =
\begin{cases}
\dfrac{H_n}{\ln |\mathcal{R}_n|}, & |\mathcal{R}_n| > 1, \\
0, & |\mathcal{R}_n| = 1,
\end{cases}
$$

where $\mathcal{R}_n$ denotes the set of recurrent macrostates
and $|\mathcal{R}_n|$ its cardinality.

The normalised stationary state entropy takes values between 0 and 1.
For $|\mathcal{R}_n|>1$, it reaches its maximum value of 1 when all
recurrent macrostates are equally probable.

## Selected numerical results

### Normalised and unnormalised stationary state entropy

![Stationary state entropy](FIGURES/entropy_k4_a2_p3.webp)

**Figure 3. Normalised and unnormalised stationary state entropy
for $k=4$, $a=2$, $b=1$ and $p=3$.**

The left panel shows the normalised stationary state entropy
$\widehat{H}_n$, while the right panel shows the unnormalised
stationary state entropy $H_n$ as a function of neighbourhood
size $n$.

The highlighted points indicate a local maximum of the normalised
entropy and the maximum observed value of the unnormalised entropy.
Both quantities decrease with increasing neighbourhood size
beyond these points.

### Stationary state entropy and total trust

[![Stationary state entropy and total trust](FIGURES/panel_k7_a3_p3.png)](FIGURES/panel_k7_a3_p3.pdf)

**Figure 4. Stationary statistics for $k=7$, $a=3$, $b=1$ and $p=3$.**

The left panel shows the dependence of unnormalised stationary
state entropy on neighbourhood size. As $n$ increases from $10$
to $10^7$, stationary state entropy decreases from approximately
6.91 to 0.000224 nats.

The right panel shows the mean and standard deviation of total
trust. Mean total trust decreases from 30.7487 towards 18,
while its standard deviation decreases from 3.1054 to 0.0069.

Both panels use logarithmic axes.

### Mean total trust and its standard deviation

![Mean total trust and standard deviation](FIGURES/avg_trust_k7_a136.png)

**Figure 5. Stationary mean and standard deviation of total trust
for $k=7$ and $b=1$.**

The dependence of mean total trust on neighbourhood size $n$ is
shown for nine combinations of the reinforcement parameter
$a \in \{1,3,6\}$ and the number of interactions per iteration
$p \in \{1,2,3\}$.

Blue, red and green curves correspond to $p=1$, $p=2$ and $p=3$,
respectively. Solid, dashed and dotted lines correspond to
$a=1$, $a=3$ and $a=6$, respectively.

The shaded regions represent one standard deviation above and
below the stationary mean total trust.

As neighbourhood size increases, mean total trust approaches
a limiting value determined by the model parameters, while its
standard deviation decreases towards zero.

The horizontal axis is logarithmic.

#### Number of recurrent and transient macrostates

<table>
  <tr>
    <th width="50%">Number of recurrent macrostates</th>
    <th width="50%">Number of transient macrostates</th>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="FIGURES/Number%20of%20recurrent%20states/recurrent_2_2.png" width="100%">
    </td>
    <td width="50%" align="center">
      <img src="FIGURES/Number_of_transient_states/Number_of_transient_states_a2_p2.png" width="100%">
    </td>
  </tr>
</table>

**Figure 6. Number of recurrent and transient macrostates.**

The left panel shows the number of macrostates belonging to
the recurrent class. The right panel shows the number of
transient macrostates reachable from the initial configuration
in which all neighbours have zero trust.

#### Mean total trust and its standard deviation

| Mean total trust | Standard deviation of total trust |
|:---:|:---:|
| ![Mean total trust](FIGURES/Average%20trust/average_trust_a2_p2.png) | ![Trust standard deviation](FIGURES/Trust_standard_deviation/Trust_standard_deviation_a2_p2.png) |

**Figure 7. Stationary mean and standard deviation of total trust.**

The left panel shows the expected value of total trust, while
the right panel shows its standard deviation under the stationary
distribution.

#### Normalised stationary state entropy

<table align="center" width="50%">
  <tr>
    <th align="center">Normalised stationary state entropy</th>
  </tr>
  <tr>
    <td align="center">
      <img src="FIGURES/Normalised_state_entropy/entropy_a2_p2.png" width="420" alt="Normalised stationary state entropy">
    </td>
  </tr>
</table>

**Figure 8. Normalised stationary state entropy.**

Each cell represents the normalised stationary state entropy
$\widehat{H}_n$ for the corresponding combination of neighbourhood
size $n$ and number of trust levels $k$.

Additional heatmaps for other parameter combinations are
available in the [FIGURES directory](FIGURES/).

