# MIMO Detection via Semidefinite Relaxation

QPSK MIMO detection solved with a convex (semidefinite) relaxation of the maximum-likelihood problem. The relaxation is solved with an off-the-shelf interior-point solver (CVX + SDPT3) and with a custom low-complexity projected gradient descent (PGD) algorithm, and both are compared in terms of detection quality (BER/SER), approximation ratio, iterations and computation time.



## Problem

Generic `N`-input `M`-output model:

```
y_c = H_c s_c + v_c
```

with `s_c` in `{±1 ± j}^N` (QPSK), a known channel `H_c` and complex white Gaussian noise `v_c`. The goal is to detect `s_c` from `y_c` in the maximum-likelihood sense.

**Real-valued formulation.** Stacking real and imaginary parts gives `x in {±1}^n` with `n = 2N`, and the ML detector becomes the non-convex binary least-squares problem

```
minimize   ||y - Hx||^2
subject to x_i^2 = 1,  i = 1..n
```

**Semidefinite relaxation (SDR).** Lifting `X = x x^T` and dropping the rank-1 constraint yields the convex SDP

```
minimize   tr(QX) - 2 b^T x + c          (Q = H^T H, b = H^T y, c = y^T y)
subject to diag(X) = 1,   [X x; x^T 1] >= 0
```

or, in homogenized form, `minimize tr(CZ)` subject to `diag(Z) = 1`, `Z >= 0`, with `Z` of size `(n+1) x (n+1)`.

**Recovering a binary solution** from the relaxed one:
1. Direct (sign) rounding.
2. Gaussian randomization (`xi ~ N(0, Z)`, best of `K = 1000` candidates, never worse than direct rounding), following Luo, Ma, So, Ye and Zhang.

## Repository contents

| File | Description |
|------|-------------|
| `MIMO_detection_Q2.m` | Solves the SDR with CVX (SDPT3). Monte Carlo over SNR (100 noise realizations per SNR): BER, SER, approximation ratio `gamma = f / f_SDR` (compared with the low-SNR bound of 5.5 from Goemans-Williamson-type results), solver time and iterations. |
| `MIMO_detection_Q3.m` | Low-complexity PGD vs. CVX. Convergence analysis on the original dataset (objective gap, projection error, distance to the CVX solution, time) and Monte Carlo comparison (20 trials per SNR) of BER, SER, gap and time. |
| `MIMO_PGD_param_search.m` | Grid search over the PGD parameters (step size factor `eta`, inner projection iterations `J`) and SNR, using the number of eigendecompositions needed to reach a target gap as the cost metric. |

## Low-complexity algorithm (PGD)

Projected gradient descent on the feasible set `{Z >= 0, diag(Z) = 1}`:

- **Gradient step:** `Y = Z - alpha * C0`, with `alpha = eta / ||C0||_2` and `C0` the off-diagonal part of `C` (the diagonal is constant because `diag(Z) = 1`).
- **Approximate projection:** projection onto the PSD cone via eigendecomposition, with `J` dual-ascent steps on the diagonal constraint.
- **Feasibility restoration:** rescaling `Z = P ./ (d d^T)` with `d = sqrt(diag(P))`.

The parameter search selects `eta = 50`, `J = 1`, and an iteration limit of `K = 1500`, used in `MIMO_detection_Q3.m`.

## Requirements

- MATLAB
- [CVX](http://cvxr.com/cvx/) with the SDPT3 solver
- `mimo_detection.mat`: dataset provided by the course (variables `Hc`, `yc`, `sc`). It is not included in this repository.

## Usage

1. Install CVX and run `cvx_setup`.
2. Place `mimo_detection.mat` in the same folder as the scripts.
3. Run any script from MATLAB:

```matlab
MIMO_detection_Q2          % SDR with CVX: BER, SER, gamma, solver time
MIMO_PGD_param_search      % PGD parameter grid search (slow: runs CVX references)
MIMO_detection_Q3          % PGD vs. CVX comparison
```

Each script sets `rng(0)` for reproducibility and prints result tables to the console and generates the figures. The Monte Carlo runs can take a while, so reduce `num_trials` for quick tests.

## Reference

Z.-Q. Luo, W.-K. Ma, A. M.-C. So, Y. Ye and S. Zhang, "Semidefinite Relaxation of Quadratic Optimization Problems," *IEEE Signal Processing Magazine*, vol. 27, no. 3, May 2010.

## Authors

Nicolás Cárdenas Chiva and Miguel Robles Uriel 

MSc Electrical Engineering (Signals, Networking and Sensing), TU Delft.
