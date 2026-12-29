# An Entropy Bound and Optimal Variance Laws for Eigenstates at a Floquet Impurity

**Zenodo Preprint:** DOI [10.5281/zenodo.25643524](https://doi.org/10.5281/zenodo.25643524) — [Zenodo Record 25643524](https://zenodo.org/record/25643524)

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary

This repository contains the manuscript, reproducible certified verification and plotting script (`python-flint` ARB interval arithmetic, exact one-body diagonalizations, full $2^L$-state occupation enumerations, and full spin-space complex Schur checks), and six vector PDF figures for *An Entropy Bound and Optimal Variance Laws for Eigenstates at a Floquet Impurity*.

### Main Results (Theorems 1--12, Proposition 1, Corollaries 1--2)

1. **Stationary entropy cost and exact weak-ETH criterion (Theorems 1--2).** A finite-volume relative-entropy inequality $\log D - S(\rho) \ge D(\sigma\|\tau_d) + T D(\eta\|\sigma\otimes\tau_q)$ yields exponential weak eigenstate thermalization (ETH) at a boundary impurity uniformly over all Floquet eigenbases and dual-unitary (DU) leads if and only if the single-collision channel $\Phi$ has only scalar fixed matrices.
2. **Exchange defect bounds, fermionic crossover, and phase switch (Theorems 3--4, Proposition 1).** For an exchange defect $G_\theta$, we prove explicit exponential tails $\Pr(\pm z_j \ge m) \le e^{-(1+T\kappa)I(m)}$, a finite-time witness without the DU assumption, the exact non-Gaussian weak-coupling crossover law on a fermionic SWAP lead at scale $h_N = N(1-c)$, the exact large-deviation rate function $J(m)$ in the double limit $h_N \to \infty, c \to 1$, and a $\beta \in \{0, \pi\}$ phase-switch protocol with identical early correlations yet contrast $\Delta_L = 4c^L(1-c^2)$ and distinct zero-coupling variances ($1$ versus $1/2$).
3. **Inhomogeneous dual-unitary rings (Theorem 5).** Two-sided prefix bounds yield exact block reset $\Phi^b(x) = \tau_{q^{2b}}\mathrm{Tr}\,x$, simultaneous weak ETH on all intervals of length up to $(\tfrac12-\gamma)\log_q L$, and quantitative stability under local perturbations $\|G - G_*\|_\infty \le e$.
4. **Imperfect open leads and exact worst-case transverse variance (Theorems 6--7, Corollary 1).** Single-crossing prefix entropy invariance upgrades the DU entropy cost to full length $T=N$ and gives optimal scaling $\min(N, 1/e)$ under bond channel-norm caps $\delta_j \le e_j$. Over all leads (including interacting gates) and all eigenbases ($N \ge 2$), the exact maximum transverse variance is $w = [1 + R(c)\sum_{i=1}^N \prod_{j=1}^{i-1} R(e_j)]^{-1}$, attained by a localized reflection mode, while a small common bath phase forces failure of weak ETH ($V_Z \ge w_\infty^2/16$) in every eigenbasis at every size.
5. **Longitudinal obstruction, sharp Gaussian $N^{-1}+e^2\log(1/e)$ law, and fixed-threshold scale (Theorems 8--12, Corollary 2).** We prove a strict longitudinal obstruction below $[1+R(c^2)H]^{-1}$, solve the exact free and pairing (`SO(4)` Majorana) zero-cap optimization in closed form with exact $2c^2/[(1-c^2)^2 N^2]$ gap, establish the sharp Gaussian longitudinal variance order $N^{-1} + e^2\log(1/e)$ realized across all lengths and all eigenbases by a single Rudin--Shapiro multi-frequency resonance profile, and prove that fixed-threshold counts ($0 < m < 1$) instead decay exponentially at scale $J_* = \min(N, e^{-2})$ without any logarithm.

## Repository Contents

- `tex/main.tex` — Self-contained LaTeX manuscript (with full linked Table of Notation).
- [`tex/main.pdf`](tex/main.pdf) — Compiled PDF manuscript.
- `tex/figures/*.pdf` — Six publication vector PDF figures (`fig1`--`fig6`).
- `code/verify_and_plot.py` — Independent `python-flint` ARB + exact matrix / spin-Schur verification script regenerating all numerical checks and figures.
- `data/verified_refs.json` and `data/verification_summary.json` — Live-verified bibliographic metadata and numerical certificate outputs.

## Reproduction

```bash
python code/verify_and_plot.py
cd tex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

## Acknowledgments & AI Assistance

This work was developed with the Math Brain autonomous mathematical research infrastructure. AI coding and mathematical reasoning systems (Codex `gpt-6.3-astra`, Gemini `agy`, and Claude `claude-sonnet-5-6`) assisted with proof drafting, independent verification coding, literature cross-checks, and line-by-line blind mathematical auditing; all claims and files were verified before release.
