# The Cubic Tail of Inverse Susceptibility, Cauchy-Exponent Cancellations, and Higher-Order Expansion Laws in Long-Range Ising Magnets

**Preprint DOI:** [10.5281/zenodo.25647901](https://doi.org/10.5281/zenodo.25647901)

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem, Jerusalem, Israel; work done while in research partnership with Axia, BRAG Research Partnership)

## Overview

This repository contains the LaTeX source, compiled PDF, six publication-grade vector figures, live-verified bibliography metadata, and self-contained verification script for *The Cubic Tail of Inverse Susceptibility, Cauchy-Exponent Cancellations, and Higher-Order Expansion Laws in Long-Range Ising Magnets*.

For ferromagnetic Ising models on $\mathbb{Z}^d$ with power-law pair couplings $K(x) \sim \kappa |x|^{-d-\alpha}$ ($\alpha > 0$) and arbitrary finite zero-field susceptibility $\chi < \infty$ (with no small-core or spread-out requirement), we establish:

1. **Uniform cumulant hierarchy and cubic inverse tail (Lemma 1, Theorem 1):** Absolute convergence of all cumulant sums, $Q \in \ell^1$, $D(x) = Q(x) + K(x) = O(r^{-3(d+\alpha)})$, and $Q(x) = -K(x) - \frac{u_4^2}{6\chi^2} K(x)^3 + O_\eta(r^{-3(d+\alpha)-\eta})$.
2. **Minimum-image torus scattering, ordinary sign reversal, and missing-bond bias (Theorems 2–4, Corollary 1):** Sharp cubical scattering limits for both $1/S_L$ and $1/S_L + \hat{K}_L$, exact subleading spin tail $G(x) - \chi^2 K(x) \sim \chi^3\kappa^2 C_\alpha |x|^{-d-2\alpha}$ reversing sign across $\alpha = 1$, negative-approach missing-bond law $\chi_L^{-1} - m_L = \chi^{-1} + \frac{u_4}{2\chi} M_L + O_\eta(L^{-\mu-\eta})$, and a three-mode curvature estimator.
3. **Three-dimensional Cauchy expansion and core cancellations (Theorems 5–6, Corollary 2):** Full directional expansion of $G(x)$ through $r^{-12}$ at $d = 3, \alpha = 1$, constructive cancellation of all four spin corrections by strictly positive finite cores, and explicit nearest-neighbor sign reversal at $t_\kappa = -B_0 + \frac{\pi^4}{2}\kappa + O(\kappa^{4/3})$.
4. **Three-propagator amputation, persistence of $r^{-14}$, and fifth-order vertex cusps (Theorems 7–10, Corollary 3):** Exact three-propagator amputation representation of $D(x)$, expansion of $D$ and $G$ through $r^{-16}$, tuning of all six spin corrections to zero by a 251-parameter positive core while a strictly positive $r^{-14}$ inverse correction persists, divergence of the fifth absolute vertex moment with a sharp $|k|^5$ cusp in $R_4(k)$, and the positive $L^{-3}$ finite-size vertex-moment bias.
5. **Exact $r^{-17}$ cancellation, borderline logarithms, sixth-cumulant recovery, and pMTJ protocols (Theorems 11–12, Corollary 4, Propositions 1–2):** Exact cancellation of $r^{-17}$ at $\alpha = 1$, sign-switching finite part $C(\mu)$ on $(3, 7)\setminus\{4, 6\}$ with logarithmic terms at $\alpha = 1/2, 3/2$, parameter-free cubical scattering ratio $\mathcal{A}_L \to 9.75655234$, universal recovery of $u_6$ from restricted four-spin correlations, ferromagnetic Lee–Yang strict sign bounds, exact four-spin and two-block identities, and a programmable pMTJ/FPGA measurement forecast.

## Repository Contents

- `tex/main.tex` — Complete self-contained LaTeX manuscript (12 Theorems, 1 Lemma, 4 Corollaries, 2 Propositions, linked Table of Notation).
- [`tex/main.pdf`](tex/main.pdf) — Compiled manuscript.
- `tex/figures/*.pdf` — Six vector PDF figures regenerated from `code/verify_and_plot.py`.
- `code/verify_and_plot.py` — Independent 60-digit `python-flint` ARB, exact $2^{16}$-state Walsh, 27-spin transfer-matrix, 3D Cauchy lattice-sum, Lee–Yang root, Markov protocol, and 3D FK cluster Monte Carlo verification and figure-generation script.
- `data/verification_summary.json` — Machine-readable summary of all ARB certificates and numerical checks.
- `data/verified_refs.json` — Live-verified arXiv and primary-source reference metadata.

## Reproducibility

```bash
python code/verify_and_plot.py
cd tex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

Requires Python 3 with `numpy`, `scipy`, `matplotlib`, and `python-flint`.

## Math Brain Program

This work was carried out within the Math Brain program ([math-brain-public](https://github.com/yspennstate/math-brain-public)) and the Brain framework ([brain-framework-public](https://github.com/yspennstate/brain-framework-public)).
