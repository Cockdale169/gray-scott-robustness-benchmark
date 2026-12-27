# Numerical Validation Report

**Project:** TURING LAB — Computational Morphogenesis Research  
**Workstream:** Team E — Numerical Validation and Reproducibility  
**Validation Suite:** `TURING_LAB_RESEARCH/source/validation.py` & `TURING_LAB_RESEARCH/tests/test_validation.py`  
**Raw Validation Artifact:** `TURING_LAB_RESEARCH/data/processed/validation_results.json`  
**Execution Environment:** Python 3.13.5, NumPy 2.5.5, SciPy 1.18.1 (IEEE-754 `float64`)  

---

## 1. Executive Summary

An independent, automated validation suite of **7 numerical verification tests** was executed against the Gray–Scott PDE implementation in `source/model.py` and `source/simulation.py`. **All 7/7 tests passed** in both `validation.py` and `python3 -m unittest discover -s TURING_LAB_RESEARCH/tests -v` (1.140 s total runtime).

Key numerical findings:
- **No Silent Clipping:** Explicit CFL sweeps confirm that instabilities above the von Neumann stability threshold ($\alpha \ge 1.05$) and pre-blow-up concentration overshoots near the boundary ($\alpha = 0.95$, $\max U = 1.914$) are transparently exposed rather than hidden by clamping.
- **Verified Convergence Orders:** Empirical temporal convergence orders match theory ($p_{\text{Euler}} = 1.030$, $p_{\text{RK2}} = 2.008$ against a fine RK4 reference), and both 5-point and 9-point isotropic Laplacian stencils achieve exact second-order spatial accuracy ($p = 2.000$).
- **Exact Conservation & Boundedness:** Periodic and Neumann boundary conditions conserve pure-diffusion discrete mass to machine precision ($2.23 \times 10^{-16}$), and all three production regimes (`spots`, `labyrinth`, `coral`) remain strictly bounded inside $[0, 1]$ without clipping across the experimental CFL range ($\alpha \in \{0.20, 0.50, 0.85\}$).

---

## 2. Summary of Automated Validation Results

| # | Validation Check | Criterion | Measured Result | Status |
| :- | :--- | :--- | :--- | :--- |
| 1 | CFL Stability Sweep ($N=128$, 5-pt Euler) | Stable for $\alpha \le 0.95$; flagged for $\alpha \ge 1.05$ | $\alpha \le 0.85$ strictly in $[0,1]$; $\alpha=0.95$ overshoot ($\max U=1.914$); $\alpha \ge 1.05$ `unstable_blowup` | **PASS** |
| 2 | Temporal Convergence (Euler & RK2 vs. RK4) | $p_{\text{Euler}} \approx 1.0$, $p_{\text{RK2}} \approx 2.0$ | $\bar{p}_{\text{Euler}} = 1.030$, $\bar{p}_{\text{RK2}} = 2.008$ | **PASS** |
| 3 | Spatial Laplacian Accuracy & Stencils | $p \in [1.90, 2.10]$ for 5-pt & 9-pt | $p_{5\text{pt}} = 1.999\text{--}2.000$; $p_{9\text{pt}} = 1.996\text{--}2.000$; PDE $L^2$ diff $= 0.01251$ | **PASS** |
| 4 | Boundary Conditions & Mass Conservation | Relative drift $< 10^{-12}$ (periodic & Neumann) | Periodic: $2.23\times 10^{-16}$; Neumann: $2.23\times 10^{-16}$; Dirichlet edge $\bar{V} = 0.0$ | **PASS** |
| 5 | Production Regime Boundedness ($N=128$) | Zero NaN/Inf/negatives, $U,V \in [0, 1]$ | `spots`, `labyrinth`, `coral` all strictly in $[0, 1]$ | **PASS** |
| 6 | Seed & Restart Reproducibility | Bit-exact same-seed & split-restart | Same-seed $\Delta_{\max} = 0.0$; Restart $\Delta_{\max} = 0.0$; Inter-seed $\text{RMSE} = 0.09084$ | **PASS** |
| 7 | Parameter & Steady-State Consistency | Invalid params rejected; ODE residual $< 10^{-14}$ | All invalid inputs rejected; 3 steady states, max residual $3.47\times 10^{-18}$ | **PASS** |

---

## 3. Detailed Numerical Findings

### 3.1 Explicit CFL Stability Sweep and Reaction-Stiffness Discovery
At the coarsest production resolution ($N = 128$, $\Delta x = 2.5/128 = 0.01953125$, $\Delta t_{\max} = \Delta x^2 / (4 D_u) = 4.7684$), Forward Euler with a 5-point Laplacian (`spots`: $F=0.030, k=0.062$, $T=300$) produced:

| CFL Fraction $\alpha$ | $\Delta t$ | Status | Steps Completed / Planned | $\min U$ | $\max U$ | $\min V$ | $\max V$ |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0.20 | 0.9524 | `completed` | 315 / 315 | 0.1958 | 1.0000 | 0.0000 | 0.4911 |
| 0.50 | 2.3810 | `completed` | 126 / 126 | 0.1895 | 1.0000 | 0.0000 | 0.5093 |
| 0.85 | 4.0541 | `completed` | 74 / 74 | 0.1843 | 1.0000 | 0.0000 | 0.5323 |
| 0.95 | 4.5455 | `completed` | 66 / 66 | 0.0644 | **1.9139** | 0.0000 | 0.5687 |
| 1.05 | 5.0000 | `unstable_blowup` | 30 / 60 | -31.18 | +32.79 | 0.0000 | 0.4052 |
| 1.25 | 6.0000 | `unstable_blowup` | 10 / 50 | $-3.68\times 10^{36}$ | $+2.62\times 10^{45}$ | $-2.62\times 10^{45}$ | $+3.68\times 10^{36}$ |

**Important Numerical Limitation Identified (Reaction Stiffness on Very Coarse Grids):**  
An exploratory test conducted at $N = 64$ ($\Delta t_{\max} = 19.07$) revealed that $\alpha = 0.85$ ($\Delta t = 16.0$) blew up (`unstable_nan`) and $\alpha = 0.50$ ($\Delta t = 9.52$) exhibited a tiny negative overshoot ($\min V = -7.25\times 10^{-8}$). This occurs because at $\Delta t \sim 16$, the *reaction kinetics* ($-(F+k)\Delta t \approx -1.47$ and cubic autocatalysis $-U V^2 \Delta t$) contribute substantial stiffness alongside diffusion, tightening the true combined stability limit below the pure-diffusion von Neumann bound $\Delta x^2 / (4 D_{\max})$. At all production resolutions ($N \ge 128$, where $\Delta t \le 4.05$ for $\alpha \le 0.85$), all runs remain strictly inside the combined reaction–diffusion stability region.

### 3.2 Temporal Integration Convergence
Using a deterministic initial condition (`center_square_deterministic`, $N=64, T=20.0$) compared against an RK4 reference solution ($\Delta t_{\text{ref}} = 0.05$):

| $\Delta t$ | Euler $L^2$ Error | Euler Empirical Order | RK2 (Heun) $L^2$ Error | RK2 Empirical Order |
| :---: | :---: | :---: | :---: | :---: |
| 2.00 | $9.281 \times 10^{-4}$ | — | $5.370 \times 10^{-5}$ | — |
| 1.00 | $4.482 \times 10^{-4}$ | 1.050 | $1.330 \times 10^{-5}$ | 2.013 |
| 0.50 | $2.200 \times 10^{-4}$ | 1.027 | $3.307 \times 10^{-6}$ | 2.008 |
| 0.25 | $1.090 \times 10^{-4}$ | 1.014 | $8.245 \times 10^{-7}$ | 2.004 |

### 3.3 Spatial Operator Accuracy & Stencil Comparison
Evaluating $-\nabla_h^2 [\sin(2\pi x/L)\cos(2\pi y/L)]$ against exact $-2(2\pi/L)^2 f$:

| Grid $N$ | 5-pt $L^2$ Error | 5-pt Order | 9-pt Isotropic $L^2$ Error | 9-pt Order |
| :---: | :---: | :---: | :---: | :---: |
| 32 | $2.027 \times 10^{-2}$ | — | $4.043 \times 10^{-2}$ | — |
| 64 | $5.072 \times 10^{-3}$ | 1.999 | $1.014 \times 10^{-2}$ | 1.996 |
| 128 | $1.268 \times 10^{-3}$ | 2.000 | $2.536 \times 10^{-3}$ | 1.999 |
| 256 | $3.171 \times 10^{-4}$ | 2.000 | $6.341 \times 10^{-4}$ | 2.000 |

On a full nonlinear `labyrinth` PDE evolution ($N=128, T=500, \Delta t = 1.0$), the 5-point and 9-point isotropic stencils agreed closely in bulk morphology (area fraction difference $0.00293$, pointwise $L^2$ difference $0.01251$).

---

## 4. Direct Source-Level Audit of the Original TURING LAB Engine

Direct read-only source inspection of the existing TURING LAB web application (`src/engine/grayScott.ts` and `src/engine/presets.ts`) was performed to evaluate whether the browser engine could serve directly as a numerical convergence benchmark. Four critical architectural differences were identified:

1. **Silent Concentration Clamping and NaN Resetting (`src/engine/grayScott.ts`, lines 727–730):** The browser engine replaces non-finite values with `U=1.0, V=0.0` and clamps every cell to `[0, 1]` on every sub-step. While appropriate for interactive stability in a web UI, silent clamping conceals numerical overshoots and instabilities and is unsuitable for numerical robustness research.
2. **Lattice-Unit Parameterization vs. Physical-Domain Refinement (`src/engine/grayScott.ts`, lines 184–237; `presets.ts`, lines 6–13):** The browser engine fixes $\Delta x = 1$ in lattice units (`Du = 0.21, Dv = 0.105`) and uses `resizeGrid()` without scaling diffusivities by $1/\Delta x^2$. Varying `resolution` therefore changes the physical domain size rather than refining the mesh of a fixed continuous PDE.
3. **Implicit Stencil Scaling Factor (`src/engine/grayScott.ts`, lines 711–718):** The browser engine's 9-point stencil uses weights `0.20` (cardinal), `0.05` (diagonal), and `-1.00` (center). By Taylor expansion, this operator equals $0.30\, h^2 \nabla^2 u + O(h^4)$ rather than $1.0\, h^2 \nabla^2 u$, introducing an implicit $0.30\times$ effective diffusivity scale factor.
4. **Precision and Automatic Sub-Stepping (`src/engine/grayScott.ts`, lines 56–59, 614–616):** The browser engine uses `Float32Array` and automatically subdivides `dt` whenever `maxD * dt > 0.24`, preventing controlled single-step CFL stress testing.

Accordingly, direct bit-level equivalence with the browser engine is neither expected nor scientifically desirable; instead, `TURING_LAB_RESEARCH/source/simulation.py` provides an independent, `float64`, unclipped, physical-domain PDE reference implementation.
