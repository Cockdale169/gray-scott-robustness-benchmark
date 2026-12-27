# Research Design and Experimental Protocol

**Project:** TURING LAB — Computational Morphogenesis Research  
**Workstream:** Team A — Literature and Research Design  
**Title:** *Numerical Robustness of Pattern Formation in Reaction–Diffusion Systems: A Sensitivity Study of the Gray–Scott Model*  

---

## 1. Central Research Question

> **To what extent are emergent morphologies in the two-dimensional Gray–Scott reaction–diffusion system robust to changes in spatial resolution, temporal integration step size, and stochastic initial perturbations, and can quantitative spatial-morphological descriptors distinguish genuine pattern stability from numerical discretization artifacts more reliably than visual inspection or pixel-level image similarity alone?**

---

## 2. Refined Research Hypotheses and Falsification Criteria

Each hypothesis is paired with an explicit null hypothesis ($H_0$) and quantitative test criteria so that experimental data can genuinely support, qualify, or reject it.

### Hypothesis 1 (H1) — Discretization Sensitivity
- **Alternative ($H_1$):** Varying spatial resolution ($N \in \{128, 256, 512\}$ at fixed physical domain $L$) and temporal integration step size ($\Delta t$ across three controlled regimes relative to the explicit stability bound) produces statistically measurable shifts in emergent morphological descriptors (characteristic wavelength $\lambda_c$, pattern area fraction $\phi_V$, connected-component density, and temporal stability $\|\Delta V / \Delta t\|_2$) across Gray–Scott regimes, with regime-dependent sensitivity.
- **Null ($H_{0,1}$):** Emergent morphological descriptors do not differ significantly across spatial resolutions or time-step conditions within a given parameter regime (effect sizes negligible, $\eta^2 < 0.01$, and $p \ge 0.05$ after multiple-comparison correction).
- **Falsification / Qualification:** H1 is rejected if all descriptors remain invariant within stochastic seed noise across resolutions and $\Delta t$; it is qualified if sensitivity is strong for spatial resolution (e.g., coarse $128 \times 128$ under-resolution) but negligible for $\Delta t$ within the CFL-stable range, or vice versa.

### Hypothesis 2 (H2) — Insufficiency of Visual Similarity
- **Alternative ($H_2$):** Simulation outputs that appear qualitatively similar in visual morphology (same nominal pattern class, e.g., spots or labyrinths) can exhibit statistically significant differences in quantitative spatial statistics (wavelength, area fraction, component count, or spectral peak width) when generated under different spatial resolutions or time-step conditions.
- **Null ($H_{0,2}$):** Whenever two numerical conditions yield the same qualitative visual pattern class, their quantitative morphological descriptors are statistically indistinguishable.
- **Falsification / Qualification:** Tested by comparing quantitative morphological metrics among runs that retain the same visual pattern class across $128^2, 256^2, 512^2$ and $\Delta t$ levels.

### Hypothesis 3 (H3) — Superiority of Quantitative Morphological Descriptors Over Pixel-Level Similarity
- **Alternative ($H_3$):** Phase-invariant quantitative descriptors (radially averaged PSD / characteristic wavelength $\lambda_c$, spatial autocorrelation length, area fraction $\phi_V$, connected-component statistics, and Euler characteristic) discriminate between *genuine morphological regime/discretization shifts* and *stochastic seed variability* more accurately than pixel-level similarity metrics (RMSE, pixel Pearson $r$, SSIM).
- **Null ($H_{0,3}$):** Pixel-level similarity metrics separate across-regime/across-discretization pairs from within-condition seed pairs at least as well as (or better than) quantitative morphological descriptors.
- **Falsification / Qualification:** Evaluated via signal-to-noise discrimination ratios (e.g., ratio of between-condition distance to within-condition seed distance, or ROC-AUC / silhouette separation scores) comparing pixel-level metrics against morphological feature vectors.

### Hypothesis 4 (H4) — Stochastic Perturbation Invariance of Statistical Morphology
- **Alternative ($H_4$):** Distinct random initial perturbations (5 independent seeds) under identical parameters and numerical discretization produce markedly different pixel-level spatial realizations (low pixel correlation / high RMSE) while preserving narrow, reproducible distributions of statistical morphological descriptors (low coefficient of variation in $\lambda_c$, $\phi_V$, and component density).
- **Null ($H_{0,4}$):** Different random initial seeds either converge to identical pixel-level realizations or induce large, unsystematic variance in statistical morphological descriptors comparable to cross-regime or cross-resolution variance.
- **Falsification / Qualification:** Tested via within-condition seed-to-seed pixel similarity vs. morphological coefficient of variation ($\text{CV} = \sigma / \mu$) and bootstrap 95% confidence intervals.

---

## 3. Mathematical Model Specification

We study the dimensionless two-dimensional Gray–Scott reaction–diffusion system (Gray & Scott, 1983, 1984; Pearson, 1993) on a square physical domain $\Omega = [0, L]^2$ with periodic boundary conditions:

$$\frac{\partial U}{\partial t} = D_u \nabla^2 U - U V^2 + F(1 - U)$$

$$\frac{\partial V}{\partial t} = D_v \nabla^2 V + U V^2 - (F + k) V$$

where:
- $U(\mathbf{x}, t) \ge 0$ is the dimensionless concentration of the feed substrate;
- $V(\mathbf{x}, t) \ge 0$ is the dimensionless concentration of the autocatalyst;
- $D_u, D_v > 0$ are the diffusion coefficients, fixed at Pearson's (1993) canonical physical scaling $D_u = 2.0 \times 10^{-5}$, $D_v = 1.0 \times 10^{-5}$ ($D_u / D_v = 2$) on physical domain $L = 2.5$ (so that at $N = 256$, $\Delta x = L / 256 \approx 9.7656 \times 10^{-3}$ and $D_u / \Delta x^2 \approx 0.2097$, matching Pearson, 1993, and closely aligning with the effective discrete diffusivity $D_u = 0.21, D_v = 0.105$ of TURING LAB's `presets.ts`);
- $F > 0$ is the dimensionless feed rate;
- $k > 0$ is the dimensionless kill/decay rate.

### Critical Discretization Invariant (Physical-Domain Refinement)
To test **true numerical spatial convergence** rather than finite-domain scaling, the physical domain $L = 2.5$ and physical diffusivities $(D_u, D_v)$ MUST remain constant across all resolutions $N \in \{128, 256, 512\}$. Thus:

$$\Delta x(N) = \frac{L}{N} \in \{0.01953125,\; 0.009765625,\; 0.0048828125\}$$

For a 5-point finite-difference Laplacian on a 2D periodic grid, the explicit forward Euler diffusion stability limit is:

$$\Delta t_{\max}(N) = \frac{\Delta x(N)^2}{4 D_u}$$

yielding:
- $N = 128$: $\Delta t_{\max} \approx 4.768$
- $N = 256$: $\Delta t_{\max} \approx 1.192$
- $N = 512$: $\Delta t_{\max} \approx 0.298$

*(Note for Team B & Team C: If a 9-point isotropic Laplacian stencil is used, the exact von Neumann stability limit must be computed analytically and documented by Team B/E; e.g., for the standard 9-point stencil with weights $0.2$ cardinal, $0.05$ diagonal, $-1.0$ center, $\lambda_{\max} = 2.4 / \Delta x^2$ instead of $4.0 / \Delta x^2$, shifting $\Delta t_{\max} = \Delta x^2 / (2.4 D_u)$.)*

### Boundary and Initial Conditions
- **Boundary Conditions:** Periodic boundary conditions on $\Omega = [0, L]^2$ for the primary factorial experiment (matching Pearson, 1993, and eliminating boundary-layer confounding from bulk spatial statistics). Zero-flux (Neumann) boundary conditions are tested separately in Team E's validation suite.
- **Initial Conditions (Resolution-Independent Physical Seeding):** Because the trivial state $(U, V) = (1, 0)$ is linearly stable, pattern formation requires finite-amplitude localized perturbations (Doelman et al., 1997). To ensure fair comparison across $N \in \{128, 256, 512\}$, initial perturbations MUST be defined in **physical coordinates** $(x, y) \in [0, L]^2$ (e.g., $M$ circular/square seed patches of fixed physical radius $r_0$ placed at deterministic-per-seed physical coordinates $(x_i, y_i) \in [0, L]^2$ with $U = 0.50$, $V = 0.25$, plus low-amplitude band-limited or downsampled-from-master-grid Gaussian noise $\epsilon \sim \mathcal{N}(0, \sigma^2)$ with $\sigma = 0.01$). Defining initial conditions in physical space prevents resolution-dependent initial energy bias.

---

## 4. Full Factorial Experimental Design

### 4.1 Factors and Levels

1. **Factor A — Parameter Regime (3 levels, verified via preliminary runs by Team C):**
   Selected from Pearson (1993) and cross-referenced with TURING LAB (`src/engine/presets.ts`) to span three qualitatively and dynamically distinct pattern classes:
   - **Regime 1 — Spots / Mitosis (`spots`):** $F = 0.030, k = 0.062$ (isolated self-replicating circular spots; positive Euler characteristic $\chi > 0$).
   - **Regime 2 — Labyrinth / Stripes (`labyrinth`):** $F = 0.029, k = 0.057$ (interconnected uniform-width stripes/labyrinthine channels; near-zero/negative $\chi$).
   - **Regime 3 — Coral / Branching or Pulsating Waves (`coral` or `waves`):** Candidate 3A: $F = 0.054, k = 0.062$ (branching/coral growth); Candidate 3B: $F = 0.014, k = 0.045$ (dynamic traveling/pulsating waves, providing a strong non-stationary contrast). **Team C must execute preliminary verification runs at $N = 256$ before locking the final 3 regimes** to confirm all three produce robust, non-extinct, visually distinct patterns within the target simulation horizon $T_{\text{final}}$ (e.g., $T_{\text{final}} = 5000$ to $10000$ dimensionless time units).

2. **Factor B — Spatial Resolution (3 levels, fixed physical domain $L = 2.5$):**
   - $N = 128 \times 128$ ($\Delta x = L / 128$)
   - $N = 256 \times 256$ ($\Delta x = L / 256$, Pearson 1993 baseline)
   - $N = 512 \times 512$ ($\Delta x = L / 512$, high-resolution reference)

3. **Factor C — Temporal Integration Step Size (3 levels, CFL-normalized for cross-resolution comparability):**
   Because $\Delta t_{\max}(N) \propto \Delta x(N)^2$, choosing a single unscaled $\Delta t$ (e.g., $\Delta t = 1.0$) would be unconditionally unstable at $N = 512$ ($\Delta t_{\max} \approx 0.298$ for 5-point Forward Euler). Therefore, we define three **dimensionless diffusion-number (CFL-fraction) levels** $\alpha = \Delta t / \Delta t_{\max}(N)$:
   - **Fine ($\Delta t_{\text{fine}}$):** $\alpha = 0.20$ (20% of explicit stability limit; high temporal accuracy)
   - **Medium ($\Delta t_{\text{med}}$):** $\alpha = 0.50$ (50% of explicit stability limit; standard working step)
   - **Coarse ($\Delta t_{\text{coarse}}$):** $\alpha = 0.85$ (85% of explicit stability limit; near-stability boundary stress test)
   *(In addition, Team E will run fixed-$\Delta t$ temporal convergence tests at fixed $N = 256$ across $\Delta t \in \{0.1, 0.25, 0.5, 1.0\}$ and compare Forward Euler against RK4 to measure formal temporal convergence order $O(\Delta t^p)$.)*

4. **Factor D — Stochastic Initial Perturbation (5 independent random seeds):**
   - `seed` $\in \{101, 202, 303, 404, 505\}$ (fixed, documented PRNG seeds generating distinct spatial seed placements and perturbation fields).

### 4.2 Total Run Matrix
$$3\text{ regimes} \times 3\text{ resolutions} \times 3\text{ time-step levels} \times 5\text{ seeds} = \mathbf{135\text{ primary experimental runs}}$$

If wall-clock compute constraints at $512 \times 512$ with $\alpha = 0.20$ (which requires $\sim 16\times$ more time steps than $256 \times 256$ at $\alpha = 0.85$) make full $T_{\text{final}} = 10000$ infeasible for all 15 runs in that cell, Team C should optimize the solver (e.g., vectorized NumPy/SciPy or Numba JIT, or select a scientifically coherent $T_{\text{final}}$ verified to reach quasi-steady morphology) and document exact execution times and any scope adjustments transparently. Never fabricate missing runs.

---

## 5. Quantitative Metrics and Statistical Analysis Plan

### 5.1 Four Metric Families (Team D)
1. **Pixel-Level Similarity** (after downsampling higher resolutions to a common $128 \times 128$ evaluation grid via area averaging when comparing across resolutions):
   - Root Mean Squared Error (RMSE)
   - Pixel-wise Pearson correlation coefficient ($r_{\text{pixel}}$)
   - Structural Similarity Index Measure (SSIM; Wang et al., 2004)
2. **Spatial-Frequency & Correlation Descriptors:**
   - 2D radially averaged Power Spectral Density (PSD), dominant physical wavenumber $k_{\max}$ ($\text{unit}^{-1}$), characteristic physical wavelength $\lambda_c = 2\pi / k_{\max}$, and spectral entropy / peak full-width at half-maximum (FWHM).
   - Radially averaged spatial autocorrelation $C(r)$ and first zero-crossing / correlation length $\xi$.
3. **Statistical Morphology & Topology (after Otsu or fixed-threshold binarization of $V$, e.g., $V > V_{\text{th}}$ with sensitivity check):**
   - Pattern area fraction $\phi_V = \frac{1}{|\Omega|} \int_\Omega \mathbb{I}(V > V_{\text{th}})\, d\mathbf{x}$.
   - Connected-component count per unit physical area ($\rho_{\text{cc}}$), mean physical component area, area coefficient of variation, and mean circularity.
   - Normalized boundary length (perimeter density) and 2D Euler characteristic density $\chi / L^2$ (Mecke, 1996).
   - Concentration moments: spatial mean $\bar{V}$, spatial standard deviation $\sigma_V$, and skewness.
4. **Temporal Dynamical Stability:**
   - Final-window rate of change $\|\Delta V / \Delta t\|_2$ (normalized by grid size) over the last 10% of simulated time.
   - Temporal variance of $\bar{V}(t)$ and $\phi_V(t)$ over the final 20% of the simulation.

### 5.2 Statistical Inference Protocol
- **Unit of Analysis:** One complete simulation run ($n = 135$ total; $n = 5$ independent seed replicates per cell). Individual pixels and time frames are **never** treated as independent observations.
- **Descriptive Statistics:** Report cell means, standard deviations, medians, interquartile ranges (IQR), coefficients of variation (CV), and nonparametric bootstrap 95% confidence intervals (10,000 resamples).
- **Hypothesis Testing:**
  - For H1 & H2: Within each regime, perform two-way factorial analysis (Resolution × Time-step) on each morphological descriptor using both parametric two-way ANOVA (reporting partial $\eta^2$) and nonparametric rank-based / Kruskal–Wallis tests (reporting $\epsilon^2$ effect sizes) to ensure robustness against non-normality, with Holm–Bonferroni correction for multiple comparisons.
  - For H3: Compute pairwise distances across all 135 runs using (a) pixel-level dissimilarity ($1 - \text{SSIM}$, RMSE) and (b) standardized morphological feature vectors (Euclidean / Mahalanobis distance). Quantify discrimination between *same-regime/same-discretization (different seeds)* vs. *different-discretization* and *different-regime* pairs using ROC-AUC and Cohen's $d$ / Cliff's $\delta$.
  - For H4: Compare within-cell (across-seed) pixel similarity distributions against within-cell morphological CVs and intraclass correlation coefficients (ICC).

---

## 6. Reproducibility and Metadata Requirements

Every simulation run must be logged in `experiments/experiment_log.csv` and paired with `experiments/experiment_config.json`, recording:
- `experiment_id` (e.g., `GS_spots_N256_dtMed_s101`)
- `model_id` (`gray_scott_2d_periodic`)
- `regime`, `F`, `k`, `Du`, `Dv`, `L`
- `N`, `dx`, `integrator`, `stencil`, `dt`, `cfl_fraction`, `T_final`, `n_steps`
- `boundary_condition`, `seed`, `init_protocol`
- `python_version`, `numpy_version`, `timestamp_utc`, `wall_time_s`
- `status` (`completed` / `unstable` / `failed`), `nan_detected`, `min_U`, `max_U`, `min_V`, `max_V`
- `raw_data_path`

This protocol ensures complete end-to-end traceability from mathematical specification to statistical figures and manuscript tables.
