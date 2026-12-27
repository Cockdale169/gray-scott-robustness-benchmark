# Statistical and Morphological Analysis Report

**Project:** TURING LAB — Computational Morphogenesis Research  
**Workstream:** Team D — Statistical and Morphological Analysis  
**Processed Data Artifacts:**
- `TURING_LAB_RESEARCH/data/processed/morphology_metrics.csv` (135 run-level feature vectors)
- `TURING_LAB_RESEARCH/data/processed/cell_summary.csv` (27 factorial cell summaries with bootstrap 95% CIs)
- `TURING_LAB_RESEARCH/data/processed/statistical_summary.json` (ANOVA, Kruskal–Wallis, Holm–Bonferroni, Cohen's $d$, ROC-AUC)

**Figures Generated (300 DPI PNG + Vector SVG):**
- `figures/main/fig1_model_workflow.{svg,png}` — Mathematical model and factorial computational workflow
- `figures/main/fig2_representative_morphologies.png` — Representative emergent Gray–Scott morphologies ($N = 512$)
- `figures/main/fig3_spatial_resolution_sensitivity.png` — Spatial resolution sensitivity ($128^2, 256^2, 512^2$)
- `figures/main/fig4_temporal_integration_sensitivity.png` — Temporal CFL sensitivity & `coral N=128 coarse` dendritic suppression
- `figures/main/fig5_seed_perturbation_analysis.png` — Stochastic seed perturbation: pixel divergence vs. statistical invariance
- `figures/main/fig6_quantitative_morphology_comparison.png` — PSD, autocorrelation, topological phase portrait, and H3 ROC-AUC benchmark
- `figures/main/fig7_convergence_robustness.png` — Numerical convergence, CFL stability boundary, and variance decomposition
- `figures/supplementary/figS1_temporal_trajectories.png` — Temporal evolution of area fraction $\phi_V(t)$ across resolutions

---

## 1. Methodological Principles and Unit of Analysis

All statistical inferences operate strictly at the level of **independent simulation runs** ($n = 135$ total; $n = 45$ per regime; $n = 5$ independent random seeds per factorial cell). Correlated spatial grid pixels ($N^2$) and temporal checkpoints are aggregated into run-level scalar descriptors before hypothesis testing, strictly avoiding pseudo-replication.

Four mathematically distinct descriptor families were computed for every run (`source/morphology.py`):
1. **Pixel-Level Similarity** (after exact area-averaging block reduction to a common $128 \times 128$ grid): RMSE, pixel-wise Pearson $r$, and periodic Gaussian-windowed SSIM ($\sigma = 1.5$; Wang et al., 2004).
2. **Spatial-Frequency & Autocorrelation:** 2D radially averaged Power Spectral Density $S(k)$, parabolic-interpolated dominant wavenumber $k^*$, characteristic wavelength $\lambda^* = 2\pi / k^*$, normalized spectral entropy, periodic 2D radial autocorrelation $C(r)$, and first zero-crossing correlation length $\xi$.
3. **Integral Geometry & Topology (Mecke, 1996):** Binarized pattern area fraction $\phi_V$ ($V > 0.15$, with Otsu threshold sensitivity recorded), periodic 4-connected component density $\rho_{\text{cc}} = N_{\text{cc}} / L^2$, physical perimeter density, and exact 2D periodic cell-complex Euler characteristic density $\chi / L^2$.
4. **Temporal Dynamical Stability:** Final-window $L^2$ rate of change $\|\Delta V / \Delta t\|_2$ over $T \in [1900, 2000]$.

---

## 2. Hypothesis Evaluation Summary (H1–H4)

### Hypothesis 1 (Discretization Sensitivity) — **SUPPORTED (with regime-specific qualification)**
Balanced two-way factorial ANOVA (`Resolution × CFL`, $n = 45$/regime) and nonparametric Kruskal–Wallis tests with Holm–Bonferroni correction across 36 tests demonstrate that **spatial resolution is the dominant source of discretization variance across all three regimes**, whereas **temporal step-size sensitivity is sharply regime-dependent**:

| Regime | Metric | $\eta^2_{\text{Res}}$ | ANOVA $p_{\text{Res}}$ | KW $p_{\text{Holm}}$ | $\eta^2_{\text{CFL}}$ | ANOVA $p_{\text{CFL}}$ | $\eta^2_{\text{Res}\times\text{CFL}}$ | $d_{128\text{ vs }256}$ | $d_{256\text{ vs }512}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `spots` | Area Fraction $\phi_V$ | **0.753** | $1.06\times 10^{-11}$ | $1.38\times 10^{-5}$ | 0.001 | 0.935 | 0.001 | **−3.83** | −0.06 |
| `spots` | Perimeter Density | **0.650** | $5.83\times 10^{-9}$ | $1.26\times 10^{-5}$ | 0.001 | 0.950 | 0.001 | **−3.13** | +0.05 |
| `spots` | Corr. Length $\xi$ | **0.536** | $6.77\times 10^{-7}$ | $5.32\times 10^{-3}$ | 0.006 | 0.789 | 0.012 | **+2.34** | −0.04 |
| `labyrinth` | Area Fraction $\phi_V$ | **0.788** | $7.30\times 10^{-13}$ | $1.38\times 10^{-5}$ | 0.000 | 0.978 | 0.000 | **−3.37** | +0.05 |
| `labyrinth` | Corr. Length $\xi$ | **0.528** | $1.30\times 10^{-6}$ | $1.03\times 10^{-3}$ | 0.001 | 0.974 | 0.001 | **+1.97** | −0.28 |
| `labyrinth` | Perimeter Density | **0.391** | $1.29\times 10^{-4}$ | $3.23\times 10^{-2}$ | 0.001 | 0.984 | 0.001 | **−1.67** | +0.89 |
| `labyrinth` | Euler Density $\chi/L^2$ | **0.346** | $4.13\times 10^{-4}$ | $1.15\times 10^{-2}$ | 0.006 | 0.850 | 0.008 | **−1.99** | +0.87 |
| `coral` | Area Fraction $\phi_V$ | **0.743** | $2.52\times 10^{-31}$ | $2.40\times 10^{-7}$ | **0.081** | $3.73\times 10^{-15}$ | **0.161** | **−3.10** | **+2.82** |
| `coral` | Perimeter Density | **0.837** | $6.71\times 10^{-31}$ | $4.63\times 10^{-7}$ | **0.048** | $6.24\times 10^{-11}$ | **0.097** | **−4.16** | **+2.55** |
| `coral` | Corr. Length $\xi$ | **0.217** | $6.46\times 10^{-3}$ | $1.15\times 10^{-2}$ | 0.037 | 0.380 | 0.074 | −0.98 | −0.02 |

**Key Qualification:** `spots` and `labyrinth` exhibit severe coarse-grid bias at $N=128$ ($|d_{128\text{ vs }256}| = 1.67\text{--}3.83$) but converge cleanly between $N=256$ and $N=512$ ($|d_{256\text{ vs }512}| \le 0.06$ for $\phi_V$). Conversely, `coral` exhibits strong non-monotonic spatial sensitivity even between $N=256$ and $N=512$ ($d = +2.82$) AND a highly significant `Resolution × CFL` interaction ($\eta^2_{\text{int}} = 0.161$) driven by the 75.6% dendritic front suppression at `(coral, N=128, coarse)`.

### Hypothesis 2 (Insufficiency of Visual Similarity) — **SUPPORTED**
In every regime, $N=128$ (medium/fine), $N=256$, and $N=512$ produce qualitatively recognizable patterns of the same nominal morphological class (isolated spots, interwoven labyrinths, or branching coral rings; Figure 3A). Yet quantitative analysis reveals large, statistically significant discretization shifts ($|d| > 2.8$ in area fraction and perimeter density) between visually similar realizations. Even more strikingly, `(coral, N=128, coarse)` remains strictly bounded in $[0, 1]$ with zero solver warnings yet loses 75.6% of its pattern coverage (Figure 4).

### Hypothesis 3 (Quantitative Morphological Descriptors Outperform Pixel-Level Similarity) — **DECISIVELY SUPPORTED**
Evaluating all $\binom{135}{2} = 9,045$ pairwise comparisons (`270` same-cell different-seed pairs, `2,700` same-regime different-discretization pairs, `6,075` different-regime pairs):

| Dissimilarity Metric | AUC (Diff. Regime vs. Seed) | Cohen's $d$ (Regime) | SNR (Regime / Seed) | AUC (Diff. Disc. vs. Seed) | Cohen's $d$ (Disc.) | SNR (Disc. / Seed) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Morphological Vector ($z$-Eucl.)** | **0.9999** | **+4.64** | **4.45×** | **0.5985** | **+0.37** | **1.38×** |
| **Radial PSD $L^1$ Distance** | **0.9237** | **+1.55** | **2.99×** | **0.5498** | **+0.19** | **1.13×** |
| Pixel RMSE | 0.7278 | +1.29 | 1.11× | 0.4408 | −0.27 | 0.94× |
| $1 - \text{SSIM}$ | 0.6438 | +0.54 | 1.06× | 0.4197 | −0.32 | 0.92× |
| $1 - \text{Pixel } r$ | 0.4652 | −0.20 | 0.98× | 0.4108 | −0.40 | 0.91× |

Phase-invariant morphological feature vectors achieve near-perfect regime discrimination (**AUC = 0.9999**) and detect discretization shifts above seed noise (**AUC = 0.5985**), whereas pixel-wise correlation ($1 - r$) performs worse than random chance (**AUC = 0.4652**) and all pixel metrics fall below chance (**AUC = 0.41–0.44**) for discretization discrimination.

### Hypothesis 4 (Stochastic Seed Perturbation Invariance) — **SUPPORTED (with descriptor-level qualification)**
Across the 270 within-cell (identical PDE and discretization, different random seed) pairs:
- **Pixel-level realizations are completely phase-decorrelated:** mean pixel Pearson $r = \mathbf{0.0172}$, mean SSIM $= \mathbf{0.1315}$, mean RMSE $= \mathbf{0.1511}$.
- **Integral-geometric bulk descriptors remain tightly reproducible:** across all 27 factorial cells, mean within-cell CV is **`3.83%`** for `mean_V`, **`3.94%`** for `area_fraction`, and **`4.26%`** for `perimeter_density`.
- **Qualification:** Descriptors sensitive to global patch-envelope low-wavenumber peaks (`characteristic_wavelength` mean CV = `28.4%`, `correlation_length` mean CV = `34.4%` in partially filled domains) or near-zero denominators (`euler_density` where $\bar{\chi} \approx 0$ in `labyrinth`/`coral`) exhibit substantially higher relative CVs than area and perimeter densities.

---

## 3. Quantitative Reference Table for Manuscript (Table 4 Data — $N=512$, Fine CFL, $n=5$ Seeds)

| Regime | Area Fraction $\phi_V$ (Mean $\pm$ SD) | Perimeter Density (Mean $\pm$ SD) | Component Density $\rho_{\text{cc}}$ | Euler Density $\chi/L^2$ | Corr. Length $\xi$ | Mean $V$ (Mean $\pm$ SD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `spots` | $0.1943 \pm 0.0119$ | $10.35 \pm 0.70$ | $24.96 \pm 1.93$ | $+24.96 \pm 1.93$ | $0.172 \pm 0.203$ | $0.0695 \pm 0.0044$ |
| `labyrinth` | $0.5176 \pm 0.0036$ | $18.42 \pm 0.34$ | $2.37 \pm 0.91$ | $+0.74 \pm 1.21$ | $0.058 \pm 0.002$ | $0.1593 \pm 0.0014$ |
| `coral` | $0.2563 \pm 0.0078$ | $7.68 \pm 0.26$ | $2.05 \pm 0.18$ | $-0.48 \pm 0.36$ | $0.530 \pm 0.099$ | $0.0873 \pm 0.0027$ |

*(Exact values for all 27 cells with bootstrap 95% confidence intervals are archived in `data/processed/cell_summary.csv`.)*
