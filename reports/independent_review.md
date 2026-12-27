# Independent Critical Peer Review Report

**Manuscript Reviewed:** *Numerical Robustness of Pattern Formation in Reaction–Diffusion Systems: A Sensitivity Study of the Gray–Scott Model*  
**Reviewer Role:** Independent Critical Scientific Reviewer (Team F Audit Protocol)  
**Review Rounds Completed:** Round 1 (Critical Audit) and Round 2 (Post-Revision Verification)  

---

## 1. Overall Critical Assessment (Round 1)

This manuscript presents a well-structured, fully executed 135-run computational sensitivity study of the two-dimensional Gray–Scott reaction–diffusion system. The experimental execution (135/135 completed `float64` runs), the automated numerical validation suite (7/7 tests), and the discovery of a 75.6% pre-blow-up dendritic growth collapse in the `coral` regime at `(N=128, alpha=0.85)` are substantive, reproducible strengths. However, from the standpoint of a rigorous graduate-level computational biology / numerical PDE reviewer, several methodological vulnerabilities require explicit scrutiny and correction before publication.

---

## 2. Criterion-by-Criterion Audit (10 Mandatory Review Criteria)

### 1. Mathematical Assumptions
- **Critique:** The paper correctly distinguishes Turing's (1952) linear morphogenesis framework from the cubic-autocatalytic Gray–Scott model (Gray & Scott, 1983, 1984) and properly holds physical domain $L=2.5$ fixed while refining $\Delta x = L/N$. However, the CFL parameterization $\alpha = \Delta t / \Delta t_{\max}$ relies exclusively on the *pure-diffusion* von Neumann bound $\Delta x^2 / (4 D_{\max})$, omitting the reaction Jacobian eigenvalue contribution. As Team E's exploratory $N=64$ test demonstrated, reaction stiffness tightens the true stability limit on coarse meshes.
- **Required Action:** Explicitly discuss reaction-timescale stiffness $\tau_{\mathrm{rxn}} \sim (F+k)^{-1}$ in both the Discussion and Limitations sections.

### 2. Numerical Implementation
- **Critique:** The independent `float64` solver appropriately eliminates the silent `[0,1]` clamping and lattice-unit scaling found in `src/engine/grayScott.ts`, and achieves verified $O(\Delta t)$ Euler, $O(\Delta t^2)$ RK2, and $O(h^2)$ Laplacian convergence. The primary limitation is that the 135-run production matrix relies solely on explicit Forward Euler with a 5-point stencil rather than crossing IMEX (Ruuth, 1995) or ETD (Cox & Matthews, 2002) integrators.
- **Required Action:** Explicitly acknowledge the single primary integrator in the Limitations section and frame the 9-point stencil and RK2/RK4 comparisons accurately as validation controls rather than full-factorial factors.

### 3. Experimental Controls
- **Critique (Major):** All 135 runs were terminated at $T_{\mathrm{final}} = 2000.0$ rather than $T = 10000+$. While Supplementary Figure S1 confirms that `labyrinth` approaches stationarity by $T=2000$, `spots` and `coral` remain in active growth phases ($\|\Delta V/\Delta t\|_2 \sim 2.4\text{--}3.4\times 10^{-4}$). Claiming "asymptotic equilibrium robustness" would therefore be invalid.
- **Required Action:** Frame all conclusions strictly as *finite-time morphogenetic growth sensitivity* at $T_{\mathrm{final}}=2000$ and document the compute-horizon trade-off transparently in Limitations.

### 4. Support for Conclusions
- **Critique:** Conclusions for H1, H2, and H3 are strongly supported by the actual data ($\eta^2_{\mathrm{Res}} = 0.74\text{--}0.79$; H3 ROC-AUC $= 0.9999$ vs.\ $0.47\text{--}0.73$). However, H4 ("statistical characteristics are preserved across random seeds") would be overstated if presented without qualification, because peak spectral wavelength $\lambda^*$ (`mean CV = 28.4%`) and correlation length $\xi$ (`mean CV = 34.4%`) show substantial seed-to-seed relative variance in partially filled domains, and Euler density CV is inflated when $\bar{\chi} \approx 0$.
- **Required Action:** Explicitly qualify H4 in Results, Abstract, and Limitations, distinguishing tightly conserved integral-geometric bulk densities (`mean_V`, $\phi_V$, perimeter density: CV $<4.3\%$) from envelope-sensitive spectral peaks.

### 5. Statistical Methods
- **Critique:** Aggregating strictly at the run level ($n=135$, $n=5$ per cell) properly avoids pixel pseudo-replication. Pairing parametric two-way ANOVA with Holm–Bonferroni-adjusted nonparametric Kruskal–Wallis tests and bootstrap 95% CIs is appropriate given small per-cell sample sizes ($n=5$). One caveat: the 9,045 pairwise distances used in the H3 ROC-AUC benchmark are not mutually independent (each run appears in 134 pairs); ROC-AUC should therefore be interpreted as a descriptive separation benchmark rather than an asymptotic independent-sample $p$-value.
- **Required Action:** Keep H3 framed around ROC-AUC, Cohen's $d$, and signal-to-noise ratio (descriptive discrimination) without claiming inflated $n=9045$ parametric significance.

### 6. Literature Coverage
- **Critique:** Coverage of foundational morphogenesis (Turing, 1952; Gierer & Meinhardt, 1972; Cross & Hohenberg, 1993; Koch & Meinhardt, 1994; Murray, 2003; Kondo & Miura, 2010; Maini et al., 2012), Gray–Scott theory and experiments (Gray & Scott, 1983, 1984; Pearson, 1993; Lee et al., 1993, 1994; Doelman et al., 1997), numerical PDEs (Courant et al., 1928; Ruuth, 1995; Cox & Matthews, 2002; Patra & Karttunen, 2006; LeVeque, 2007), and morphology/image similarity (Mecke, 1996; Wang et al., 2004) is balanced and authentic. Because the sandbox is offline, recent 2020s literature could not be queried online.
- **Required Action:** Maintain explicit disclosure of the offline verification environment in both Literature Review and Limitations.

### 7. Citation Accuracy & APA 7th Compliance
- **Critique:** All 20 references in `literature/references.bib` match the manuscript's APA 7th reference list 1:1 with verified DOIs and zero invented entries. Visual presentation draws on Nature/Science clarity while explicitly following APA 7th citation format rather than falsely claiming official Nature/Science submission formatting.

### 8. Figure Quality & Honesty
- **Critique:** All 7 main figures and Supplementary Figure S1 are generated directly from real `.npz` and `.json` outputs at 300 DPI (plus vector SVG for Figure 1). Minor layout review during Team D's pass caught a slight text collision in Figure 2's footer between Panels A and B, which was corrected by tightening the footer typography. All figures include panel tags, axis labels, legends, colorbars/scale bars where applicable, and 95% CI error bars.

### 9. Reproducibility Strengths & Weaknesses
- **Critique:** Bit-exact same-seed and split-restart determinism ($\Delta_{\max}=0.0$), full JSON/CSV provenance logging, and automated `unittest` coverage are strong. One minor limitation is storing final raw snapshots as `float32` (after `float64` integration) to keep repository size manageable; this is honestly documented in `reproducibility_report.md`.

### 10. Novelty Calibration
- **Critique:** The paper appropriately avoids overstating novelty. The Gray–Scott equations, Minkowski functionals, and explicit CFL stability bounds are well established; the genuine contribution is the fully reproducible, unclipped 135-run factorial sensitivity benchmark directly quantifying pre-blow-up front suppression and contrasting phase-invariant descriptors against pixel-level similarity metrics.

---

## 3. Round 2 Post-Revision Verification

All major criticisms from Round 1 were directly incorporated into the final manuscript (`manuscript/research_paper.tex`, `.pdf`, `.docx`):
- [x] Finite horizon $T_{\mathrm{final}}=2000$ explicitly framed as finite-time morphogenetic growth sensitivity (Section 10 & Limitations #1).
- [x] Fixed binarization threshold $V_{\mathrm{th}}=0.15$ limitation and Otsu logging explicitly disclosed (Limitations #2).
- [x] H4 explicitly qualified to distinguish tightly conserved bulk integral-geometric descriptors (CV $3.83\%\text{--}4.26\%$) from envelope-sensitive $\lambda^*$ ($28.4\%$) and near-zero $\chi/L^2$ (Abstract, Results 7.4, Limitations #3).
- [x] Reaction-timescale stiffness $\tau_{\mathrm{rxn}} \sim (F+k)^{-1}$ explicitly discussed as the mechanism behind the `(coral, N=128, coarse)` 75.6% suppression (Discussion & Computational Methods).
- [x] Single primary integrator (Forward Euler + 5-pt stencil) and offline bibliographic verification explicitly disclosed (Limitations #4–5).
- [x] Figure 2 footer collision resolved and verified.

**Final Editorial Recommendation (Round 2):** **ACCEPT** — Scientifically sound, transparent in limitations, and fully reproducible.

---

## 4. Round 3 — Third-Party Computational Audit Remediation Changelog

Following an independent third-party computational science audit (initial verdict: **CONDITIONAL PASS**), all 8 identified defects (2 Critical, 5 Major, 1 Moderate) were resolved, re-executed, and re-verified end-to-end:

| Defect # | Severity | Audit Finding | Remediation Implemented & Verified |
| :--- | :--- | :--- | :--- |
| **1** | CRITICAL | `compute_radial_psd` global `argmax` picked domain-scale envelope modes (`mode <= 3.5`, $\lambda^* \sim 1.3\text{--}2.3$) in 99/135 runs. | Switched intrinsic peak extraction in `source/morphology.py` to azimuthally integrated 2D radial shell power $E(k)$ with high-pass cutoff `mode >= 5` ($\lambda \le 0.50$) and interior local-maximum parabolic interpolation. Verified intrinsic wavelengths: `spots` $0.152 \pm 0.004$, `labyrinth` $0.147 \pm 0.001$, `coral` $0.281 \pm 0.084$ ($0.134$ at $T=10{,}000$), cutting within-cell $\lambda^*$ CV from $28.4\%$ to $10.46\%$ (median $2.19\%$). |
| **2** | CRITICAL | Transient $T=2000$ front-speed variance confounded with equilibrium coverage; Fig. 2C mislabeled hollow rings as mature dendrites. | Executed dedicated $T=10{,}000$ control suite (`source/run_controls.py`, Control A) across all 3 regimes for $N\in\{128, 256, 512\}$. Confirmed `coral` expands $2.13\text{--}3.02\times$ and `spots` $1.40\text{--}1.55\times$ after $T=2000$, while bulk $\bar{V}$ converges to within $0.20\%\text{--}1.01\%$ ($N=256$ vs.\ $512$). Reframed Abstract, Results, Discussion, Conclusion, and added Panel D ($T=10{,}000$ mature coral) to Figure 2. |
| **3** | MAJOR | 4-connected components mismatched closed-square 8-connected Euler formula in 24/135 runs; Manhattan perimeter overestimated Euclidean length by $+25.1\%$. | Implemented dual-consistent 4-connected cubical Euler formula $\chi_4 = V_4 - E_4 + F_4$ (matching 4-connected foreground / 8-connected background) and 4-direction isotropic Cauchy--Crofton perimeter in `source/morphology.py`. Added automated unit test `test_08_digital_topology_and_cauchy_crofton_perimeter` verifying $\chi_4 = b_0 - b_1$ on diagonal pinches & periodic torus seams and $0.13\%$ disk perimeter accuracy. |
| **4** | MAJOR | 5-point Cartesian bowtie/X-lobe anisotropy unanalyzed; Euler/RK2 vs.\ RK4 collapse mechanism and $N$--$\Delta t$ coupling unverified. | Executed Controls B, C, and D (`source/run_controls.py`): (B) `9pt_isotropic` cuts 4-fold spectral anisotropy $|A_4|$ by $68.8\%$ at $N=256$ ($0.0694 \to 0.0217$); (C) both Euler ($\phi_V=0.0439$) and Heun RK2 ($\phi_V=0.0439$) collapse identically at $(N=128, \Delta t=4.054\text{--}4.057)$ while RK4 does not ($\phi_V=0.1799$), confirming their shared $[-2,0]$ vs.\ $[-2.785,0]$ real-axis stability interval; (D) fixed $\Delta t=0.25$ across $N\in\{128,256,512\}$ reproduces the spatial curves, de-confounding $N$ from $\Delta t$. |
| **5** | MAJOR | Parametric ANOVA assumptions violated; single-cell driver of coral CFL effect obscured; SSIM window not physically scaled. | Added Shapiro--Wilk and Levene diagnostics plus 2,000-shuffle permutation ANOVA in `source/statistics.py`; elevated nonparametric Kruskal--Wallis + permutation ANOVA as primary inference. Added coral outlier-exclusion check showing $\eta^2_{\mathrm{CFL}}$ drops from $0.081$ to $2.42\times 10^{-7}$ ($p=0.99999$) without $N=128$. Anchored SSIM Gaussian kernel to physical scale $\sigma_{\mathrm{phys}} = 0.0293$ domain units. |
| **6** | MAJOR | Fig. 5B truncated y-axis at $0.25$ and omitted Euler density under misleading title; label/legend collisions in Figs. 1, 3A, 5C, 7C, 7D. | Redesigned Fig. 5B on an untruncated $\log_{10}$ axis displaying all 6 `MORPH_FEATURES` with Euler absolute SD annotation and neutral title. Fixed Box 1 title in Fig. 1, widened `Labyrinth` margin in Fig. 3A, added two-line x-ticks in Fig. 5C, separated `Overshoot`/`Blowup`/`alpha=1.0` labels in Fig. 7C, and moved Fig. 7D legend above $1.00$ bars. Visually inspected all regenerated PNGs. |
| **7** | MAJOR | Hardcoded Linux font paths in `analysis.py` and hardcoded Chromium path in `build_manuscript.py`; `__pycache__` / `.vite` cache artifacts present. | Implemented cross-platform font discovery with `ImageFont.load_default()` fallback in `source/analysis.py` and portable `find_chromium_binary()` (`CHROMIUM_BIN` env var + `shutil.which` + OS paths) in `source/build_manuscript.py`. Purged all `__pycache__` and `.vite` artifacts. |
| **8** | MODERATE | Dirichlet BC test started with `edge_V = 0.0` (vacuous); no `.npz` restart drift test; missing foundational 2D/asymptotic Gray--Scott & ETD citations. | Updated `test_boundary_conditions_and_conservation` to initialize $V=0.25$ in boundary contact (verifying decay to $0.0171$); added `.npz` `float32` snapshot restart test (measuring $\text{RMSE} = 1.67\times 10^{-9}$); added 5 verified peer-reviewed citations (Mazin et al., 1996; Muratov & Osipov, 2002; McGough & Riley, 2004; Kassam & Trefethen, 2005; Legland et al., 2007) bringing total verified DOIs to 25. |

**Final Audit Remediation Verdict (Round 3):** **FULL PASS** — All 8/8 defects resolved, 8/8 automated unit tests passing, 1:1 numerical consistency verified across CSV/JSON/figures/manuscript.

