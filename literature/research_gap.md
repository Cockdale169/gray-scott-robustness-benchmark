# Research Gap Analysis

**Project:** TURING LAB — Computational Morphogenesis Research  
**Workstream:** Team A — Literature and Research Design  

---

## 1. Summary of the Core Scientific Problem

The Gray–Scott reaction–diffusion system (Gray & Scott, 1983, 1984; Pearson, 1993) is one of the most widely simulated nonlinear PDEs in computational biology, nonequilibrium physics, and interactive scientific visualization. Despite three decades of qualitative and analytical study, a fundamental methodological tension remains unresolved in computational practice: **visual plausibility is routinely mistaken for numerical robustness**. Because the Gray–Scott PDEs produce visually compelling spots, stripes, and labyrinths even on coarse spatial grids or near the explicit time-step stability boundary, computational outputs that look qualitatively "correct" may nonetheless harbor significant discretization bias in their characteristic wavelength, topological connectivity, area fraction, or temporal dynamics.

---

## 2. Specific Gaps Identified in the Literature

### Gap 1: Lack of Controlled Factorial Sensitivity Studies Separating Spatial, Temporal, and Stochastic Effects
Foundational surveys such as Pearson (1993) mapped the Gray–Scott $(F, k)$ phase diagram at a single grid resolution ($256 \times 256$) and a single explicit time step ($\Delta t = 1$). Conversely, numerical PDE studies (Ruuth, 1995; Cox & Matthews, 2002; Patra & Karttunen, 2006) typically evaluate a single algorithmic improvement (e.g., IMEX vs. explicit stepping, or 9-point vs. 5-point stencils) on isolated test problems, while biological robustness analyses (Maini et al., 2012) concentrate on kinetic parameter perturbations rather than numerical discretization sensitivity. There is a lack of systematic, multi-factor experimental designs that jointly cross **parameter regime**, **spatial resolution** (at fixed physical domain size $L$), **temporal step size**, and **stochastic initial perturbations** to quantify their relative variance contributions.

### Gap 2: Unexamined Divergence Between Visual/Pixel Similarity and Morphological Equivalence
In translation- and rotation-invariant domains (such as periodic 2D squares), small changes in initial random perturbations or numerical truncation errors induce spatial phase shifts and rearrangements of individual spots or stripe branches (Cross & Hohenberg, 1993). Standard pixel-wise metrics (MSE, RMSE, pixel Pearson $r$) and windowed perceptual metrics (SSIM; Wang et al., 2004) penalize such phase shifts heavily, even when the underlying statistical morphology—wavelength, area fraction, and topological Euler characteristic (Mecke, 1996)—remains invariant. Conversely, two simulations at different spatial resolutions or time steps may appear visually similar to a human observer while exhibiting statistically significant shifts in dominant spatial frequency or component morphology. Few studies quantitatively benchmark pixel-level metrics directly against spectral and topological descriptors across a controlled numerical sensitivity grid.

### Gap 3: Conflation of Lattice-Unit Scaling with Physical-Domain Convergence
Interactive simulation platforms—including web-based laboratories such as TURING LAB (`src/engine/presets.ts`, which uses $\Delta x = 1$ grid units with $D_u = 0.21, D_v = 0.105$ and a 9-point isotropic Laplacian)—frequently treat grid size $N$ as a domain-size parameter rather than a mesh-refinement parameter. When computational researchers or students evaluate "resolution sensitivity" without holding the physical domain $L$ constant (so that $\Delta x = L / N$ refines the continuous PDE), they inadvertently conflate finite-size domain effects with numerical convergence. A rigorous study must explicitly isolate true mesh refinement ($\Delta x = L / N$ at fixed $L, D_u, D_v$) and document how numerical stability constraints ($\Delta t \propto \Delta x^2$) interact with emergent pattern statistics.

### Gap 4: Insufficient Quantitative Criteria for Distinguishing Genuine Pattern Stability from Numerical Artifacts
Although linear stability bounds (Courant et al., 1928; LeVeque, 2007) guarantee the absence of catastrophic blow-up, nonlinear reaction–diffusion systems can exhibit *pre-blow-up numerical artifacts*—including altered front speeds, delayed or accelerated spot mitosis, wavelength drift, stencil-induced directional alignment, or premature extinction—well inside the linearly stable region. Standardized empirical benchmarks quantifying how close to the stability limit morphological descriptors begin to drift across distinct Gray–Scott regimes (stationary spots, labyrinths/stripes, dynamic/growing fronts) remain scarce.

---

## 3. How This Study Addresses the Gaps

This investigation directly targets Gaps 1–4 by:
1. Constructing an independent, fully documented Python numerical solver for the continuous-domain Gray–Scott PDEs (Team B) validated against analytical stability criteria, independent time-integration schemes, and reproducibility tests (Team E).
2. Executing a controlled factorial experiment spanning **3 verified parameter regimes × 3 spatial resolutions ($128^2, 256^2, 512^2$ at fixed physical domain $L$) × 3 time-step conditions × 5 random seeds (135 runs)** (Team C).
3. Evaluating and directly contrasting **four distinct families of quantitative descriptors**—pixel-level similarity, spatial-frequency/PSD metrics, topological/morphological descriptors, and temporal stability metrics—using statistically sound run-level inference (Team D).
4. Explicitly testing, rather than assuming, four falsifiable hypotheses (H1–H4) regarding numerical robustness, visual vs. quantitative assessment, and stochastic seed invariance.
