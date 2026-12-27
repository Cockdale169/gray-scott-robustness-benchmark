# GrayScott-Bench (`gray-scott-robustness-benchmark`)

[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data & Paper License: CC BY 4.0](https://img.shields.io/badge/Data%20%26%20Paper-CC%20BY%204.0-lightgrey.svg)](LICENSE)

> **Transparency Notice:** This is a non-peer-reviewed, AI-assisted open-source computational exercise. Generative AI tools produced most of the code, analysis, figures, and manuscript text; the author has not manually verified the underlying PDE mathematics.

**Paper Title:** *Numerical Robustness of Pattern Formation in Reaction–Diffusion Systems: A Sensitivity Study of the Gray–Scott Model*  
**Author:** Chia-Hao Chen  
**Correspondence:** [csf901433@gmail.com](mailto:csf901433@gmail.com)  
**Release Date:** 2026-12-28 | **Version:** 2.0.0  
**Repository:** `https://github.com/Cockdale169/gray-scott-robustness-benchmark`

---

## Scientific Summary

Two-dimensional simulations of the cubic-autocatalytic Gray–Scott reaction–diffusion PDEs readily produce visually compelling spots, labyrinths, and dendritic patterns, yet visual plausibility is frequently conflated with numerical convergence. **`GrayScott-Bench`** provides an unclipped IEEE-754 `float64` finite-difference benchmark (independent of the companion browser simulator, passing **8/8** automated numerical and topological checks) spanning:

- **135 full-factorial simulations** at $T = 2000$ across 3 regimes (*spots*, *labyrinth*, *coral*), 3 physical-domain resolutions ($128^2, 256^2, 512^2$ at fixed $L = 2.5$), 3 CFL tiers ($\alpha \in \{0.20, 0.50, 0.85\}$), and 5 independent random seeds.
- **4 mechanistic and long-horizon control suites**: $T = 10{,}000$ near-equilibrium runs, 5-point vs. 9-point isotropic stencil anisotropy controls, Forward Euler / Heun RK2 / classical RK4 stability-interval controls, and fixed-$\Delta t = 0.25$ spatial refinement controls.

### Key Verified Findings
1. **Finite-Time Front-Speed Sensitivity vs. Equilibrium Convergence:** At $T = 2000$, spatial discretization drives **$74.3\%\text{--}78.8\%$** of area-fraction variance across all regimes (Holm-adjusted Kruskal–Wallis $p_{\mathrm{Holm}} \le 1.42 \times 10^{-5}$, permutation $p = 0.0005$), confirmed as genuinely spatial by fixed-$\Delta t = 0.25$ controls. By $T = 10{,}000$, *coral* expands $2.13\text{--}3.02\times$ from hollow rings into mature branching dendrites while bulk mean $V$ converges across $N = 256$ and $N = 512$ to within **$0.20\%\text{--}1.01\%$**.
2. **Stencil Anisotropy & Pre-Blow-Up Collapse:** In *coral*, a 9-point isotropic stencil reduces 4-fold Cartesian anisotropy $|A_4|$ by **$68.8\%$** at $N = 256$. At $(N = 128, \alpha = 0.85, \Delta t = 4.054\text{--}4.057)$, both Forward Euler and Heun RK2 suffer an identical **$75.6\%$** pre-blow-up front collapse ($\phi_V = 0.0439$) that classical RK4 completely avoids ($\phi_V = 0.1799$), implicating their shared $[-2, 0]$ real-axis stability interval.
3. **Morphological vs. Pixel-Level Validation:** Across all 9,045 run pairs, phase-invariant 6-feature morphological vectors (**$\text{ROC-AUC} = 0.9989$**, $d = 5.11$) and radial shell PSD ($\text{AUC} = 0.9237$) decisively outperform pixel RMSE ($0.7278$), physical-scale SSIM ($0.6438$), and pixel Pearson $r$ ($0.4652$).

---

## Visual Previews

### Representative Emergent Morphologies ($T = 2000$ vs. $T = 10{,}000$)
![Figure 2: Representative emergent Gray-Scott morphologies at N=512](figures/main/fig2_representative_morphologies.png)

### Temporal Integration Sensitivity & Pre-Blow-Up Front Collapse
![Figure 4: Temporal integration sensitivity across CFL tiers at T=2000](figures/main/fig4_temporal_integration_sensitivity.png)

---

## Repository Structure

```text
.
├── README.md                              # Project overview & reproduction guide
├── CITATION.cff                           # GitHub / Zenodo citation metadata
├── LICENSE                                # Dual license (MIT for code, CC-BY-4.0 for paper/data)
├── ZENODO_UPLOAD_GUIDE.md                 # Copy-pasteable Zenodo metadata & release checklist
├── literature/
│   ├── references.bib                     # 25 verified peer-reviewed BibTeX entries (DOIs)
│   ├── literature_review.md               # Thematic literature synthesis
│   ├── research_gap.md                    # Identified methodological gaps
│   └── research_design.md                 # Falsifiable H1–H4 & 135-run factorial protocol
├── source/
│   ├── requirements.txt                   # Verified Python dependencies
│   ├── model.py                           # Pure 2D Gray–Scott PDEs & finite-difference stencils
│   ├── simulation.py                      # Unclipped float64 solver (Euler/RK2/RK4, physical seeding)
│   ├── configuration.py                   # 135-run factorial config & environment metadata generator
│   ├── run_experiments.py                 # Parallel CLI experiment runner with CSV logging & resume
│   ├── run_controls.py                    # Four mechanistic & long-horizon control suites (A–D)
│   ├── validation.py                      # 8-check automated numerical & topological validation suite
│   ├── morphology.py                      # Shell PSD, autocorrelation, Cauchy–Crofton & Euler metrics
│   ├── statistics.py                      # Run-level Kruskal–Wallis, permutation ANOVA, Cohen's d, ROC-AUC
│   ├── analysis.py                        # End-to-end analysis & 300-DPI figure pipeline
│   └── build_manuscript.py                # Compiles synchronized PDF & DOCX from research_paper.tex
├── tests/
│   └── test_validation.py                 # Executable Python unittest suite (8/8 PASS)
├── experiments/
│   ├── experiment_config.json             # Complete 135-run machine-readable specification
│   └── experiment_log.csv                 # Execution metadata & numerical health log (135/135)
├── data/
│   ├── raw/                               # 135 compressed .npz factorial snapshots
│   ├── controls/                          # Representative T=10,000 and stencil control .npz snapshots
│   ├── processed/                         # morphology_metrics.csv, cell_summary.csv, JSON summaries
│   └── metadata/                          # environment.json
├── figures/
│   ├── main/                              # Figures 1–7 (300 DPI PNG + Fig. 1 vector SVG)
│   └── supplementary/                     # Supplementary Figure S1 (temporal trajectories)
├── reports/                               # Detailed validation, execution, review, and audit reports
└── manuscript/
    ├── research_paper.tex                 # Canonical LaTeX manuscript source (natbib + plainnat)
    ├── research_paper.pdf                 # Compiled publication PDF
    └── research_paper.docx                # Editable Word (OOXML) manuscript
```

---

## Cross-Platform Reproduction Instructions

Verified on **Python 3.13.5** with `numpy 2.5.5`, `scipy 1.18.1`, and `Pillow 13.0.0` (see `source/requirements.txt`). All commands below assume your working directory is the root of this repository.

### 1. Install Dependencies
```bash
# Linux / macOS
python3 -m pip install -r source/requirements.txt
```
```powershell
# Windows (PowerShell)
py -3 -m pip install -r source/requirements.txt
```

### 2. Run Automated Numerical & Topological Validation (8/8 Tests, ~2 s)
```bash
# Linux / macOS
python3 -m unittest discover -s tests -v
```
```powershell
# Windows (PowerShell)
py -3 -m unittest discover -s tests -v
```

### 3. Re-Run the 135-Run Factorial Matrix & Control Suites (Optional; Verified Outputs Already Archived)
```bash
# Linux / macOS
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 source/run_experiments.py --resolution 128 --workers 8 --resume
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 source/run_experiments.py --resolution 256 --workers 8 --resume
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 source/run_experiments.py --resolution 512 --workers 4 --resume
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 source/run_controls.py --phase all
```
```powershell
# Windows (PowerShell)
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
py -3 source/run_experiments.py --resolution 128 --workers 8 --resume
py -3 source/run_experiments.py --resolution 256 --workers 8 --resume
py -3 source/run_experiments.py --resolution 512 --workers 4 --resume
py -3 source/run_controls.py --phase all
```

### 4. Recompute Morphological Metrics, Statistical Inference, and Figures (~70 s)
```bash
# Linux / macOS
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 source/analysis.py
```
```powershell
# Windows (PowerShell)
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
py -3 source/analysis.py
```

### 5. Rebuild Synchronized Manuscript PDF and DOCX
```bash
# Option A: Portable Python + headless Chromium/Chrome/Edge builder
python3 source/build_manuscript.py

# Option B: Standard LaTeX toolchain (if TeX Live / MiKTeX is installed)
cd manuscript
pdflatex research_paper.tex
bibtex research_paper
pdflatex research_paper.tex
pdflatex research_paper.tex
```

---

## Citation

If you use `GrayScott-Bench` (code, datasets, figures, or manuscript), please cite:

```bibtex
@misc{chen2026grayscottbench,
  author       = {Chen, Chia-Hao},
  title        = {{GrayScott-Bench}: Numerical Robustness of Pattern Formation in Reaction--Diffusion Systems: A Sensitivity Study of the Gray--Scott Model},
  year         = {2026},
  month        = dec,
  version      = {2.0.0},
  howpublished = {GitHub repository},
  url          = {https://github.com/Cockdale169/gray-scott-robustness-benchmark}
}
```

---

## License & Contact

- **Source Code (`source/`, `tests/`):** MIT License
- **Manuscript, Figures & Datasets (`manuscript/`, `figures/`, `data/`, `experiments/`, `literature/`, `reports/`):** Creative Commons Attribution 4.0 International (CC-BY-4.0)
- **Corresponding Author:** Chia-Hao Chen — [csf901433@gmail.com](mailto:csf901433@gmail.com)
