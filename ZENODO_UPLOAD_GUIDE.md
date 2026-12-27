# Zenodo Upload & Archival Release Guide (`GrayScott-Bench`)

This guide provides copy-pasteable metadata and a step-by-step checklist for publishing `GrayScott-Bench` (`gray-scott-robustness-benchmark`) to GitHub and archiving a permanent DOI snapshot on Zenodo.

---

## 1. Copy-Pasteable Zenodo Metadata

- **Title:** `GrayScott-Bench: Numerical Robustness of Pattern Formation in Reaction–Diffusion Systems (Code, Datasets, Figures, and Manuscript)`
- **DOI:** `10.5281/zenodo.25692861` (`https://doi.org/10.5281/zenodo.25692861`)
- **Resource Type:** `Dataset` (or `Software` / `Publication -> Preprint` depending on primary deposit target; for a combined code + data + manuscript deposit, `Dataset` or `Software` is standard on Zenodo)
- **Publication Date:** `2026-12-28`
- **Version:** `2.0.0`
- **Language:** `English`
- **Creator (Author):**
  - **Family name:** `Chen`
  - **Given name:** `Chia-Hao`
  - **Affiliation:** `Independent Researcher`
  - **Email (correspondence):** `csf901433@gmail.com`
- **License:** `MIT License` (code) / `Creative Commons Attribution 4.0 International (CC-BY-4.0)` (manuscript, figures, datasets; see `LICENSE`)
- **Keywords:**
  `reaction-diffusion systems`, `Gray-Scott model`, `numerical robustness`, `spatial discretization`, `quantitative morphology`, `Minkowski functionals`, `power spectral density`, `computational reproducibility`

### Description / Abstract (Copy-Paste Ready)

> Two-dimensional simulations of the cubic-autocatalytic Gray–Scott reaction–diffusion system readily produce visually plausible spots, labyrinths, and branching structures, yet visual plausibility is frequently conflated with numerical convergence. `GrayScott-Bench` provides a reproducible computational benchmark evaluating how spatial mesh refinement, temporal step size, stencil isotropy, and stochastic initial perturbations affect finite-time front propagation and near-equilibrium pattern formation.
>
> Using an independent, unclipped IEEE-754 `float64` finite-difference solver validated across eight automated numerical and topological checks, this archive includes:
> - **135 full-factorial simulations** (`data/raw/*.npz`) across three regimes (*spots*, *labyrinth*, *coral*), three resolutions ($128^2, 256^2, 512^2$ at fixed physical domain $L=2.5$), three CFL tiers ($\alpha \in \{0.20, 0.50, 0.85\}$), and five random seeds at $T=2000$.
> - **Four mechanistic and long-horizon control suites** (`data/controls/*.npz`, `data/processed/control_experiments.json`): $T=10{,}000$ near-equilibrium runs, 5-point vs. 9-point isotropic stencil anisotropy controls, Forward Euler / Heun RK2 / classical RK4 stability-interval controls, and fixed-$\Delta t = 0.25$ spatial refinement controls.
> - **Processed datasets & statistical outputs** (`data/processed/morphology_metrics.csv`, `cell_summary.csv`, `statistical_summary.json`, `validation_results.json`).
> - **Publication-ready figures** (`figures/main/`, `figures/supplementary/`) and synchronized manuscript files (`manuscript/research_paper.tex`, `.pdf`, `.docx`) with 25 verified DOI references (`literature/references.bib`).
>
> **Key Findings:** At $T=2000$, spatial discretization drives $74.3\%\text{--}78.8\%$ of area-fraction variance ($p_{\mathrm{Holm}} \le 1.42\times 10^{-5}$), confirmed by fixed-$\Delta t=0.25$ controls. By $T=10{,}000$, bulk mean $V$ converges across $N=256$ and $N=512$ to within $0.20\%\text{--}1.01\%$, demonstrating that $T=2000$ sensitivity reflects finite-time front-propagation speed rather than equilibrium divergence. In *coral*, a 9-point isotropic stencil cuts 4-fold Cartesian anisotropy $|A_4|$ by $68.8\%$ at $N=256$, while Euler and Heun RK2 share a $75.6\%$ pre-blow-up collapse at $(N=128, \alpha=0.85)$ completely avoided by RK4. Across 9,045 run pairs, phase-invariant 6-feature morphological vectors ($\text{ROC-AUC}=0.9989$) decisively outperform pixel metrics ($0.4652\text{--}0.7278$).

### Related Identifiers (Optional)
- **Is supplement to (GitHub):** `https://github.com/Cockdale169/gray-scott-robustness-benchmark`

---

## 2. Step-by-Step Release Checklist

1. **Create GitHub Repository:**
   - Create a public repository named `gray-scott-robustness-benchmark` under your GitHub account (`USERNAME`).
   - Push the contents of this directory (`CITATION.cff`, `LICENSE`, `README.md`, `source/`, `tests/`, `data/`, `experiments/`, `figures/`, `literature/`, `manuscript/`, `reports/`).
   - Verify GitHub automatically renders the "Cite this repository" button from `CITATION.cff`.
2. **Verify Local Tests Before Tagging:**
   - Run `python3 -m unittest discover -s tests -v` and confirm `8/8 PASS`.
   - Confirm zero `__pycache__` or `.pyc` files are committed.
3. **Connect Zenodo & Mint DOI:**
   - Option A (GitHub–Zenodo integration): Enable `gray-scott-robustness-benchmark` at https://zenodo.org/account/settings/github/, then publish a GitHub Release tagged `v2.0.0`.
   - Option B (Direct Zenodo upload): Reserve a DOI on Zenodo first, upload the release archive, paste the metadata from Section 1 above, and publish.
4. **Update Remaining Repository Placeholders (Zenodo DOI `10.5281/zenodo.25692861` Already Populated):**
   - Replace `USERNAME` with your GitHub username (the Zenodo DOI `10.5281/zenodo.25692861` / `https://doi.org/10.5281/zenodo.25692861` is already populated) in:
     - `README.md` (badge, links, and BibTeX block)
     - `CITATION.cff` (`repository-code`, `url`, `doi`, `preferred-citation`)
     - `manuscript/research_paper.tex` (`Data Availability` and `Code Availability` sections), then re-run `python3 source/build_manuscript.py` to refresh the PDF and DOCX.
5. **Submit to Preprint / Journal (Optional):**
   - **arXiv:** Upload `manuscript/research_paper.tex`, `literature/references.bib`, and `figures/main/fig1..fig7.png` (update `\includegraphics` paths to relative `./fig*.png` if flattened in a single arXiv tarball).
   - **ReScience C / PLOS ONE / Royal Society Open Science:** Attach `manuscript/research_paper.pdf` (or `.docx`), link the minted Zenodo DOI, and include the CRediT and Generative AI disclosure statements already present in the manuscript.
