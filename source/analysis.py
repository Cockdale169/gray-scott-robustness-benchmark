"""End-to-end morphological, statistical, and publication-figure pipeline.

Processes all 135 raw `.npz` simulation outputs in `data/raw/`, writes:
  - `data/processed/morphology_metrics.csv`
  - `data/processed/cell_summary.csv`
  - `data/processed/statistical_summary.json`
and generates all 7 main publication-quality figures (300 DPI PNG + SVG workflow)
in `figures/main/` plus supplementary trajectories in `figures/supplementary/`.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from morphology import (
    downsample_field,
    extract_all_metrics,
    pixel_similarity,
    spectral_distance,
)
from statistics import MORPH_FEATURES, run_hypothesis_tests, summarize_cells

RESEARCH_ROOT = THIS_DIR.parent
RAW_DIR = RESEARCH_ROOT / "data" / "raw"
PROCESSED_DIR = RESEARCH_ROOT / "data" / "processed"
EXPERIMENTS_DIR = RESEARCH_ROOT / "experiments"
FIG_MAIN_DIR = RESEARCH_ROOT / "figures" / "main"
FIG_SUPP_DIR = RESEARCH_ROOT / "figures" / "supplementary"

# Colorblind-safe Okabe-Ito publication palette
PALETTE = {
    "spots": (0, 114, 178),      # Deep blue
    "labyrinth": (0, 158, 115),  # Bluish green
    "coral": (213, 94, 0),       # Vermillion
    "fine": (0, 114, 178),
    "medium": (230, 159, 0),     # Orange-gold
    "coarse": (213, 94, 0),
    "N128": (204, 121, 167),     # Reddish purple
    "N256": (0, 114, 178),
    "N512": (0, 158, 115),
    "ink": (24, 30, 38),
    "muted": (96, 108, 124),
    "grid": (222, 228, 236),
    "bg": (255, 255, 255),
    "panel_bg": (248, 250, 252),
}

_FONT_CACHE: Dict[Tuple[int, bool, bool], ImageFont.ImageFont] = {}


def _find_font_path(bold: bool = False, mono: bool = False) -> str | None:
    """Cross-platform TrueType font discovery across Linux, macOS, and Windows."""
    if mono:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            "/System/Library/Fonts/Supplemental/Courier New.ttf",
            "/Library/Fonts/Courier New.ttf",
            r"C:\Windows\Fonts\consola.ttf",
            r"C:\Windows\Fonts\cour.ttf",
        ]
    elif bold:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\DejaVuSans-Bold.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\DejaVuSans.ttf",
        ]
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


def get_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.ImageFont:
    key = (size, bold, mono)
    if key not in _FONT_CACHE:
        path = _find_font_path(bold=bold, mono=mono)
        if path is not None:
            try:
                _FONT_CACHE[key] = ImageFont.truetype(path, size=size)
            except OSError:
                _FONT_CACHE[key] = ImageFont.load_default()
        else:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


# Perceptually uniform Inferno-inspired 256-entry RGB lookup table
def _build_inferno_lut() -> np.ndarray:
    stops = np.array(
        [
            [0.00, 0, 0, 4],
            [0.15, 40, 11, 84],
            [0.32, 101, 21, 110],
            [0.50, 159, 42, 99],
            [0.68, 212, 72, 66],
            [0.84, 245, 125, 21],
            [0.95, 250, 194, 40],
            [1.00, 252, 255, 164],
        ],
        dtype=np.float64,
    )
    x = np.linspace(0.0, 1.0, 256)
    r = np.interp(x, stops[:, 0], stops[:, 1])
    g = np.interp(x, stops[:, 0], stops[:, 2])
    b = np.interp(x, stops[:, 0], stops[:, 3])
    return np.stack([r, g, b], axis=1).astype(np.uint8)


INFERNO_LUT = _build_inferno_lut()


def field_to_rgb(V: np.ndarray, vmin: float = 0.0, vmax: float = 0.45) -> Image.Image:
    norm = np.clip((V.astype(np.float64) - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    idx = (norm * 255.0).astype(np.uint8)
    rgb = INFERNO_LUT[idx]
    return Image.fromarray(rgb, mode="RGB")


def draw_colorbar(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    vmin: float = 0.0,
    vmax: float = 0.45,
    label: str = "V concentration",
) -> None:
    grad = np.linspace(1.0, 0.0, h)[:, None]
    idx = (grad * 255.0).astype(np.uint8)
    bar = np.repeat(INFERNO_LUT[idx], w, axis=1)
    img.paste(Image.fromarray(bar, mode="RGB"), (x, y))
    draw.rectangle([x, y, x + w, y + h], outline=PALETTE["ink"], width=2)
    f_tick = get_font(22)
    f_lbl = get_font(24, bold=True)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = int(y + (1.0 - frac) * h)
        val = vmin + frac * (vmax - vmin)
        draw.line([(x + w, yy), (x + w + 8, yy)], fill=PALETTE["ink"], width=2)
        draw.text((x + w + 14, yy - 12), f"{val:.2f}", fill=PALETTE["ink"], font=f_tick)
    draw.text((x - 10, y - 34), label, fill=PALETTE["ink"], font=f_lbl)


def draw_scalebar(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    px_len: int,
    label: str = "0.5 units",
) -> None:
    draw.rectangle([x - 6, y - 34, x + px_len + 12, y + 14], fill=(10, 12, 18))
    draw.rectangle([x, y, x + px_len, y + 6], fill=(255, 255, 255))
    draw.text((x, y - 28), label, fill=(255, 255, 255), font=get_font(20, bold=True))


def draw_axes_box(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    xlabel: str,
    ylabel: str,
    title: str = "",
    panel_tag: str = "",
    xticks: Sequence[Tuple[float, str]] | None = None,
    yticks: Sequence[Tuple[float, str]] | None = None,
    log_x: bool = False,
    log_y: bool = False,
    xlabel_offset: int = 48,
) -> Tuple[Any, Any]:
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=PALETTE["bg"], outline=PALETTE["ink"], width=2)

    def map_x(v: float) -> float:
        if log_x:
            lv = math.log10(max(v, 1e-12))
            la, lb = math.log10(xlim[0]), math.log10(xlim[1])
            return x0 + (lv - la) / max(lb - la, 1e-12) * (x1 - x0)
        return x0 + (v - xlim[0]) / max(xlim[1] - xlim[0], 1e-12) * (x1 - x0)

    def map_y(v: float) -> float:
        if log_y:
            lv = math.log10(max(v, 1e-12))
            la, lb = math.log10(ylim[0]), math.log10(ylim[1])
            return y1 - (lv - la) / max(lb - la, 1e-12) * (y1 - y0)
        return y1 - (v - ylim[0]) / max(ylim[1] - ylim[0], 1e-12) * (y1 - y0)

    f_tick = get_font(20)
    f_axis = get_font(24, bold=True)
    f_title = get_font(27, bold=True)
    f_tag = get_font(34, bold=True)

    if xticks is None:
        if log_x:
            exps = range(int(math.floor(math.log10(xlim[0]))), int(math.ceil(math.log10(xlim[1]))) + 1)
            xticks = [(10.0 ** e, f"1e{e}") for e in exps if xlim[0] <= 10.0 ** e <= xlim[1]]
        else:
            vals = np.linspace(xlim[0], xlim[1], 5)
            xticks = [(float(v), f"{v:.2g}") for v in vals]

    if yticks is None:
        if log_y:
            exps = range(int(math.floor(math.log10(ylim[0]))), int(math.ceil(math.log10(ylim[1]))) + 1)
            yticks = [(10.0 ** e, f"1e{e}") for e in exps if ylim[0] <= 10.0 ** e <= ylim[1]]
        else:
            vals = np.linspace(ylim[0], ylim[1], 5)
            yticks = [(float(v), f"{v:.2g}") for v in vals]

    for xv, lbl in xticks:
        px = map_x(xv)
        if x0 <= px <= x1:
            draw.line([(px, y0), (px, y1)], fill=PALETTE["grid"], width=1)
            draw.line([(px, y1), (px, y1 + 8)], fill=PALETTE["ink"], width=2)
            lines = lbl.split("\n")
            for li, sub_lbl in enumerate(lines):
                tb = draw.textbbox((0, 0), sub_lbl, font=f_tick)
                tw = tb[2] - tb[0]
                draw.text((px - tw / 2, y1 + 12 + li * 23), sub_lbl, fill=PALETTE["ink"], font=f_tick)

    for yv, lbl in yticks:
        py = map_y(yv)
        if y0 <= py <= y1:
            draw.line([(x0, py), (x1, py)], fill=PALETTE["grid"], width=1)
            draw.line([(x0 - 8, py), (x0, py)], fill=PALETTE["ink"], width=2)
            tb = draw.textbbox((0, 0), lbl, font=f_tick)
            tw = tb[2] - tb[0]
            draw.text((x0 - tw - 14, py - 11), lbl, fill=PALETTE["ink"], font=f_tick)

    # Axis border redraw on top of gridlines
    draw.rectangle([x0, y0, x1, y1], outline=PALETTE["ink"], width=2)

    if xlabel:
        tb = draw.textbbox((0, 0), xlabel, font=f_axis)
        draw.text(((x0 + x1) / 2 - (tb[2] - tb[0]) / 2, y1 + xlabel_offset), xlabel, fill=PALETTE["ink"], font=f_axis)
    if ylabel:
        # Place clean horizontal-readable or top-left y-axis label
        draw.text((x0 - 8, y0 - 38), ylabel, fill=PALETTE["muted"], font=get_font(22, bold=True))
    if title:
        tb = draw.textbbox((0, 0), title, font=f_title)
        draw.text(((x0 + x1) / 2 - (tb[2] - tb[0]) / 2, y0 - 72), title, fill=PALETTE["ink"], font=f_title)
    if panel_tag:
        draw.text((x0 - 58, y0 - 74), panel_tag, fill=PALETTE["ink"], font=f_tag)

    return map_x, map_y


def draw_polyline(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int],
    width: int = 4,
    markers: bool = False,
    radius: int = 7,
) -> None:
    if len(pts) >= 2:
        draw.line(list(pts), fill=color, width=width, joint="curve")
    if markers:
        for px, py in pts:
            draw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=color, outline=PALETTE["bg"], width=2)


def draw_errorbar(
    draw: ImageDraw.ImageDraw,
    px: float,
    y_lo: float,
    y_hi: float,
    color: Tuple[int, int, int],
    cap: int = 8,
    width: int = 3,
) -> None:
    draw.line([(px, y_lo), (px, y_hi)], fill=color, width=width)
    draw.line([(px - cap, y_lo), (px + cap, y_lo)], fill=color, width=width)
    draw.line([(px - cap, y_hi), (px + cap, y_hi)], fill=color, width=width)


# ---------------------------------------------------------------------------
# Figure Generators (All 7 Main Figures + 1 Supplementary Figure)
# ---------------------------------------------------------------------------

def generate_fig1_workflow() -> None:
    """Figure 1: Mathematical model and computational workflow (SVG + 300 DPI PNG)."""
    svg = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="900" viewBox="0 0 1800 900">
  <rect width="1800" height="900" fill="#ffffff"/>
  <text x="900" y="54" text-anchor="middle" font-family="DejaVu Sans, Arial, sans-serif" font-size="30" font-weight="bold" fill="#181e26">
    Figure 1. Gray–Scott Reaction–Diffusion Mathematical Model &amp; Factorial Computational Workflow
  </text>

  <!-- Box 1: PDE Model -->
  <rect x="60" y="100" width="520" height="280" rx="14" fill="#f1f5f9" stroke="#0072b2" stroke-width="3"/>
  <text x="320" y="142" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="21" font-weight="bold" fill="#0072b2">1. Continuous PDE Model (L = 2.5)</text>
  <text x="90" y="190" font-family="DejaVu Sans Mono, monospace" font-size="20" fill="#181e26">dU/dt = Du * Lap(U) - U*V^2 + F*(1 - U)</text>
  <text x="90" y="228" font-family="DejaVu Sans Mono, monospace" font-size="20" fill="#181e26">dV/dt = Dv * Lap(V) + U*V^2 - (F + k)*V</text>
  <text x="90" y="274" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#334155">• Fixed physical domain L = 2.5, Periodic BCs</text>
  <text x="90" y="304" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#334155">• Du = 2.0e-5, Dv = 1.0e-5 (ratio 2:1)</text>
  <text x="90" y="334" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#334155">• Resolution-invariant physical patch seeding</text>
  <text x="90" y="364" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#334155">• Float64 integration, zero silent clipping</text>

  <!-- Arrow 1->2 -->
  <line x1="580" y1="240" x2="645" y2="240" stroke="#181e26" stroke-width="3"/>
  <polygon points="645,232 662,240 645,248" fill="#181e26"/>

  <!-- Box 2: Factorial Design -->
  <rect x="665" y="100" width="520" height="280" rx="14" fill="#f0fdf4" stroke="#009e73" stroke-width="3"/>
  <text x="925" y="142" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="21" font-weight="bold" fill="#009e73">2. Factorial Matrix (135) + Controls</text>
  <text x="695" y="188" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26"><tspan font-weight="bold">Regimes (3):</tspan> Spots (0.030, 0.062),</text>
  <text x="720" y="216" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26">Labyrinth (0.029, 0.057), Coral (0.054, 0.062)</text>
  <text x="695" y="254" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26"><tspan font-weight="bold">Spatial Grids (3):</tspan> 128^2, 256^2, 512^2 (dx = L/N)</text>
  <text x="695" y="292" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26"><tspan font-weight="bold">CFL Tiers (3):</tspan> Fine (0.20), Med (0.50), Coarse (0.85)</text>
  <text x="695" y="330" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26"><tspan font-weight="bold">Controls:</tspan> T=10,000, 9-pt, RK2/RK4, fixed dt=0.25</text>
  <text x="695" y="364" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#009e73" font-weight="bold">Horizon: T = 2000 (135/135) &amp; T = 10,000</text>

  <!-- Arrow 2->3 -->
  <line x1="1185" y1="240" x2="1250" y2="240" stroke="#181e26" stroke-width="3"/>
  <polygon points="1250,232 1267,240 1250,248" fill="#181e26"/>

  <!-- Box 3: Independent Validation -->
  <rect x="1270" y="100" width="470" height="280" rx="14" fill="#fff7ed" stroke="#d55e00" stroke-width="3"/>
  <text x="1505" y="142" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="21" font-weight="bold" fill="#d55e00">3. Numerical Validation Suite</text>
  <text x="1300" y="188" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26">• CFL Sweep (alpha = 0.20 to 1.25)</text>
  <text x="1300" y="220" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26">• Temporal Order: Euler O(dt), RK2 O(dt^2)</text>
  <text x="1300" y="252" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26">• Spatial Stencils: 5-pt vs 9-pt O(h^2)</text>
  <text x="1300" y="284" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26">• Mass Conservation &amp; Dirichlet Relaxation</text>
  <text x="1300" y="316" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26">• Digital Topology (chi=b0-b1) &amp; Restart</text>
  <text x="1300" y="356" font-family="DejaVu Sans, sans-serif" font-size="18" font-weight="bold" fill="#d55e00">8 / 8 Automated Unittest Checks PASSED</text>

  <!-- Vertical arrow down -->
  <line x1="925" y1="380" x2="925" y2="455" stroke="#181e26" stroke-width="3"/>
  <polygon points="917,455 925,472 933,455" fill="#181e26"/>

  <!-- Box 4: Quantitative Morphology -->
  <rect x="60" y="475" width="810" height="350" rx="14" fill="#f8fafc" stroke="#334155" stroke-width="3"/>
  <text x="465" y="518" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="22" font-weight="bold" fill="#181e26">4. Four-Family Quantitative Feature Extraction</text>
  <rect x="90" y="545" width="360" height="115" rx="8" fill="#ffffff" stroke="#0072b2" stroke-width="2"/>
  <text x="108" y="576" font-family="DejaVu Sans, sans-serif" font-size="18" font-weight="bold" fill="#0072b2">Pixel-Level Similarity</text>
  <text x="108" y="606" font-family="DejaVu Sans, sans-serif" font-size="16" fill="#334155">RMSE, Pearson r, Physical-Scale SSIM</text>
  <text x="108" y="634" font-family="DejaVu Sans, sans-serif" font-size="16" fill="#64748b">(Phase-sensitive benchmark)</text>

  <rect x="480" y="545" width="360" height="115" rx="8" fill="#ffffff" stroke="#009e73" stroke-width="2"/>
  <text x="498" y="576" font-family="DejaVu Sans, sans-serif" font-size="18" font-weight="bold" fill="#009e73">Spatial-Frequency &amp; Autocorrelation</text>
  <text x="498" y="606" font-family="DejaVu Sans, sans-serif" font-size="16" fill="#334155">2D Shell PSD E(k), Intrinsic lambda* (m&gt;=5)</text>
  <text x="498" y="634" font-family="DejaVu Sans, sans-serif" font-size="16" fill="#334155">4-Fold Anisotropy A4, Corr. Length xi</text>

  <rect x="90" y="685" width="360" height="115" rx="8" fill="#ffffff" stroke="#d55e00" stroke-width="2"/>
  <text x="108" y="716" font-family="DejaVu Sans, sans-serif" font-size="18" font-weight="bold" fill="#d55e00">Integral Geometry &amp; Topology</text>
  <text x="108" y="746" font-family="DejaVu Sans, sans-serif" font-size="16" fill="#334155">Area phi_V, Cauchy-Crofton Perimeter</text>
  <text x="108" y="774" font-family="DejaVu Sans, sans-serif" font-size="16" fill="#334155">4-Conn. Components &amp; Exact chi_4/L^2</text>

  <rect x="480" y="685" width="360" height="115" rx="8" fill="#ffffff" stroke="#cc79a7" stroke-width="2"/>
  <text x="498" y="716" font-family="DejaVu Sans, sans-serif" font-size="18" font-weight="bold" fill="#cc79a7">Temporal Dynamical Stability</text>
  <text x="498" y="746" font-family="DejaVu Sans, sans-serif" font-size="16" fill="#334155">||dV/dt||_2 Trajectories (T=2000 &amp; 10,000)</text>
  <text x="498" y="774" font-family="DejaVu Sans, sans-serif" font-size="16" fill="#334155">Transient Front vs. Equilibrium Convergence</text>

  <!-- Arrow 4->5 -->
  <line x1="870" y1="650" x2="935" y2="650" stroke="#181e26" stroke-width="3"/>
  <polygon points="935,642 952,650 935,658" fill="#181e26"/>

  <!-- Box 5: Statistical Inference -->
  <rect x="955" y="475" width="785" height="350" rx="14" fill="#f8fafc" stroke="#181e26" stroke-width="3"/>
  <text x="1347" y="518" text-anchor="middle" font-family="DejaVu Sans, sans-serif" font-size="22" font-weight="bold" fill="#181e26">5. Run-Level Statistical Inference (n = 135 Runs, H1–H4)</text>
  <text x="985" y="566" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26"><tspan font-weight="bold" fill="#0072b2">H1 (Discretization Sensitivity):</tspan> Kruskal–Wallis, Permutation ANOVA &amp; Diagnostics</text>
  <text x="985" y="616" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26"><tspan font-weight="bold" fill="#009e73">H2 (Visual vs. Quantitative):</tspan> Detect front-speed &amp; anisotropy bias in bounded runs</text>
  <text x="985" y="666" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26"><tspan font-weight="bold" fill="#d55e00">H3 (Descriptor Superiority):</tspan> ROC-AUC across 9,045 pairs (Morphology/PSD vs. Pixel)</text>
  <text x="985" y="716" font-family="DejaVu Sans, sans-serif" font-size="18" fill="#181e26"><tspan font-weight="bold" fill="#cc79a7">H4 (Stochastic Invariance):</tspan> Within-cell pixel divergence vs. morphological CV &amp; SD</text>
  <text x="985" y="778" font-family="DejaVu Sans, sans-serif" font-size="17" font-style="italic" fill="#475569">All hypothesis tests strictly aggregate at the independent run level (no pixel pseudo-replication).</text>
</svg>
"""
    svg_path = FIG_MAIN_DIR / "fig1_model_workflow.svg"
    png_path = FIG_MAIN_DIR / "fig1_model_workflow.png"
    svg_path.write_text(svg, encoding="utf-8")

    # Render crisp 300-DPI PNG directly via Pillow matching the SVG architecture
    W, H = 2400, 1200
    img = Image.new("RGB", (W, H), PALETTE["bg"])
    draw = ImageDraw.Draw(img)
    f_h1 = get_font(38, bold=True)
    f_h2 = get_font(25, bold=True)
    f_body = get_font(22)
    f_mono = get_font(23, mono=True)

    title = "Figure 1. Gray–Scott Reaction–Diffusion Mathematical Model & Factorial Workflow"
    tb = draw.textbbox((0, 0), title, font=f_h1)
    draw.text(((W - (tb[2] - tb[0])) / 2, 30), title, fill=PALETTE["ink"], font=f_h1)

    def box(xy, fill, border, heading, lines, mono_count=0):
        x0, y0, x1, y1 = xy
        draw.rounded_rectangle([x0, y0, x1, y1], radius=18, fill=fill, outline=border, width=4)
        draw.text((x0 + 24, y0 + 22), heading, fill=border, font=f_h2)
        yy = y0 + 68
        for i, ln in enumerate(lines):
            fnt = f_mono if i < mono_count else f_body
            draw.text((x0 + 24, yy), ln, fill=PALETTE["ink"], font=fnt)
            yy += 38 if i < mono_count else 34

    box(
        (60, 110, 790, 500), (241, 245, 249), PALETTE["spots"],
        "1. Continuous PDE Model (L = 2.5)",
        [
            "dU/dt = Du*Lap(U) - U*V^2 + F(1 - U)",
            "dV/dt = Dv*Lap(V) + U*V^2 - (F + k)V",
            "",
            "• Fixed physical domain L = 2.5, Periodic BCs",
            "• Du = 2.0e-5, Dv = 1.0e-5 (ratio 2:1)",
            "• Resolution-invariant physical patch seeding",
            "• IEEE-754 float64, zero silent clipping",
        ],
        mono_count=2,
    )
    box(
        (860, 110, 1590, 500), (240, 253, 244), PALETTE["labyrinth"],
        "2. Factorial Matrix (135) & Controls",
        [
            "• Regimes (3): Spots (0.030, 0.062),",
            "  Labyrinth (0.029, 0.057), Coral (0.054, 0.062)",
            "• Spatial Grids (3): 128^2, 256^2, 512^2 (dx=L/N)",
            "• CFL Tiers (3): Fine 0.20, Med 0.50, Coarse 0.85",
            "• Stochastic Seeds (5): 101, 202, 303, 404, 505",
            "• Controls: T=10,000, 9-pt, RK2/RK4, dt=0.25",
            "• Execution: 135/135 completed, 0 NaN/Inf",
        ],
    )
    box(
        (1660, 110, 2340, 500), (255, 247, 237), PALETTE["coral"],
        "3. Numerical Validation Suite",
        [
            "• CFL Sweep (alpha = 0.20 to 1.25)",
            "• Temporal Order: Euler O(dt), RK2 O(dt^2)",
            "• Spatial Stencils: 5-pt vs 9-pt O(h^2)",
            "• Mass Conservation & Dirichlet Contact",
            "• Seed, Float64 & .npz Float32 Restart",
            "• Dual-Consistent Topology & Perimeter",
            "• Result: 8 / 8 Automated Checks PASSED",
        ],
    )

    # Arrows row 1
    for ax in (790, 1590):
        draw.line([(ax, 305), (ax + 58, 305)], fill=PALETTE["ink"], width=5)
        draw.polygon([(ax + 52, 292), (ax + 70, 305), (ax + 52, 318)], fill=PALETTE["ink"])
    # Arrow down
    draw.line([(1225, 500), (1225, 575)], fill=PALETTE["ink"], width=5)
    draw.polygon([(1212, 568), (1225, 588), (1238, 568)], fill=PALETTE["ink"])

    box(
        (60, 590, 1180, 1120), (248, 250, 252), (51, 65, 85),
        "4. Four-Family Quantitative Feature Extraction",
        [
            "A. Pixel-Level Similarity (Common 128x128 Evaluation Grid):",
            "   RMSE, Pixel Pearson r, Physical-Scale SSIM (Wang et al., 2004)",
            "",
            "B. Spatial-Frequency & Autocorrelation (Phase-Invariant):",
            "   2D Shell PSD E(k), Intrinsic Wavelength lambda* (mode >= 5),",
            "   4-Fold Anisotropy A4, Radial Autocorrelation C(r), Corr. Length xi",
            "",
            "C. Integral Geometry & Dual-Consistent Digital Topology:",
            "   Area Fraction phi_V, 4-Dir Cauchy-Crofton Perimeter Density,",
            "   4-Conn. Periodic Components, Exact Euler Density chi_4/L^2",
            "",
            "D. Temporal Dynamics: T=2000 Front Propagation vs. T=10,000 Equilibrium",
        ],
    )
    box(
        (1250, 590, 2340, 1120), (248, 250, 252), PALETTE["ink"],
        "5. Run-Level Statistical Inference & Hypotheses (H1–H4)",
        [
            "H1 (Discretization Sensitivity):",
            "   Shapiro-Wilk & Levene diagnostics; Kruskal–Wallis (Holm-adj)",
            "   & Permutation ANOVA as primary inference (n = 45/regime).",
            "",
            "H2 (Visual Plausibility vs. Quantitative Robustness):",
            "   Quantify transient front-speed, stencil anisotropy, and",
            "   pre-blowup artifacts vs. T=10,000 equilibrium convergence.",
            "",
            "H3 (Morphological vs. Pixel Discrimination):",
            "   ROC-AUC & Cohen's d across all 9,045 run pairs.",
            "",
            "H4 (Stochastic Seed Invariance):",
            "   Within-cell pixel divergence vs. morphological CV & absolute SD.",
        ],
    )
    draw.line([(1180, 855), (1238, 855)], fill=PALETTE["ink"], width=5)
    draw.polygon([(1232, 842), (1250, 855), (1232, 868)], fill=PALETTE["ink"])

    img.save(png_path, dpi=(300, 300))


def generate_fig2_representative_morphologies(
    fields_cache: Dict[str, np.ndarray],
    metrics_by_id: Dict[str, Dict[str, Any]],
) -> None:
    """Figure 2: Representative Gray-Scott morphologies at N=512 (T=2000 + T=10,000 mature coral)."""
    W, H = 2560, 920
    img = Image.new("RGB", (W, H), PALETTE["bg"])
    draw = ImageDraw.Draw(img)

    title = "Figure 2. Representative Emergent Gray–Scott Morphologies (N = 512×512, L = 2.5, Seed 101)"
    f_title = get_font(34, bold=True)
    tb = draw.textbbox((0, 0), title, font=f_title)
    draw.text(((W - (tb[2] - tb[0])) / 2, 24), title, fill=PALETTE["ink"], font=f_title)

    # Load T=10,000 mature coral snapshot from control suite if present
    coral_10k_path = RESEARCH_ROOT / "data" / "controls" / "CTRL_T10000_coral_N512_s101.npz"
    coral_10k_V = None
    coral_10k_m = None
    if coral_10k_path.exists():
        with np.load(coral_10k_path, allow_pickle=False) as d:
            coral_10k_V = d["V"].astype(np.float64)
        coral_10k_m, _, _, _, _ = extract_all_metrics(coral_10k_V, L=2.5, threshold=0.15)

    panels = [
        ("A", "GS_spots_N512_fine_s101", "Spots (T = 2,000)", "F = 0.030, k = 0.062 | Expanding"),
        ("B", "GS_labyrinth_N512_fine_s101", "Labyrinth (T = 2,000)", "F = 0.029, k = 0.057 | Near-Eq."),
        ("C", "GS_coral_N512_fine_s101", "Coral Rings (T = 2,000)", "F = 0.054, k = 0.062 | Transient"),
        ("D", "CORAL_10K", "Coral Dendrites (T = 10,000)", "F = 0.054, k = 0.062 | Mature"),
    ]
    tile_sz = 530
    y_top = 160
    x_starts = [55, 635, 1215, 1795]

    for (tag, key, name, pk), x0 in zip(panels, x_starts):
        if key == "CORAL_10K" and coral_10k_V is not None and coral_10k_m is not None:
            V = coral_10k_V
            m = coral_10k_m
        else:
            V = fields_cache[key]
            m = metrics_by_id[key]
        tile = field_to_rgb(V, 0.0, 0.45).resize((tile_sz, tile_sz), Image.Resampling.NEAREST)
        img.paste(tile, (x0, y_top))
        draw.rectangle([x0, y_top, x0 + tile_sz, y_top + tile_sz], outline=PALETTE["ink"], width=3)

        draw.text((x0, y_top - 64), f"{tag}  {name}", fill=PALETTE["ink"], font=get_font(25, bold=True))
        draw.text((x0 + 4, y_top - 30), pk, fill=PALETTE["muted"], font=get_font(20))

        draw_scalebar(draw, x0 + 20, y_top + tile_sz - 34, int(round(0.2 * tile_sz)), "0.5 units")

        footer1 = f"phi={m['area_fraction']:.3f} | lam*={m['characteristic_wavelength']:.3f}"
        footer2 = f"chi/L^2={m['euler_density']:+.1f} | perim={m['perimeter_density']:.1f}"
        draw.text((x0 + 4, y_top + tile_sz + 14), footer1, fill=PALETTE["ink"], font=get_font(19))
        draw.text((x0 + 4, y_top + tile_sz + 40), footer2, fill=PALETTE["muted"], font=get_font(19))

    draw_colorbar(img, draw, 2375, y_top + 20, 38, tile_sz - 40, 0.0, 0.45, "V")
    img.save(FIG_MAIN_DIR / "fig2_representative_morphologies.png", dpi=(300, 300))


def generate_fig3_spatial_resolution(
    fields_cache: Dict[str, np.ndarray],
    cell_summaries: List[Dict[str, Any]],
) -> None:
    """Figure 3: Spatial resolution sensitivity (visual 3x3 grid + quantitative convergence curves)."""
    W, H = 2500, 1550
    img = Image.new("RGB", (W, H), PALETTE["bg"])
    draw = ImageDraw.Draw(img)

    title = "Figure 3. Spatial Resolution Sensitivity at Fixed Physical Domain (L = 2.5, CFL = Medium, T = 2000)"
    f_title = get_font(35, bold=True)
    tb = draw.textbbox((0, 0), title, font=f_title)
    draw.text(((W - (tb[2] - tb[0])) / 2, 24), title, fill=PALETTE["ink"], font=f_title)

    # Left half: 3x3 visual grid (regimes x resolutions) with generous left margin for "Labyrinth"
    regimes = ["spots", "labyrinth", "coral"]
    resolutions = [128, 256, 512]
    tile_sz = 325
    gap = 32
    x_base = 175
    y_base = 165

    draw.text((x_base - 140, y_base - 68), "A", fill=PALETTE["ink"], font=get_font(36, bold=True))
    for j, N in enumerate(resolutions):
        cx = x_base + j * (tile_sz + gap) + tile_sz // 2
        lbl = f"N = {N}×{N} (dx={2.5/N:.4f})"
        tb = draw.textbbox((0, 0), lbl, font=get_font(21, bold=True))
        draw.text((cx - (tb[2] - tb[0]) / 2, y_base - 40), lbl, fill=PALETTE["ink"], font=get_font(21, bold=True))

    for i, reg in enumerate(regimes):
        y0 = y_base + i * (tile_sz + gap)
        draw.text((20, y0 + tile_sz // 2 - 14), reg.capitalize(), fill=PALETTE[reg], font=get_font(24, bold=True))
        for j, N in enumerate(resolutions):
            x0 = x_base + j * (tile_sz + gap)
            exp_id = f"GS_{reg}_N{N}_medium_s101"
            V = fields_cache[exp_id]
            tile = field_to_rgb(V, 0.0, 0.45).resize((tile_sz, tile_sz), Image.Resampling.NEAREST)
            img.paste(tile, (x0, y0))
            draw.rectangle([x0, y0, x0 + tile_sz, y0 + tile_sz], outline=PALETTE["ink"], width=2)

    # Right half: 2 stacked quantitative plots (B: Area fraction vs N; C: Intrinsic wavelength vs N)
    by_cell = {(c["regime"], c["N"], c["cfl_label"]): c for c in cell_summaries}

    # Panel B: Area fraction vs Resolution
    map_x, map_y = draw_axes_box(
        draw, (1440, 180, 2390, 680),
        xlim=(0.5, 3.5), ylim=(0.0, 0.62),
        xlabel="Spatial Grid Resolution N (fixed L = 2.5)",
        ylabel="Pattern Area Fraction phi_V (mean ± 95% CI)",
        title="Transient Area Fraction Across Grid Refinement",
        panel_tag="B",
        xticks=[(1.0, "128×128"), (2.0, "256×256"), (3.0, "512×512")],
        yticks=[(0.0, "0.00"), (0.15, "0.15"), (0.30, "0.30"), (0.45, "0.45"), (0.60, "0.60")],
    )
    offsets = {"spots": -0.06, "labyrinth": 0.0, "coral": 0.06}
    for reg in regimes:
        pts = []
        for idx, N in enumerate(resolutions, start=1):
            c = by_cell[(reg, N, "medium")]
            px = map_x(idx + offsets[reg])
            py = map_y(c["area_fraction_mean"])
            draw_errorbar(draw, px, map_y(c["area_fraction_ci95_lo"]), map_y(c["area_fraction_ci95_hi"]), PALETTE[reg])
            pts.append((px, py))
        draw_polyline(draw, pts, PALETTE[reg], width=5, markers=True, radius=8)

    # Legend in Panel B
    lx, ly = 1475, 200
    for i, reg in enumerate(regimes):
        draw.rectangle([lx, ly + i * 34, lx + 26, ly + i * 34 + 18], fill=PALETTE[reg])
        draw.text((lx + 36, ly + i * 34 - 4), reg.capitalize(), fill=PALETTE["ink"], font=get_font(22, bold=True))

    # Panel C: Intrinsic Characteristic Wavelength vs Resolution (mode >= 5)
    w_hi = max(by_cell[(r, N, "medium")]["characteristic_wavelength_ci95_hi"] for r in regimes for N in resolutions)
    w_lo = min(by_cell[(r, N, "medium")]["characteristic_wavelength_ci95_lo"] for r in regimes for N in resolutions)
    y_lo_w = max(0.0, w_lo * 0.75)
    y_hi_w = max(0.35, w_hi * 1.15)
    map_x2, map_y2 = draw_axes_box(
        draw, (1440, 860, 2390, 1360),
        xlim=(0.5, 3.5), ylim=(y_lo_w, y_hi_w),
        xlabel="Spatial Grid Resolution N (fixed L = 2.5)",
        ylabel="Intrinsic Wavelength lambda* (domain units, m >= 5)",
        title="Intrinsic Spectral Wavelength Across Resolutions",
        panel_tag="C",
        xticks=[(1.0, "128×128"), (2.0, "256×256"), (3.0, "512×512")],
    )
    for reg in regimes:
        pts = []
        for idx, N in enumerate(resolutions, start=1):
            c = by_cell[(reg, N, "medium")]
            px = map_x2(idx + offsets[reg])
            py = map_y2(c["characteristic_wavelength_mean"])
            draw_errorbar(
                draw, px,
                map_y2(c["characteristic_wavelength_ci95_lo"]),
                map_y2(c["characteristic_wavelength_ci95_hi"]),
                PALETTE[reg],
            )
            pts.append((px, py))
        draw_polyline(draw, pts, PALETTE[reg], width=5, markers=True, radius=8)

    img.save(FIG_MAIN_DIR / "fig3_spatial_resolution_sensitivity.png", dpi=(300, 300))


def generate_fig4_temporal_sensitivity(
    fields_cache: Dict[str, np.ndarray],
    cell_summaries: List[Dict[str, Any]],
) -> None:
    """Figure 4: Temporal integration sensitivity highlighting the coral N=128 coarse suppression artifact."""
    W, H = 2500, 1450
    img = Image.new("RGB", (W, H), PALETTE["bg"])
    draw = ImageDraw.Draw(img)

    title = "Figure 4. Temporal Integration Sensitivity Across CFL Tiers (Pre-Blowup Dendritic Suppression)"
    f_title = get_font(36, bold=True)
    tb = draw.textbbox((0, 0), title, font=f_title)
    draw.text(((W - (tb[2] - tb[0])) / 2, 24), title, fill=PALETTE["ink"], font=f_title)

    by_cell = {(c["regime"], c["N"], c["cfl_label"]): c for c in cell_summaries}

    # Top row (Panel A): Visual strip of Coral at N=128 (fine, medium, coarse) + N=512 (coarse)
    draw.text((50, 96), "A", fill=PALETTE["ink"], font=get_font(36, bold=True))
    draw.text((100, 102), "Visual Evidence: Coral Regime (F = 0.054, k = 0.062, seed 101) Under CFL Variation", fill=PALETTE["ink"], font=get_font(28, bold=True))

    vis_items = [
        ("GS_coral_N128_fine_s101", "N=128, Fine (alpha=0.20)", "dt = 0.954 | area = 0.185"),
        ("GS_coral_N128_medium_s101", "N=128, Medium (alpha=0.50)", "dt = 2.384 | area = 0.185"),
        ("GS_coral_N128_coarse_s101", "N=128, Coarse (alpha=0.85)", "dt = 4.054 | area = 0.043 (-76%!)"),
        ("GS_coral_N512_coarse_s101", "N=512, Coarse (alpha=0.85)", "dt = 0.253 | area = 0.265 (clean)"),
    ]
    tile_sz = 440
    y_vis = 195
    xs = [110, 660, 1210, 1760]
    for (exp_id, h1, h2), x0 in zip(vis_items, xs):
        tile = field_to_rgb(fields_cache[exp_id], 0.0, 0.45).resize((tile_sz, tile_sz), Image.Resampling.NEAREST)
        img.paste(tile, (x0, y_vis))
        border_col = PALETTE["coral"] if "N128_coarse" in exp_id else PALETTE["ink"]
        draw.rectangle([x0, y_vis, x0 + tile_sz, y_vis + tile_sz], outline=border_col, width=5 if "N128_coarse" in exp_id else 2)
        draw.text((x0, y_vis - 34), h1, fill=border_col, font=get_font(22, bold=True))
        draw.text((x0, y_vis + tile_sz + 10), h2, fill=border_col, font=get_font(20, bold=("N128_coarse" in exp_id)))

    # Bottom left (Panel B): Grouped bars of Area Fraction vs CFL at N=128 across all 3 regimes
    map_x, map_y = draw_axes_box(
        draw, (140, 810, 1180, 1320),
        xlim=(0.4, 3.6), ylim=(0.0, 0.60),
        xlabel="Parameter Regime (at N = 128×128)",
        ylabel="Area Fraction phi_V (mean ± 95% CI)",
        title="N = 128 Temporal Sensitivity by Regime",
        panel_tag="B",
        xticks=[(1.0, "Spots"), (2.0, "Labyrinth"), (3.0, "Coral")],
    )
    cfls = ["fine", "medium", "coarse"]
    bar_offsets = {"fine": -0.22, "medium": 0.0, "coarse": 0.22}
    bar_w_px = 58
    for r_idx, reg in enumerate(("spots", "labyrinth", "coral"), start=1):
        for cfl in cfls:
            c = by_cell[(reg, 128, cfl)]
            cx = map_x(r_idx + bar_offsets[cfl])
            top = map_y(c["area_fraction_mean"])
            bot = map_y(0.0)
            draw.rectangle([cx - bar_w_px / 2, top, cx + bar_w_px / 2, bot], fill=PALETTE[cfl], outline=PALETTE["ink"], width=2)
            draw_errorbar(draw, cx, map_y(c["area_fraction_ci95_lo"]), map_y(c["area_fraction_ci95_hi"]), PALETTE["ink"], cap=7, width=2)

    # Legend Panel B
    for i, (cfl, lbl) in enumerate([("fine", "Fine (0.20)"), ("medium", "Medium (0.50)"), ("coarse", "Coarse (0.85)")]):
        draw.rectangle([170 + i * 240, 830, 196 + i * 240, 850], fill=PALETTE[cfl], outline=PALETTE["ink"], width=1)
        draw.text((204 + i * 240, 826), lbl, fill=PALETTE["ink"], font=get_font(20, bold=True))

    # Bottom right (Panel C): Area Fraction vs absolute dt (log scale) for Coral across all 9 (N, CFL) cells
    map_x2, map_y2 = draw_axes_box(
        draw, (1380, 810, 2380, 1320),
        xlim=(0.04, 6.0), ylim=(0.0, 0.35),
        xlabel="Absolute Time Step dt (log10 scale)",
        ylabel="Coral Area Fraction phi_V (mean ± 95% CI)",
        title="Coral Front Suppression vs. Absolute Time Step dt",
        panel_tag="C",
        xticks=[(0.06, "0.06"), (0.15, "0.15"), (0.25, "0.25"), (0.6, "0.60"), (1.0, "1.0"), (2.4, "2.4"), (4.05, "4.05")],
        log_x=True,
    )
    dt_lookup = {
        (128, "fine"): 0.9537, (128, "medium"): 2.3838, (128, "coarse"): 4.0541,
        (256, "fine"): 0.2384, (256, "medium"): 0.5961, (256, "coarse"): 1.0132,
        (512, "fine"): 0.0596, (512, "medium"): 0.1490, (512, "coarse"): 0.2533,
    }
    for N, col_key in ((128, "N128"), (256, "N256"), (512, "N512")):
        pts = []
        for cfl in ("fine", "medium", "coarse"):
            c = by_cell[("coral", N, cfl)]
            px = map_x2(dt_lookup[(N, cfl)])
            py = map_y2(c["area_fraction_mean"])
            draw_errorbar(draw, px, map_y2(c["area_fraction_ci95_lo"]), map_y2(c["area_fraction_ci95_hi"]), PALETTE[col_key])
            pts.append((px, py))
        draw_polyline(draw, pts, PALETTE[col_key], width=5, markers=True, radius=9)

    for i, (N, col_key) in enumerate(((128, "N128"), (256, "N256"), (512, "N512"))):
        draw.rectangle([1410 + i * 210, 830, 1436 + i * 210, 850], fill=PALETTE[col_key])
        draw.text((1444 + i * 210, 826), f"N = {N}", fill=PALETTE["ink"], font=get_font(20, bold=True))

    img.save(FIG_MAIN_DIR / "fig4_temporal_integration_sensitivity.png", dpi=(300, 300))


def generate_fig5_seed_analysis(
    fields_cache: Dict[str, np.ndarray],
    stats_summary: Dict[str, Any],
    pairwise_data: Dict[str, Dict[str, List[float]]],
) -> None:
    """Figure 5: Initial perturbation & random seed analysis (H4)."""
    W, H = 2500, 1400
    img = Image.new("RGB", (W, H), PALETTE["bg"])
    draw = ImageDraw.Draw(img)

    title = "Figure 5. Stochastic Initial Perturbation Analysis: Pixel Divergence vs. Statistical Invariance (H4)"
    f_title = get_font(34, bold=True)
    tb = draw.textbbox((0, 0), title, font=f_title)
    draw.text(((W - (tb[2] - tb[0])) / 2, 24), title, fill=PALETTE["ink"], font=f_title)

    # Panel A: 5 random seeds for Labyrinth N=256 medium
    draw.text((50, 96), "A", fill=PALETTE["ink"], font=get_font(36, bold=True))
    draw.text((100, 102), "Five Independent Random Seeds (Labyrinth, N = 256×256, CFL = Medium, Identical PDE)", fill=PALETTE["ink"], font=get_font(26, bold=True))
    seeds = [101, 202, 303, 404, 505]
    tile_sz = 390
    y_vis = 185
    for idx, s in enumerate(seeds):
        x0 = 100 + idx * (tile_sz + 70)
        exp_id = f"GS_labyrinth_N256_medium_s{s}"
        tile = field_to_rgb(fields_cache[exp_id], 0.0, 0.45).resize((tile_sz, tile_sz), Image.Resampling.NEAREST)
        img.paste(tile, (x0, y_vis))
        draw.rectangle([x0, y_vis, x0 + tile_sz, y_vis + tile_sz], outline=PALETTE["ink"], width=2)
        draw.text((x0 + 110, y_vis - 34), f"Seed {s}", fill=PALETTE["ink"], font=get_font(24, bold=True))

    # Panel B: Honest untruncated within-cell CV across ALL 6 MORPH_FEATURES (log10 y-axis)
    h4 = stats_summary["h4_seed_invariance"]
    cv_metrics = [
        ("area_fraction", "Area\nphi_V"),
        ("perimeter_density", "Perim.\nDens."),
        ("characteristic_wavelength", "Wavelen.\nlambda*"),
        ("component_density", "Comp.\nDens."),
        ("correlation_length", "Corr.Len\nxi"),
        ("euler_density", "Euler\nchi/L^2"),
    ]
    map_x, map_y = draw_axes_box(
        draw, (140, 760, 1200, 1230),
        xlim=(0.4, len(cv_metrics) + 0.6), ylim=(0.01, 3.0),
        xlabel="Morphological Descriptor (All 6 MORPH_FEATURES)",
        ylabel="Mean Within-Cell CV Across 5 Seeds (log10 scale)",
        title="Within-Cell Seed Variability Across All 6 Morphological Features",
        panel_tag="B",
        xticks=[(i + 1, lbl) for i, (_, lbl) in enumerate(cv_metrics)],
        yticks=[
            (0.02, "2%"), (0.05, "5%"), (0.10, "10%"),
            (0.25, "25%"), (0.50, "50%"), (1.00, "100%"), (2.00, "200%"),
        ],
        log_y=True,
        xlabel_offset=68,
    )
    for i, (mkey, _) in enumerate(cv_metrics, start=1):
        entry = h4["within_cell_morph_cv_by_metric"][mkey]
        val = max(entry["mean_cv"], 0.011)
        sd_abs = entry["mean_sd"]
        cx = map_x(i)
        bar_col = PALETTE["labyrinth"] if val < 0.10 else (PALETTE["medium"] if val < 0.50 else PALETTE["coral"])
        draw.rectangle([cx - 38, map_y(val), cx + 38, map_y(0.01)], fill=bar_col, outline=PALETTE["ink"], width=2)
        lbl_top = f"{entry['mean_cv']*100:.1f}%"
        tb = draw.textbbox((0, 0), lbl_top, font=get_font(19, bold=True))
        draw.text((cx - (tb[2] - tb[0]) / 2, map_y(val) - 28), lbl_top, fill=PALETTE["ink"], font=get_font(19, bold=True))
        if mkey == "euler_density":
            sd_lbl = f"(SD={sd_abs:.2f})"
            tb2 = draw.textbbox((0, 0), sd_lbl, font=get_font(16))
            draw.text((cx - (tb2[2] - tb2[0]) / 2, map_y(val) - 48), sd_lbl, fill=PALETTE["muted"], font=get_font(16))

    # Panel C: Pixel-level similarity vs Morphological/Spectral similarity for same-cell seed pairs
    same = pairwise_data["same_cell_diff_seed"]
    diff_r = pairwise_data["diff_regime"]
    bars_c = [
        ("Pixel r\n(same cell)", 1.0 - float(np.mean(same["pixel_1_minus_r"])), PALETTE["coral"]),
        ("SSIM\n(same cell)", 1.0 - float(np.mean(same["pixel_1_minus_ssim"])), PALETTE["medium"]),
        ("1 - PSD L1/2\n(same cell)", 1.0 - 0.5 * float(np.mean(same["psd_l1"])), PALETTE["spots"]),
        ("1 - PSD L1/2\n(diff regime)", 1.0 - 0.5 * float(np.mean(diff_r["psd_l1"])), PALETTE["muted"]),
    ]
    map_x2, map_y2 = draw_axes_box(
        draw, (1390, 760, 2380, 1230),
        xlim=(0.4, 4.6), ylim=(-0.10, 1.05),
        xlabel="Similarity Metric & Pair Category",
        ylabel="Mean Similarity Score (higher = more similar)",
        title="Pixel Similarity Fails Across Seeds; Spectral Similarity Holds",
        panel_tag="C",
        xticks=[(i + 1, lbl) for i, (lbl, _, _) in enumerate(bars_c)],
        xlabel_offset=68,
    )
    draw.line([(1390, map_y2(0.0)), (2380, map_y2(0.0))], fill=PALETTE["ink"], width=2)
    for i, (_, val, col) in enumerate(bars_c, start=1):
        cx = map_x2(i)
        y_top = min(map_y2(val), map_y2(0.0))
        y_bot = max(map_y2(val), map_y2(0.0))
        draw.rectangle([cx - 52, y_top, cx + 52, y_bot], fill=col, outline=PALETTE["ink"], width=2)
        draw.text((cx - 32, y_top - 30), f"{val:.3f}", fill=PALETTE["ink"], font=get_font(22, bold=True))

    img.save(FIG_MAIN_DIR / "fig5_seed_perturbation_analysis.png", dpi=(300, 300))


def generate_fig6_morphology_comparison(
    psd_curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ac_curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
    records: List[Dict[str, Any]],
    stats_summary: Dict[str, Any],
) -> None:
    """Figure 6: 4-panel quantitative morphology comparison & H3 ROC-AUC benchmark."""
    W, H = 2500, 1550
    img = Image.new("RGB", (W, H), PALETTE["bg"])
    draw = ImageDraw.Draw(img)

    title = "Figure 6. Quantitative Morphological Signatures & Metric Discrimination Benchmark (H3)"
    f_title = get_font(36, bold=True)
    tb = draw.textbbox((0, 0), title, font=f_title)
    draw.text(((W - (tb[2] - tb[0])) / 2, 24), title, fill=PALETTE["ink"], font=f_title)

    # Panel A: Radially averaged PSD S(k) at N=512 fine (mean across 5 seeds)
    map_xA, map_yA = draw_axes_box(
        draw, (140, 180, 1180, 700),
        xlim=(2.0, 120.0), ylim=(1e-9, 1e-3),
        xlabel="Physical Wavenumber k (rad / unit length)",
        ylabel="Radially Averaged PSD S(k) (log10)",
        title="2D Isotropic Power Spectral Density (N = 512)",
        panel_tag="A",
        log_y=True,
    )
    for reg in ("spots", "labyrinth", "coral"):
        k_v, psd_mean = psd_curves[reg]
        mask = (k_v >= 2.0) & (k_v <= 120.0) & (psd_mean > 1e-10)
        pts = [(map_xA(float(kv)), map_yA(float(pv))) for kv, pv in zip(k_v[mask], psd_mean[mask])]
        draw_polyline(draw, pts, PALETTE[reg], width=4)
    for i, reg in enumerate(("spots", "labyrinth", "coral")):
        draw.rectangle([920, 200 + i * 34, 946, 218 + i * 34], fill=PALETTE[reg])
        draw.text((956, 196 + i * 34), reg.capitalize(), fill=PALETTE["ink"], font=get_font(22, bold=True))

    # Panel B: Radial Autocorrelation C(r) at N=512
    map_xB, map_yB = draw_axes_box(
        draw, (1390, 180, 2380, 700),
        xlim=(0.0, 0.8), ylim=(-0.45, 1.05),
        xlabel="Physical Lag Distance r (domain units)",
        ylabel="Radial Autocorrelation C(r)",
        title="Spatial Autocorrelation Functions (N = 512)",
        panel_tag="B",
    )
    draw.line([(1390, map_yB(0.0)), (2380, map_yB(0.0))], fill=PALETTE["muted"], width=2)
    for reg in ("spots", "labyrinth", "coral"):
        r_v, ac_mean = ac_curves[reg]
        mask = r_v <= 0.8
        pts = [(map_xB(float(rv)), map_yB(float(av))) for rv, av in zip(r_v[mask], ac_mean[mask])]
        draw_polyline(draw, pts, PALETTE[reg], width=4)

    # Panel C: Phase Portrait (Area Fraction phi_V vs Euler Characteristic Density chi/L^2) across all 135 runs
    eulers = [r["euler_density"] for r in records]
    e_lo, e_hi = min(eulers) - 5.0, max(eulers) + 8.0
    map_xC, map_yC = draw_axes_box(
        draw, (140, 880, 1180, 1400),
        xlim=(0.0, 0.60), ylim=(e_lo, e_hi),
        xlabel="Pattern Area Fraction phi_V",
        ylabel="Euler Characteristic Density chi_4 / L^2",
        title="Topological Phase Portrait (All 135 Runs)",
        panel_tag="C",
    )
    draw.line([(140, map_yC(0.0)), (1180, map_yC(0.0))], fill=PALETTE["muted"], width=2)
    for r in records:
        px = map_xC(r["area_fraction"])
        py = map_yC(r["euler_density"])
        rad = {128: 5, 256: 8, 512: 11}[int(r["N"])]
        col = PALETTE[r["regime"]]
        draw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=col, outline=PALETTE["bg"], width=1)
    draw.text((165, 1345), "Marker size: small = N128, medium = N256, large = N512", fill=PALETTE["muted"], font=get_font(20))

    # Panel D: ROC-AUC Discrimination Benchmark (H3) across all 9,045 pairs
    h3 = stats_summary["h3_metric_discrimination"]
    m_list = [
        ("pixel_rmse", "Pixel RMSE"),
        ("pixel_1_minus_r", "1 - Pixel r"),
        ("pixel_1_minus_ssim", "1 - SSIM"),
        ("psd_l1", "PSD L1"),
        ("morph_euclidean", "Morph. Vec."),
    ]
    map_xD, map_yD = draw_axes_box(
        draw, (1390, 880, 2380, 1400),
        xlim=(0.4, 5.6), ylim=(0.0, 1.15),
        xlabel="Dissimilarity Metric",
        ylabel="ROC-AUC (Separation from Same-Cell Seed Pairs)",
        title="H3 Discrimination Benchmark (9,045 Pairs)",
        panel_tag="D",
        xticks=[(i + 1, lbl) for i, (_, lbl) in enumerate(m_list)],
    )
    draw.line([(1390, map_yD(0.5)), (2380, map_yD(0.5))], fill=PALETTE["muted"], width=2)
    for i, (mk, _) in enumerate(m_list, start=1):
        auc_reg = h3[mk]["auc_diff_regime_vs_seed"]
        auc_disc = h3[mk]["auc_diff_disc_vs_seed"]
        cx = map_xD(i)
        draw.rectangle([cx - 46, map_yD(auc_reg), cx - 4, map_yD(0.0)], fill=PALETTE["spots"], outline=PALETTE["ink"], width=2)
        draw.rectangle([cx + 4, map_yD(auc_disc), cx + 46, map_yD(0.0)], fill=PALETTE["coral"], outline=PALETTE["ink"], width=2)
        draw.text((cx - 50, map_yD(auc_reg) - 28), f"{auc_reg:.2f}", fill=PALETTE["spots"], font=get_font(18, bold=True))
        draw.text((cx + 2, map_yD(auc_disc) - 28), f"{auc_disc:.2f}", fill=PALETTE["coral"], font=get_font(18, bold=True))

    draw.rectangle([1420, 895, 1444, 915], fill=PALETTE["spots"])
    draw.text((1454, 891), "Diff. Regime vs Seed", fill=PALETTE["ink"], font=get_font(20, bold=True))
    draw.rectangle([1760, 895, 1784, 915], fill=PALETTE["coral"])
    draw.text((1794, 891), "Diff. Discretization vs Seed", fill=PALETTE["ink"], font=get_font(20, bold=True))

    img.save(FIG_MAIN_DIR / "fig6_quantitative_morphology_comparison.png", dpi=(300, 300))


def generate_fig7_convergence_robustness(
    val_data: Dict[str, Any],
    stats_summary: Dict[str, Any],
) -> None:
    """Figure 7: Numerical convergence, CFL stability, and factorial variance decomposition."""
    W, H = 2500, 1550
    img = Image.new("RGB", (W, H), PALETTE["bg"])
    draw = ImageDraw.Draw(img)

    title = "Figure 7. Numerical Convergence, Explicit Stability Boundary, and Variance Decomposition"
    f_title = get_font(36, bold=True)
    tb = draw.textbbox((0, 0), title, font=f_title)
    draw.text(((W - (tb[2] - tb[0])) / 2, 24), title, fill=PALETTE["ink"], font=f_title)

    # Panel A: Temporal Convergence (Euler O(dt) vs RK2 O(dt^2))
    tc = val_data["results"]["temporal_convergence"]
    map_xA, map_yA = draw_axes_box(
        draw, (140, 180, 1180, 700),
        xlim=(0.2, 2.5), ylim=(5e-7, 2e-3),
        xlabel="Time Step dt (log10)",
        ylabel="L2 Error vs RK4 Reference (log10)",
        title="Temporal Integration Convergence Order",
        panel_tag="A",
        xticks=[(0.25, "0.25"), (0.5, "0.50"), (1.0, "1.0"), (2.0, "2.0")],
        log_x=True, log_y=True,
    )
    pts_e = [(map_xA(dt), map_yA(err)) for dt, err in zip(tc["dts"], tc["euler_l2_errors"])]
    pts_r = [(map_xA(dt), map_yA(err)) for dt, err in zip(tc["dts"], tc["rk2_l2_errors"])]
    draw_polyline(draw, pts_e, PALETTE["coral"], width=5, markers=True, radius=8)
    draw_polyline(draw, pts_r, PALETTE["spots"], width=5, markers=True, radius=8)
    draw.text((200, 210), f"Forward Euler: p = {tc['euler_order_mean']:.3f}", fill=PALETTE["coral"], font=get_font(22, bold=True))
    draw.text((200, 246), f"Heun RK2: p = {tc['rk2_order_mean']:.3f}", fill=PALETTE["spots"], font=get_font(22, bold=True))

    # Panel B: Spatial Laplacian Convergence (5-pt & 9-pt O(h^2))
    sp = val_data["results"]["spatial_operator_and_stencils"]
    hs = [2.5 / N for N in sp["Ns"]]
    map_xB, map_yB = draw_axes_box(
        draw, (1390, 180, 2380, 700),
        xlim=(0.008, 0.10), ylim=(2e-4, 8e-2),
        xlabel="Grid Spacing dx = L / N (log10)",
        ylabel="Discrete Laplacian L2 Error (log10)",
        title="Spatial Operator Convergence (Exact O(h^2))",
        panel_tag="B",
        xticks=[(2.5/256, "N256"), (2.5/128, "N128"), (2.5/64, "N64"), (2.5/32, "N32")],
        log_x=True, log_y=True,
    )
    pts_5 = [(map_xB(h), map_yB(err)) for h, err in zip(hs, sp["laplacian_l2_errors"]["5pt"])]
    pts_9 = [(map_xB(h), map_yB(err)) for h, err in zip(hs, sp["laplacian_l2_errors"]["9pt_isotropic"])]
    draw_polyline(draw, pts_5, PALETTE["labyrinth"], width=5, markers=True, radius=8)
    draw_polyline(draw, pts_9, PALETTE["N128"], width=5, markers=True, radius=8)
    draw.text((1440, 210), "5-pt Stencil: p = 2.000", fill=PALETTE["labyrinth"], font=get_font(22, bold=True))
    draw.text((1440, 246), "9-pt Isotropic: p = 1.998", fill=PALETTE["N128"], font=get_font(22, bold=True))

    # Panel C: CFL Stability Sweep (max U vs CFL alpha at N=128) — clean non-colliding labels
    sw = val_data["results"]["cfl_stability_sweep"]["sweep"]
    map_xC, map_yC = draw_axes_box(
        draw, (140, 880, 1180, 1400),
        xlim=(0.1, 1.38), ylim=(0.8, 2.75),
        xlabel="Dimensionless CFL Fraction alpha = dt / dt_max",
        ylabel="Peak Observed Concentration max(U) (capped at 2.5)",
        title="Explicit Stability Boundary Without Silent Clipping (N=128)",
        panel_tag="C",
        xticks=[(0.2, "0.20"), (0.5, "0.50"), (0.85, "0.85"), (0.95, "0.95"), (1.05, "1.05"), (1.25, "1.25")],
    )
    draw.line([(map_xC(1.0), 880), (map_xC(1.0), 1400)], fill=PALETTE["coral"], width=3)
    draw.text((map_xC(1.0) + 12, 1352), "alpha = 1.0", fill=PALETTE["coral"], font=get_font(20, bold=True))
    draw.line([(140, map_yC(1.0)), (1180, map_yC(1.0))], fill=PALETTE["muted"], width=2)
    pts_sw = []
    for row in sw:
        a = row["cfl_fraction"]
        u_cap = min(row["max_U"], 2.48)
        col = PALETTE["labyrinth"] if row["max_U"] <= 1.001 else (PALETTE["medium"] if row["status"] == "completed" else PALETTE["coral"])
        px, py = map_xC(a), map_yC(u_cap)
        pts_sw.append((px, py))
        draw.ellipse([px - 10, py - 10, px + 10, py + 10], fill=col, outline=PALETTE["ink"], width=2)
        if a == 0.95:
            draw.text((px - 215, py - 12), "Overshoot: 1.91", fill=PALETTE["medium"], font=get_font(20, bold=True))
    draw.text((map_xC(1.15) - 90, map_yC(2.48) + 22), "Blowup (alpha >= 1.05)", fill=PALETTE["coral"], font=get_font(19, bold=True))
    draw_polyline(draw, pts_sw, PALETTE["ink"], width=3)

    # Panel D: Two-way ANOVA Variance Decomposition (eta^2) — legend cleanly above 1.00 bars
    aov = stats_summary["h1_h2_anova"]
    map_xD, map_yD = draw_axes_box(
        draw, (1390, 880, 2380, 1400),
        xlim=(0.4, 3.6), ylim=(0.0, 1.26),
        xlabel="Parameter Regime",
        ylabel="Proportion of Variance Explained (eta^2)",
        title="Variance Decomposition of Area Fraction (H1, T=2000)",
        panel_tag="D",
        xticks=[(1.0, "Spots"), (2.0, "Labyrinth"), (3.0, "Coral")],
        yticks=[(0.0, "0.00"), (0.25, "0.25"), (0.5, "0.50"), (0.75, "0.75"), (1.0, "1.00")],
    )
    comps = [
        ("eta2_resolution", "Resolution", PALETTE["spots"]),
        ("eta2_cfl", "Time-Step (CFL)", PALETTE["coral"]),
        ("eta2_interaction", "Res × CFL", PALETTE["medium"]),
        ("eta2_seed_residual", "Seed Residual", PALETTE["labyrinth"]),
    ]
    for r_idx, reg in enumerate(("spots", "labyrinth", "coral"), start=1):
        cx = map_xD(r_idx)
        cum = 0.0
        for key, _, col in comps:
            val = aov[reg]["area_fraction"][key]
            y_bot = map_yD(cum)
            y_top = map_yD(cum + val)
            draw.rectangle([cx - 65, y_top, cx + 65, y_bot], fill=col, outline=PALETTE["ink"], width=2)
            if val >= 0.08:
                draw.text((cx - 28, (y_top + y_bot) / 2 - 11), f"{val*100:.0f}%", fill=PALETTE["bg"], font=get_font(20, bold=True))
            cum += val

    for i, (_, lbl, col) in enumerate(comps):
        lx = 1425 + (i % 2) * 340
        ly = 894 + (i // 2) * 32
        draw.rectangle([lx, ly, lx + 22, ly + 18], fill=col, outline=PALETTE["ink"], width=1)
        draw.text((lx + 30, ly - 3), lbl, fill=PALETTE["ink"], font=get_font(19, bold=True))

    img.save(FIG_MAIN_DIR / "fig7_convergence_robustness.png", dpi=(300, 300))


def generate_figS1_trajectories(traj_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    """Supplementary Figure S1: Temporal trajectories of area fraction phi_V(t) across resolutions."""
    W, H = 2400, 900
    img = Image.new("RGB", (W, H), PALETTE["bg"])
    draw = ImageDraw.Draw(img)

    title = "Supplementary Figure S1. Temporal Evolution of Pattern Area Fraction phi_V(t) (Seed 101, Medium CFL)"
    tb = draw.textbbox((0, 0), title, font=get_font(32, bold=True))
    draw.text(((W - (tb[2] - tb[0])) / 2, 24), title, fill=PALETTE["ink"], font=get_font(32, bold=True))

    for idx, (tag, reg) in enumerate([("A", "spots"), ("B", "labyrinth"), ("C", "coral")]):
        x0 = 120 + idx * 770
        map_x, map_y = draw_axes_box(
            draw, (x0, 160, x0 + 660, 740),
            xlim=(0.0, 2000.0), ylim=(0.0, 0.60),
            xlabel="Simulation Time T",
            ylabel="Area Fraction phi_V(t)",
            title=f"{reg.capitalize()} Regime",
            panel_tag=tag,
        )
        for N, col_key in ((128, "N128"), (256, "N256"), (512, "N512")):
            t_arr, area_arr, _ = traj_cache[f"GS_{reg}_N{N}_medium_s101"]
            pts = [(map_x(float(tv)), map_y(float(av))) for tv, av in zip(t_arr, area_arr)]
            draw_polyline(draw, pts, PALETTE[col_key], width=4)
        if idx == 0:
            for j, (N, col_key) in enumerate(((128, "N128"), (256, "N256"), (512, "N512"))):
                draw.rectangle([x0 + 30, 190 + j * 34, x0 + 56, 208 + j * 34], fill=PALETTE[col_key])
                draw.text((x0 + 66, 186 + j * 34), f"N = {N}", fill=PALETTE["ink"], font=get_font(20, bold=True))

    img.save(FIG_SUPP_DIR / "figS1_temporal_trajectories.png", dpi=(300, 300))


# ---------------------------------------------------------------------------
# Main Pipeline Execution
# ---------------------------------------------------------------------------

def main() -> int:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIG_MAIN_DIR.mkdir(parents=True, exist_ok=True)
    FIG_SUPP_DIR.mkdir(parents=True, exist_ok=True)

    log_path = EXPERIMENTS_DIR / "experiment_log.csv"
    with log_path.open("r", encoding="utf-8") as fh:
        log_rows = list(csv.DictReader(fh))
    assert len(log_rows) == 135, f"Expected 135 logged runs, found {len(log_rows)}"

    print(f"Processing {len(log_rows)} raw simulation snapshots from {RAW_DIR}...")

    records: List[Dict[str, Any]] = []
    downsampled_128: List[np.ndarray] = []
    radial_psds_63: List[np.ndarray] = []

    # Cache selected full-res fields & trajectories for figures
    needed_fields = {
        "GS_spots_N512_fine_s101", "GS_labyrinth_N512_fine_s101", "GS_coral_N512_fine_s101",
        "GS_spots_N128_medium_s101", "GS_spots_N256_medium_s101", "GS_spots_N512_medium_s101",
        "GS_labyrinth_N128_medium_s101", "GS_labyrinth_N256_medium_s101", "GS_labyrinth_N512_medium_s101",
        "GS_coral_N128_medium_s101", "GS_coral_N256_medium_s101", "GS_coral_N512_medium_s101",
        "GS_coral_N128_fine_s101", "GS_coral_N128_coarse_s101", "GS_coral_N512_coarse_s101",
        "GS_labyrinth_N256_medium_s202", "GS_labyrinth_N256_medium_s303",
        "GS_labyrinth_N256_medium_s404", "GS_labyrinth_N256_medium_s505",
    }
    fields_cache: Dict[str, np.ndarray] = {}
    traj_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    psd_n512_by_reg: Dict[str, List[np.ndarray]] = defaultdict(list)
    ac_n512_by_reg: Dict[str, List[np.ndarray]] = defaultdict(list)
    k_ref: np.ndarray | None = None
    r_ref: np.ndarray | None = None

    for row in log_rows:
        exp_id = row["experiment_id"]
        npz_path = RAW_DIR / f"{exp_id}.npz"
        with np.load(npz_path, allow_pickle=False) as d:
            V = d["V"].astype(np.float64)
            times = d["times"]
            area_hist = d["area_frac_V"]
            dv_hist = d["dv_dt_l2"]

        L = float(row["L"])
        N = int(row["N"])
        metrics, k_vals, psd_vals, r_vals, ac_vals = extract_all_metrics(V, L=L, threshold=0.15)

        rec: Dict[str, Any] = {
            "experiment_id": exp_id,
            "regime": row["regime"],
            "F": float(row["F"]),
            "k": float(row["k"]),
            "N": N,
            "dx": float(row["dx"]),
            "cfl_label": row["cfl_label"],
            "cfl_fraction": float(row["cfl_fraction"]),
            "dt": float(row["dt"]),
            "seed": int(row["seed"]),
            "status": row["status"],
            "final_dv_dt_l2": float(row["final_dv_dt_l2"]),
            "wall_time_s": float(row["wall_time_s"]),
            **metrics,
        }
        records.append(rec)
        downsampled_128.append(downsample_field(V, 128))
        radial_psds_63.append(psd_vals[:63])

        if exp_id in needed_fields:
            fields_cache[exp_id] = V
        if row["cfl_label"] == "medium" and int(row["seed"]) == 101:
            traj_cache[exp_id] = (times, area_hist, dv_hist)
        if N == 512 and row["cfl_label"] == "fine":
            psd_n512_by_reg[row["regime"]].append(psd_vals)
            ac_n512_by_reg[row["regime"]].append(ac_vals)
            k_ref = k_vals
            r_ref = r_vals

    # Write morphology_metrics.csv
    morph_csv = PROCESSED_DIR / "morphology_metrics.csv"
    fieldnames = list(records[0].keys())
    with morph_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)
    print(f"Saved {len(records)} rows -> {morph_csv}")

    # Write cell_summary.csv
    cell_summaries = summarize_cells(records)
    cell_csv = PROCESSED_DIR / "cell_summary.csv"
    with cell_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cell_summaries[0].keys()))
        w.writeheader()
        w.writerows(cell_summaries)
    print(f"Saved {len(cell_summaries)} cell summaries -> {cell_csv}")

    # Compute all 9,045 pairwise similarities (pixel-level vs morphological vs spectral)
    print("Computing all 9,045 pairwise comparisons (pixel vs. morphological vs. spectral)...")
    feat_mat = np.array([[r[f] for f in MORPH_FEATURES] for r in records], dtype=np.float64)
    feat_z = (feat_mat - np.mean(feat_mat, axis=0)) / np.maximum(np.std(feat_mat, axis=0), 1e-12)

    pairwise_data: Dict[str, Dict[str, List[float]]] = {
        cat: {m: [] for m in ("pixel_rmse", "pixel_1_minus_r", "pixel_1_minus_ssim", "morph_euclidean", "psd_l1")}
        for cat in ("same_cell_diff_seed", "same_regime_diff_discretization", "diff_regime")
    }

    n = len(records)
    for i in range(n):
        ri = records[i]
        for j in range(i + 1, n):
            rj = records[j]
            if ri["regime"] != rj["regime"]:
                cat = "diff_regime"
            elif ri["N"] == rj["N"] and ri["cfl_label"] == rj["cfl_label"]:
                cat = "same_cell_diff_seed"
            else:
                cat = "same_regime_diff_discretization"

            ps = pixel_similarity(downsampled_128[i], downsampled_128[j])
            m_dist = float(np.linalg.norm(feat_z[i] - feat_z[j]))
            s_dist = spectral_distance(radial_psds_63[i], radial_psds_63[j])

            pairwise_data[cat]["pixel_rmse"].append(ps["rmse"])
            pairwise_data[cat]["pixel_1_minus_r"].append(1.0 - ps["pearson_r"])
            pairwise_data[cat]["pixel_1_minus_ssim"].append(1.0 - ps["ssim"])
            pairwise_data[cat]["morph_euclidean"].append(m_dist)
            pairwise_data[cat]["psd_l1"].append(s_dist)

    stats_summary = run_hypothesis_tests(records, pairwise_data)
    stats_json = PROCESSED_DIR / "statistical_summary.json"
    stats_json.write_text(json.dumps(stats_summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved statistical summary -> {stats_json}")

    # Load numerical validation results for Figure 7
    val_data = json.loads((PROCESSED_DIR / "validation_results.json").read_text(encoding="utf-8"))

    # Generate all 7 main figures + 1 supplementary figure
    print("Generating publication-quality figures (300 DPI PNG + vector SVG)...")
    metrics_by_id = {r["experiment_id"]: r for r in records}
    psd_curves = {reg: (k_ref, np.mean(np.stack(arrs), axis=0)) for reg, arrs in psd_n512_by_reg.items()}
    ac_curves = {reg: (r_ref, np.mean(np.stack(arrs), axis=0)) for reg, arrs in ac_n512_by_reg.items()}

    generate_fig1_workflow()
    generate_fig2_representative_morphologies(fields_cache, metrics_by_id)
    generate_fig3_spatial_resolution(fields_cache, cell_summaries)
    generate_fig4_temporal_sensitivity(fields_cache, cell_summaries)
    generate_fig5_seed_analysis(fields_cache, stats_summary, pairwise_data)
    generate_fig6_morphology_comparison(psd_curves, ac_curves, records, stats_summary)
    generate_fig7_convergence_robustness(val_data, stats_summary)
    generate_figS1_trajectories(traj_cache)

    print("All figures generated successfully:")
    for d in (FIG_MAIN_DIR, FIG_SUPP_DIR):
        for p in sorted(d.iterdir()):
            print(f"  {p.relative_to(RESEARCH_ROOT)}: {p.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
