"""Quantitative morphological, spectral, topological, and pixel-level metrics.

Implements four mathematically distinct descriptor families for 2D Gray-Scott
concentration fields V(x, y) on Omega = [0, L]^2:
  1. Pixel-level similarity: RMSE, Pearson r, windowed Gaussian SSIM (Wang et al., 2004)
  2. Spatial-frequency & correlation: 2D radially averaged PSD S(k), dominant
     wavenumber k*, characteristic wavelength lambda* = 2*pi/k*, spectral entropy,
     2D autocorrelation C(r), correlation length xi, first secondary peak lag
  3. Statistical morphology & integral geometry (Mecke, 1996): area fraction phi_V,
     periodic connected-component count & density, mean physical component area,
     component area CV, boundary/perimeter density, 2D Euler characteristic density
  4. Field moments & contrast: mean, SD, variance, contrast, Shannon entropy
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, label


def downsample_field(field: np.ndarray, target_N: int = 128) -> np.ndarray:
    """Exact area-averaging block reduction from N x N to target_N x target_N."""
    N = field.shape[0]
    if N == target_N:
        return field.astype(np.float64, copy=False)
    if N % target_N != 0:
        raise ValueError(f"Cannot exact-block downsample N={N} to target_N={target_N}")
    factor = N // target_N
    return field.astype(np.float64).reshape(target_N, factor, target_N, factor).mean(axis=(1, 3))


def otsu_threshold(field: np.ndarray, n_bins: int = 128) -> float:
    """Compute Otsu's binarization threshold on a continuous 2D field."""
    f = field.ravel()
    lo, hi = float(np.min(f)), float(np.max(f))
    if hi - lo < 1e-9:
        return 0.5 * (lo + hi)
    hist, edges = np.histogram(f, bins=n_bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = w1[-1] - w1
    m1 = np.cumsum(hist * centers)
    total_mean = m1[-1]
    valid = (w1 > 0) & (w2 > 0)
    mu1 = np.zeros_like(w1)
    mu2 = np.zeros_like(w2)
    mu1[valid] = m1[valid] / w1[valid]
    mu2[valid] = (total_mean - m1[valid]) / w2[valid]
    between = w1 * w2 * (mu1 - mu2) ** 2
    idx = int(np.argmax(between))
    return float(centers[idx])


def compute_radial_psd(
    field: np.ndarray,
    L: float = 2.5,
    max_mode: int = 63,
    min_mode: int = 5,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Compute 2D radially averaged PSD S(k) and intrinsic wavelength on [0, L]^2.

    To avoid low-wavenumber macro-envelope modes (mode <= 4, lambda > L/5 = 0.50)
    dominating partially filled domains, the intrinsic pattern peak is extracted
    from the azimuthally integrated radial shell power E(k) = sum_{|k|=m} |F(k)|^2
    (the exact 2D variance density per unit wavenumber dk) restricted to
    modes >= min_mode, prioritizing interior local maxima with parabolic sub-bin
    interpolation.

    Returns:
        k_vals: physical wavenumbers (rad / unit length) for integer modes 1..max_mode
        psd_vals: radially averaged power S(k) at each mode
        summary: dominant_k, characteristic_wavelength, spectral_entropy, fwhm_k
    """
    N = field.shape[0]
    centered = field.astype(np.float64) - float(np.mean(field))
    fft2 = np.fft.fft2(centered)
    power2d = (fft2.real ** 2 + fft2.imag ** 2) / (N * N * N * N)

    freqs = np.fft.fftfreq(N) * N  # integer modes
    kx, ky = np.meshgrid(freqs, freqs, indexing="ij")
    kr = np.rint(np.sqrt(kx * kx + ky * ky)).astype(np.int64)

    n_modes = min(max_mode, N // 2 - 1)
    radial_sum = np.bincount(kr.ravel(), weights=power2d.ravel(), minlength=n_modes + 1)
    radial_cnt = np.bincount(kr.ravel(), minlength=n_modes + 1)

    modes = np.arange(1, n_modes + 1, dtype=np.float64)
    shell_power = radial_sum[1 : n_modes + 1].astype(np.float64)
    psd_vals = np.zeros(n_modes, dtype=np.float64)
    valid = radial_cnt[1 : n_modes + 1] > 0
    psd_vals[valid] = shell_power[valid] / radial_cnt[1 : n_modes + 1][valid]

    dk = 2.0 * math.pi / L
    k_vals = modes * dk

    start_idx = max(0, min(min_mode - 1, n_modes - 1))
    total_p = float(np.sum(psd_vals))
    band_power = float(np.sum(shell_power[start_idx:]))
    if total_p > 1e-18 and band_power > 1e-18:
        # Detect interior local maxima of radial shell power E(k) for mode >= min_mode
        local_peaks = [
            i
            for i in range(max(1, start_idx), n_modes - 1)
            if shell_power[i] > shell_power[i - 1] and shell_power[i] >= shell_power[i + 1]
        ]
        if local_peaks:
            peak_idx = max(local_peaks, key=lambda i: float(shell_power[i]))
        else:
            peak_idx = start_idx + int(np.argmax(shell_power[start_idx:]))

        # Quadratic parabolic interpolation around peak for sub-bin accuracy
        if 0 < peak_idx < n_modes - 1:
            y0, y1, y2 = shell_power[peak_idx - 1], shell_power[peak_idx], shell_power[peak_idx + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-18 else 0.0
            delta = max(-0.5, min(0.5, delta))
            dom_mode = modes[peak_idx] + delta
        else:
            dom_mode = modes[peak_idx]
        dominant_k = float(dom_mode * dk)
        wavelength = float((2.0 * math.pi) / dominant_k)

        p_norm = psd_vals / total_p
        nz = p_norm > 0
        spec_entropy = float(-np.sum(p_norm[nz] * np.log(p_norm[nz])) / math.log(n_modes))

        # Spectral FWHM around intrinsic peak (width above half maximum in shell_power)
        half_max = 0.5 * float(shell_power[peak_idx])
        lo_i = peak_idx
        while lo_i > start_idx and shell_power[lo_i - 1] >= half_max:
            lo_i -= 1
        hi_i = peak_idx
        while hi_i < n_modes - 1 and shell_power[hi_i + 1] >= half_max:
            hi_i += 1
        fwhm_k = float((hi_i - lo_i + 1) * dk)
    else:
        dominant_k = float("nan")
        wavelength = float("nan")
        spec_entropy = 0.0
        fwhm_k = float("nan")

    summary = {
        "dominant_k": dominant_k,
        "characteristic_wavelength": wavelength,
        "spectral_entropy": spec_entropy,
        "spectral_fwhm_k": fwhm_k,
    }
    return k_vals, psd_vals, summary


def compute_fourfold_anisotropy(
    field: np.ndarray,
    min_mode: int = 5,
    max_mode: int = 30,
) -> float:
    """Compute signed 4-fold Cartesian anisotropy A4 = sum(P*cos(4*theta)) / sum(P).

    Values near 0 indicate isotropic angular spectra; positive values indicate
    cardinal-axis (0/90 deg) alignment and negative values indicate diagonal
    (45/135 deg) alignment. Magnitude |A4| quantifies 4-fold grid pinning.
    """
    N = field.shape[0]
    centered = field.astype(np.float64) - float(np.mean(field))
    fft2 = np.fft.fft2(centered)
    power2d = fft2.real ** 2 + fft2.imag ** 2

    freqs = np.fft.fftfreq(N) * N
    kx, ky = np.meshgrid(freqs, freqs, indexing="ij")
    kr = np.sqrt(kx * kx + ky * ky)
    band = (kr >= float(min_mode)) & (kr <= float(min(max_mode, N // 2 - 1)))
    p_band = power2d[band]
    total = float(np.sum(p_band))
    if total <= 1e-18:
        return 0.0
    theta = np.arctan2(ky[band], kx[band])
    return float(np.sum(p_band * np.cos(4.0 * theta)) / total)


def compute_radial_autocorrelation(
    field: np.ndarray,
    L: float = 2.5,
    n_bins: int = 64,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Compute periodic 2D radially averaged autocorrelation C(r) via FFT."""
    N = field.shape[0]
    dx = L / N
    centered = field.astype(np.float64) - float(np.mean(field))
    var = float(np.mean(centered * centered))
    if var < 1e-18:
        r_vals = np.linspace(0.0, 0.5 * L, n_bins)
        return r_vals, np.zeros(n_bins), {"correlation_length": 0.0, "autocorr_first_peak_r": float("nan")}

    fft2 = np.fft.fft2(centered)
    ac2d = np.fft.ifft2(fft2.real ** 2 + fft2.imag ** 2).real / (N * N * var)

    # Periodic lag indices in [-N/2, N/2)
    idx = np.fft.fftfreq(N) * N
    rx, ry = np.meshgrid(idx, idx, indexing="ij")
    r_phys = np.sqrt(rx * rx + ry * ry) * dx

    max_r = 0.5 * L
    edges = np.linspace(0.0, max_r, n_bins + 1)
    bin_idx = np.clip(np.digitize(r_phys.ravel(), edges) - 1, 0, n_bins - 1)
    mask = r_phys.ravel() <= max_r
    c_sum = np.bincount(bin_idx[mask], weights=ac2d.ravel()[mask], minlength=n_bins)
    c_cnt = np.bincount(bin_idx[mask], minlength=n_bins)
    c_vals = np.zeros(n_bins, dtype=np.float64)
    nz = c_cnt > 0
    c_vals[nz] = c_sum[nz] / c_cnt[nz]
    c_vals[0] = 1.0
    r_vals = 0.5 * (edges[:-1] + edges[1:])
    r_vals[0] = 0.0

    # First zero-crossing (correlation length xi)
    corr_len = float(max_r)
    for i in range(1, n_bins):
        if c_vals[i] <= 0.0:
            c0, c1 = c_vals[i - 1], c_vals[i]
            frac = c0 / max(c0 - c1, 1e-12)
            corr_len = float(r_vals[i - 1] + frac * (r_vals[i] - r_vals[i - 1]))
            break

    # First secondary positive peak after first zero-crossing (or minimum)
    first_peak_r = float("nan")
    min_passed = False
    for i in range(2, n_bins - 1):
        if c_vals[i] < c_vals[i - 1]:
            min_passed = True
        if min_passed and c_vals[i] > c_vals[i - 1] and c_vals[i] >= c_vals[i + 1] and c_vals[i] > 0.02:
            first_peak_r = float(r_vals[i])
            break

    return r_vals, c_vals, {
        "correlation_length": corr_len,
        "autocorr_first_peak_r": first_peak_r,
    }


def _periodic_connected_components(binary: np.ndarray) -> Tuple[int, np.ndarray]:
    """Count 4-connected foreground components with periodic torus edge merging."""
    labeled, n_raw = label(binary)  # default 4-connectivity
    if n_raw == 0:
        return 0, np.array([], dtype=np.int64)

    parent = list(range(n_raw + 1))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Merge top-bottom periodic boundary
    top = labeled[0, :]
    bot = labeled[-1, :]
    for a, b in zip(top, bot):
        if a > 0 and b > 0:
            union(int(a), int(b))

    # Merge left-right periodic boundary
    left = labeled[:, 0]
    right = labeled[:, -1]
    for a, b in zip(left, right):
        if a > 0 and b > 0:
            union(int(a), int(b))

    counts_raw = np.bincount(labeled.ravel(), minlength=n_raw + 1)
    merged_areas: Dict[int, int] = {}
    for cid in range(1, n_raw + 1):
        root = find(cid)
        merged_areas[root] = merged_areas.get(root, 0) + int(counts_raw[cid])

    areas = np.array(list(merged_areas.values()), dtype=np.int64)
    return len(areas), areas


def compute_minkowski_and_topology(
    field: np.ndarray,
    L: float = 2.5,
    threshold: float = 0.15,
) -> Dict[str, float]:
    """Compute area fraction, periodic connected components, perimeter density, and Euler density."""
    N = field.shape[0]
    dx = L / N
    cell_area = dx * dx
    domain_area = L * L

    binary = field > threshold
    area_frac = float(np.mean(binary))
    otsu_th = otsu_threshold(field)
    area_frac_otsu = float(np.mean(field > otsu_th))

    n_cc, areas_px = _periodic_connected_components(binary)
    cc_density = float(n_cc / domain_area)
    if n_cc > 0:
        areas_phys = areas_px.astype(np.float64) * cell_area
        mean_cc_area = float(np.mean(areas_phys))
        cc_area_cv = float(np.std(areas_phys, ddof=1) / mean_cc_area) if n_cc > 1 and mean_cc_area > 0 else 0.0
    else:
        mean_cc_area = 0.0
        cc_area_cv = 0.0

    # Isotropic 4-direction Cauchy-Crofton Euclidean perimeter estimator on periodic grid:
    #   P_CC = (pi / 8) * [ (n_0 + n_90) * dx + (n_45 + n_135) * (dx / sqrt(2)) ]
    # Eliminates the +25% Manhattan (L1) axis-alignment bias of raw edge counting.
    b_int = binary.astype(np.int8)
    n0 = int(np.sum(b_int != np.roll(b_int, -1, axis=1)))
    n90 = int(np.sum(b_int != np.roll(b_int, -1, axis=0)))
    n45 = int(np.sum(b_int != np.roll(np.roll(b_int, -1, axis=0), -1, axis=1)))
    n135 = int(np.sum(b_int != np.roll(np.roll(b_int, -1, axis=0), 1, axis=1)))
    perimeter_cc = (math.pi / 8.0) * (
        (n0 + n90) * dx + (n45 + n135) * (dx / math.sqrt(2.0))
    )
    perimeter_density = float(perimeter_cc / domain_area)

    # Exact dual-consistent 4-connected foreground Euler characteristic on periodic torus:
    # Matches 4-connected _periodic_connected_components (with 8-connected background).
    #   Vertices V_4 = foreground pixels
    #   Edges    E_4 = 4-adjacent foreground pixel pairs (horizontal + vertical)
    #   Faces    F_4 = 2x2 blocks of all-foreground pixels
    # Exact Euler characteristic: chi_4 = V_4 - E_4 + F_4 = b_0(4-fg) - b_1(8-bg holes)
    b00 = b_int
    b10 = np.roll(b_int, -1, axis=0)
    b01 = np.roll(b_int, -1, axis=1)
    b11 = np.roll(b10, -1, axis=1)
    n_verts_4 = int(np.sum(b00))
    n_edges_4 = int(np.sum(b00 & b10)) + int(np.sum(b00 & b01))
    n_faces_4 = int(np.sum(b00 & b10 & b01 & b11))
    euler_chi = float(n_verts_4 - n_edges_4 + n_faces_4)
    euler_density = float(euler_chi / domain_area)

    return {
        "area_fraction": area_frac,
        "otsu_threshold": otsu_th,
        "area_fraction_otsu": area_frac_otsu,
        "n_components": float(n_cc),
        "component_density": cc_density,
        "mean_component_area": mean_cc_area,
        "component_area_cv": cc_area_cv,
        "perimeter_density": perimeter_density,
        "euler_characteristic": euler_chi,
        "euler_density": euler_density,
    }


def compute_shannon_entropy(field: np.ndarray, n_bins: int = 64) -> float:
    """Normalized Shannon entropy of V concentration distribution on [0, 0.6]."""
    hist, _ = np.histogram(field.ravel(), bins=n_bins, range=(0.0, 0.6))
    total = float(np.sum(hist))
    if total <= 0:
        return 0.0
    p = hist / total
    nz = p > 0
    return float(-np.sum(p[nz] * np.log(p[nz])) / math.log(n_bins))


def extract_all_metrics(
    V: np.ndarray,
    L: float = 2.5,
    threshold: float = 0.15,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute complete morphological, spectral, and autocorrelation descriptor suite."""
    Vf = V.astype(np.float64, copy=False)
    k_vals, psd_vals, psd_summary = compute_radial_psd(Vf, L=L, max_mode=63, min_mode=5)
    r_vals, ac_vals, ac_summary = compute_radial_autocorrelation(Vf, L=L, n_bins=64)
    topo = compute_minkowski_and_topology(Vf, L=L, threshold=threshold)
    a4 = compute_fourfold_anisotropy(Vf, min_mode=5, max_mode=30)

    metrics: Dict[str, float] = {
        "mean_V": float(np.mean(Vf)),
        "std_V": float(np.std(Vf)),
        "var_V": float(np.var(Vf)),
        "contrast_V": float(np.max(Vf) - np.min(Vf)),
        "shannon_entropy": compute_shannon_entropy(Vf),
        "fourfold_anisotropy_A4": a4,
        **psd_summary,
        **ac_summary,
        **topo,
    }
    return metrics, k_vals, psd_vals, r_vals, ac_vals


def pixel_similarity(
    V1: np.ndarray,
    V2: np.ndarray,
    data_range: float = 0.6,
    L: float = 2.5,
    sigma_phys: float = 1.5 * (2.5 / 128.0),
) -> Dict[str, float]:
    """Compute pixel-level RMSE, Pearson r, and physically scaled Gaussian SSIM (Wang et al., 2004).

    The SSIM Gaussian window standard deviation is anchored to a fixed physical
    length scale `sigma_phys` (default 0.02930 domain units, equal to 1.5 pixels
    on the common 128x128 evaluation grid) so that SSIM remains physically
    consistent regardless of input grid resolution.
    """
    a = V1.astype(np.float64, copy=False)
    b = V2.astype(np.float64, copy=False)
    if a.shape != b.shape:
        target = min(a.shape[0], b.shape[0])
        a = downsample_field(a, target)
        b = downsample_field(b, target)

    diff = a - b
    rmse = float(np.sqrt(np.mean(diff * diff)))

    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa > 1e-12 and sb > 1e-12:
        pearson_r = float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (sa * sb))
    else:
        pearson_r = 0.0

    # Physically consistent windowed Gaussian SSIM (periodic wrap matching torus topology)
    dx_eval = L / a.shape[0]
    sigma_px = sigma_phys / dx_eval
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu1 = gaussian_filter(a, sigma=sigma_px, mode="wrap")
    mu2 = gaussian_filter(b, sigma=sigma_px, mode="wrap")
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    s1_sq = gaussian_filter(a * a, sigma=sigma_px, mode="wrap") - mu1_sq
    s2_sq = gaussian_filter(b * b, sigma=sigma_px, mode="wrap") - mu2_sq
    s12 = gaussian_filter(a * b, sigma=sigma_px, mode="wrap") - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * s12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2)
    ssim = float(np.mean(num / np.maximum(den, 1e-18)))

    return {"rmse": rmse, "pearson_r": pearson_r, "ssim": ssim}


def spectral_distance(psd1: np.ndarray, psd2: np.ndarray) -> float:
    """Normalized L1 distance between two radial power spectra (in [0, 2])."""
    s1 = float(np.sum(psd1))
    s2 = float(np.sum(psd2))
    if s1 <= 1e-18 or s2 <= 1e-18:
        return 2.0
    p1 = psd1 / s1
    p2 = psd2 / s2
    return float(np.sum(np.abs(p1 - p2)))
