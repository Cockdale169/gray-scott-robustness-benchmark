"""Run-level statistical inference and hypothesis testing for H1-H4.

All statistical analyses operate strictly at the level of independent simulation
runs (n = 135 total; n = 5 independent random seeds per factorial cell), avoiding
pseudo-replication of correlated grid pixels or time-series frames.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


MORPH_FEATURES: List[str] = [
    "area_fraction",
    "characteristic_wavelength",
    "correlation_length",
    "component_density",
    "perimeter_density",
    "euler_density",
]


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 4000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> Tuple[float, float]:
    """Nonparametric percentile bootstrap 95% confidence interval for the mean."""
    arr = np.asarray([v for v in values if not math.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan")
    if len(arr) == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def cohens_d(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute pooled-SD Cohen's d effect size between two independent groups."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    if pooled < 1e-12:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled)


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down multiplicity correction."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda t: t[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def two_way_anova_balanced(
    records: List[Dict[str, Any]],
    metric: str,
    factor_a: str = "N",
    factor_b: str = "cfl_label",
    n_perm: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Balanced two-way ANOVA (Resolution x CFL) with assumption diagnostics & permutation p-values."""
    vals = np.array([float(r[metric]) for r in records], dtype=np.float64)
    grand_mean = float(np.mean(vals))
    ss_total = float(np.sum((vals - grand_mean) ** 2))

    levels_a = sorted({r[factor_a] for r in records})
    levels_b = sorted({r[factor_b] for r in records})
    a_n = len(levels_a)
    b_n = len(levels_b)

    by_a = {lv: [float(r[metric]) for r in records if r[factor_a] == lv] for lv in levels_a}
    by_b = {lv: [float(r[metric]) for r in records if r[factor_b] == lv] for lv in levels_b}
    by_ab = {
        (la, lb): [float(r[metric]) for r in records if r[factor_a] == la and r[factor_b] == lb]
        for la in levels_a
        for lb in levels_b
    }

    ss_a = sum(len(v) * (float(np.mean(v)) - grand_mean) ** 2 for v in by_a.values())
    ss_b = sum(len(v) * (float(np.mean(v)) - grand_mean) ** 2 for v in by_b.values())
    ss_within = sum(
        float(np.sum((np.asarray(v) - float(np.mean(v))) ** 2)) for v in by_ab.values()
    )
    ss_ab = max(0.0, ss_total - ss_a - ss_b - ss_within)

    df_a = a_n - 1
    df_b = b_n - 1
    df_ab = df_a * df_b
    df_err = len(records) - (a_n * b_n)

    ms_err = ss_within / max(df_err, 1)
    f_a = (ss_a / max(df_a, 1)) / max(ms_err, 1e-18)
    f_b = (ss_b / max(df_b, 1)) / max(ms_err, 1e-18)
    f_ab = (ss_ab / max(df_ab, 1)) / max(ms_err, 1e-18)

    p_a = float(stats.f.sf(f_a, df_a, df_err))
    p_b = float(stats.f.sf(f_b, df_b, df_err))
    p_ab = float(stats.f.sf(f_ab, df_ab, df_err))

    # Parametric assumption diagnostics: Shapiro-Wilk on residuals & Levene across cells
    cell_means = {k: float(np.mean(v)) for k, v in by_ab.items()}
    residuals = np.array(
        [float(r[metric]) - cell_means[(r[factor_a], r[factor_b])] for r in records],
        dtype=np.float64,
    )
    if float(np.std(residuals)) > 1e-12 and len(residuals) >= 3:
        sw_stat, sw_p = stats.shapiro(residuals)
    else:
        sw_stat, sw_p = 1.0, 1.0

    cell_groups = [np.asarray(v, dtype=np.float64) for v in by_ab.values() if len(v) > 0]
    cell_sds = [float(np.std(g, ddof=1)) for g in cell_groups if len(g) > 1]
    min_sd = min(cell_sds) if cell_sds else 0.0
    max_sd = max(cell_sds) if cell_sds else 0.0
    sd_ratio = float(max_sd / min_sd) if min_sd > 1e-12 else float("inf")
    if len(cell_groups) >= 2 and any(float(np.std(g)) > 1e-12 for g in cell_groups):
        lev_stat, lev_p = stats.levene(*cell_groups)
    else:
        lev_stat, lev_p = 0.0, 1.0

    assumptions_met = bool((float(sw_p) >= 0.05) and (float(lev_p) >= 0.05))

    # Nonparametric permutation ANOVA (Freedman-Lane / unrestricted label shuffle)
    a_idx = np.array([levels_a.index(r[factor_a]) for r in records], dtype=np.int64)
    b_idx = np.array([levels_b.index(r[factor_b]) for r in records], dtype=np.int64)
    ab_idx = a_idx * b_n + b_idx
    n_cells = a_n * b_n
    counts_a = np.bincount(a_idx, minlength=a_n).astype(np.float64)
    counts_b = np.bincount(b_idx, minlength=b_n).astype(np.float64)
    counts_ab = np.bincount(ab_idx, minlength=n_cells).astype(np.float64)

    rng = np.random.default_rng(seed)
    ge_a = 0
    ge_b = 0
    ge_ab = 0
    for _ in range(n_perm):
        perm = rng.permutation(vals)
        ma = np.bincount(a_idx, weights=perm, minlength=a_n) / np.maximum(counts_a, 1.0)
        mb = np.bincount(b_idx, weights=perm, minlength=b_n) / np.maximum(counts_b, 1.0)
        mab = np.bincount(ab_idx, weights=perm, minlength=n_cells) / np.maximum(counts_ab, 1.0)
        p_ssa = float(np.sum(counts_a * (ma - grand_mean) ** 2))
        p_ssb = float(np.sum(counts_b * (mb - grand_mean) ** 2))
        p_ssw = float(np.sum((perm - mab[ab_idx]) ** 2))
        p_ssab = max(0.0, ss_total - p_ssa - p_ssb - p_ssw)
        p_mse = max(p_ssw / max(df_err, 1), 1e-18)
        if (p_ssa / max(df_a, 1)) / p_mse >= f_a - 1e-12:
            ge_a += 1
        if (p_ssb / max(df_b, 1)) / p_mse >= f_b - 1e-12:
            ge_b += 1
        if (p_ssab / max(df_ab, 1)) / p_mse >= f_ab - 1e-12:
            ge_ab += 1

    p_perm_a = float((ge_a + 1) / (n_perm + 1))
    p_perm_b = float((ge_b + 1) / (n_perm + 1))
    p_perm_ab = float((ge_ab + 1) / (n_perm + 1))

    denom_tot = max(ss_total, 1e-18)
    return {
        "ss_total": ss_total,
        "eta2_resolution": ss_a / denom_tot,
        "eta2_cfl": ss_b / denom_tot,
        "eta2_interaction": ss_ab / denom_tot,
        "eta2_seed_residual": ss_within / denom_tot,
        "partial_eta2_resolution": ss_a / max(ss_a + ss_within, 1e-18),
        "partial_eta2_cfl": ss_b / max(ss_b + ss_within, 1e-18),
        "F_resolution": float(f_a),
        "p_resolution": p_a,
        "p_perm_resolution": p_perm_a,
        "F_cfl": float(f_b),
        "p_cfl": p_b,
        "p_perm_cfl": p_perm_b,
        "F_interaction": float(f_ab),
        "p_interaction": p_ab,
        "p_perm_interaction": p_perm_ab,
        "shapiro_W": float(sw_stat),
        "shapiro_p": float(sw_p),
        "levene_F": float(lev_stat),
        "levene_p": float(lev_p),
        "cell_sd_ratio": sd_ratio,
        "parametric_assumptions_met": assumptions_met,
        "primary_inferential_test": "parametric_anova" if assumptions_met else "nonparametric_kruskal_and_permutation",
    }


def kruskal_effect_size(groups: List[List[float]]) -> Dict[str, float]:
    """Kruskal-Wallis H-test with epsilon-squared effect size."""
    clean = [g for g in groups if len(g) > 0]
    n_total = sum(len(g) for g in clean)
    k = len(clean)
    all_vals = [x for g in clean for x in g]
    if len(set(all_vals)) <= 1:
        return {"H": 0.0, "p": 1.0, "epsilon2": 0.0}
    h_stat, p_val = stats.kruskal(*clean)
    eps2 = max(0.0, (float(h_stat) - k + 1.0) / max(n_total - k, 1))
    return {"H": float(h_stat), "p": float(p_val), "epsilon2": float(eps2)}


def roc_auc_from_scores(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact ROC-AUC for separating positive (higher dissimilarity) from negative pairs."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u_stat, _ = stats.mannwhitneyu(pos, neg, alternative="greater")
    return float(u_stat / (len(pos) * len(neg)))


def summarize_cells(
    records: List[Dict[str, Any]],
    metrics: Sequence[str] = MORPH_FEATURES + ["mean_V", "std_V", "spectral_entropy", "final_dv_dt_l2", "fourfold_anisotropy_A4"],
) -> List[Dict[str, Any]]:
    """Compute per-cell (regime, N, cfl_label) descriptive statistics across 5 seeds."""
    grouped: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[(r["regime"], int(r["N"]), r["cfl_label"])].append(r)

    rows: List[Dict[str, Any]] = []
    for (regime, N, cfl), items in sorted(grouped.items()):
        row: Dict[str, Any] = {
            "regime": regime,
            "N": N,
            "cfl_label": cfl,
            "n_seeds": len(items),
        }
        for m in metrics:
            vals = [float(it[m]) for it in items]
            mean_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            cv_v = abs(sd_v / mean_v) if abs(mean_v) > 1e-12 else 0.0
            ci_lo, ci_hi = bootstrap_ci(vals)
            row[f"{m}_mean"] = mean_v
            row[f"{m}_sd"] = sd_v
            row[f"{m}_cv"] = cv_v
            row[f"{m}_ci95_lo"] = ci_lo
            row[f"{m}_ci95_hi"] = ci_hi
        rows.append(row)
    return rows


def run_hypothesis_tests(
    records: List[Dict[str, Any]],
    pairwise_data: Dict[str, Dict[str, List[float]]],
) -> Dict[str, Any]:
    """Execute structured statistical tests for Hypotheses H1, H2, H3, and H4."""
    regimes = sorted({r["regime"] for r in records})

    # H1 & H2: Factorial discretization sensitivity within each regime
    h1_anova: Dict[str, Dict[str, Any]] = {}
    h1_kruskal: Dict[str, Dict[str, Any]] = {}
    h1_posthoc: Dict[str, Dict[str, Any]] = {}
    raw_p_list: List[Tuple[str, str, str, float]] = []

    for reg in regimes:
        sub = [r for r in records if r["regime"] == reg]
        h1_anova[reg] = {}
        h1_kruskal[reg] = {}
        h1_posthoc[reg] = {}
        for m in MORPH_FEATURES:
            aov = two_way_anova_balanced(sub, m, factor_a="N", factor_b="cfl_label")
            h1_anova[reg][m] = aov
            res_groups = [[float(r[m]) for r in sub if int(r["N"]) == N] for N in (128, 256, 512)]
            cfl_groups = [[float(r[m]) for r in sub if r["cfl_label"] == c] for c in ("fine", "medium", "coarse")]
            kw_res = kruskal_effect_size(res_groups)
            kw_cfl = kruskal_effect_size(cfl_groups)
            h1_kruskal[reg][m] = {
                "resolution": kw_res,
                "cfl": kw_cfl,
                "parametric_assumptions_met": aov["parametric_assumptions_met"],
                "primary_inferential_test": aov["primary_inferential_test"],
            }
            raw_p_list.append((reg, m, "res", kw_res["p"]))
            raw_p_list.append((reg, m, "cfl", kw_cfl["p"]))

            # Post-hoc Cohen's d between resolutions (128 vs 256, 256 vs 512)
            h1_posthoc[reg][m] = {
                "d_128_vs_256": cohens_d(res_groups[0], res_groups[1]),
                "d_256_vs_512": cohens_d(res_groups[1], res_groups[2]),
                "d_128_vs_512": cohens_d(res_groups[0], res_groups[2]),
                "d_fine_vs_coarse": cohens_d(cfl_groups[0], cfl_groups[2]),
            }

    # Holm-Bonferroni correction across all 36 Kruskal-Wallis tests
    adj_ps = holm_bonferroni([t[3] for t in raw_p_list])
    for (reg, m, fac, _), adj_p in zip(raw_p_list, adj_ps):
        key = "resolution" if fac == "res" else "cfl"
        h1_kruskal[reg][m][key]["p_holm"] = adj_p

    # Dedicated coral CFL sensitivity analysis: full matrix vs excluding N=128 vs excluding (N=128, coarse)
    coral_all = [r for r in records if r["regime"] == "coral"]
    coral_no_n128 = [r for r in coral_all if int(r["N"]) in (256, 512)]
    coral_no_collapsed_cell = [
        r for r in coral_all if not (int(r["N"]) == 128 and r["cfl_label"] == "coarse")
    ]
    coral_cfl_sensitivity = {
        "full_matrix_N128_256_512": {
            "anova_area_fraction": h1_anova["coral"]["area_fraction"],
            "kruskal_cfl_area_fraction": h1_kruskal["coral"]["area_fraction"]["cfl"],
        },
        "excluding_N128_only_N256_512": {
            "n_runs": len(coral_no_n128),
            "anova_area_fraction": two_way_anova_balanced(
                coral_no_n128, "area_fraction", factor_a="N", factor_b="cfl_label"
            ),
            "kruskal_cfl_area_fraction": kruskal_effect_size(
                [[float(r["area_fraction"]) for r in coral_no_n128 if r["cfl_label"] == c] for c in ("fine", "medium", "coarse")]
            ),
        },
        "excluding_collapsed_cell_N128_coarse": {
            "n_runs": len(coral_no_collapsed_cell),
            "kruskal_cfl_area_fraction": kruskal_effect_size(
                [[float(r["area_fraction"]) for r in coral_no_collapsed_cell if r["cfl_label"] == c] for c in ("fine", "medium", "coarse")]
            ),
            "cfl_group_means": {
                c: float(np.mean([float(r["area_fraction"]) for r in coral_no_collapsed_cell if r["cfl_label"] == c]))
                for c in ("fine", "medium", "coarse")
            },
        },
    }

    # H3: Discrimination power of Pixel-level vs Morphological/Spectral metrics
    h3_metrics: Dict[str, Any] = {}
    for metric_name in ("pixel_rmse", "pixel_1_minus_r", "pixel_1_minus_ssim", "morph_euclidean", "psd_l1"):
        same_cell = pairwise_data["same_cell_diff_seed"][metric_name]
        same_reg_diff_disc = pairwise_data["same_regime_diff_discretization"][metric_name]
        diff_reg = pairwise_data["diff_regime"][metric_name]

        auc_regime = roc_auc_from_scores(diff_reg, same_cell)
        auc_disc = roc_auc_from_scores(same_reg_diff_disc, same_cell)
        d_regime = cohens_d(diff_reg, same_cell)
        d_disc = cohens_d(same_reg_diff_disc, same_cell)
        snr_regime = float(np.mean(diff_reg)) / max(float(np.mean(same_cell)), 1e-12)
        snr_disc = float(np.mean(same_reg_diff_disc)) / max(float(np.mean(same_cell)), 1e-12)

        h3_metrics[metric_name] = {
            "mean_same_cell_diff_seed": float(np.mean(same_cell)),
            "sd_same_cell_diff_seed": float(np.std(same_cell, ddof=1)),
            "mean_same_regime_diff_disc": float(np.mean(same_reg_diff_disc)),
            "mean_diff_regime": float(np.mean(diff_reg)),
            "auc_diff_regime_vs_seed": auc_regime,
            "auc_diff_disc_vs_seed": auc_disc,
            "cohens_d_regime_vs_seed": d_regime,
            "cohens_d_disc_vs_seed": d_disc,
            "snr_regime_over_seed": snr_regime,
            "snr_disc_over_seed": snr_disc,
        }

    # H4: Within-cell seed reproducibility (pixel divergence vs morphological CV & absolute SD)
    cell_summaries = summarize_cells(records)
    h4_seed_invariance: Dict[str, Any] = {
        "within_cell_pixel_rmse_mean": float(np.mean(pairwise_data["same_cell_diff_seed"]["pixel_rmse"])),
        "within_cell_pixel_r_mean": float(1.0 - np.mean(pairwise_data["same_cell_diff_seed"]["pixel_1_minus_r"])),
        "within_cell_ssim_mean": float(1.0 - np.mean(pairwise_data["same_cell_diff_seed"]["pixel_1_minus_ssim"])),
        "within_cell_morph_cv_by_metric": {},
    }
    for m in MORPH_FEATURES + ["mean_V"]:
        cvs = [c[f"{m}_cv"] for c in cell_summaries]
        sds = [c[f"{m}_sd"] for c in cell_summaries]
        h4_seed_invariance["within_cell_morph_cv_by_metric"][m] = {
            "mean_cv": float(np.mean(cvs)),
            "median_cv": float(np.median(cvs)),
            "max_cv": float(np.max(cvs)),
            "mean_sd": float(np.mean(sds)),
            "max_sd": float(np.max(sds)),
        }

    return {
        "n_runs": len(records),
        "h1_h2_anova": h1_anova,
        "h1_h2_kruskal_holm": h1_kruskal,
        "h1_h2_posthoc_cohens_d": h1_posthoc,
        "coral_cfl_outlier_sensitivity": coral_cfl_sensitivity,
        "h3_metric_discrimination": h3_metrics,
        "h4_seed_invariance": h4_seed_invariance,
    }
