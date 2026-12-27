"""Dedicated mechanistic and long-horizon control experiments for GrayScott-Bench.

Executes four targeted control studies (all float64, unclipped, deterministic):
  A. Long-horizon equilibrium control (T = 10,000 vs T = 2,000) across all 3
     regimes for N in {128, 256} (3 seeds) and N = 512 (seed 101, dt = 0.25).
  B. 5-point vs. 9-point isotropic stencil anisotropy comparison for coral
     (N in {128, 256}, 5 seeds, fixed dt = 0.50, T = 2,000).
  C. Explicit integrator stability control (Forward Euler vs. Heun RK2 vs. RK4)
     at (coral, N = 128, dt = 4.057 and dt = 4.0541, 5 seeds, T = 2,000).
  D. Fixed-dt spatial refinement control (dt = 0.25 across N in {128, 256, 512},
     all 3 regimes, 3 seeds, T = 2,000) de-confounding spatial N from absolute dt.

Writes:
  - TURING_LAB_RESEARCH/data/processed/control_experiments.json
  - Representative snapshots in TURING_LAB_RESEARCH/data/controls/*.npz
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from configuration import REGIMES
from morphology import extract_all_metrics
from simulation import SimulationConfig, run_simulation

RESEARCH_ROOT = THIS_DIR.parent
CONTROLS_DIR = RESEARCH_ROOT / "data" / "controls"
OUTPUT_JSON = RESEARCH_ROOT / "data" / "processed" / "control_experiments.json"


def _summarize_group(items: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(items)}
    for k in keys:
        vals = [float(it[k]) for it in items]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def _run_long_horizon_task(args: Tuple[str, int, float, int, bool]) -> Dict[str, Any]:
    regime, N, dt, seed, save_snap = args
    spec = REGIMES[regime]
    cfg_2k = SimulationConfig(
        experiment_id=f"CTRL_T2000_{regime}_N{N}_s{seed}",
        regime=regime,
        F=spec["F"],
        k=spec["k"],
        N=N,
        dt=dt,
        T_final=2000.0,
        diag_interval=200.0,
        seed=seed,
    )
    res_2k = run_simulation(cfg_2k, return_fields=True)
    m_2k, _, _, _, _ = extract_all_metrics(res_2k["V"], L=2.5, threshold=0.15)

    cfg_8k = SimulationConfig(
        experiment_id=f"CTRL_T10000_{regime}_N{N}_s{seed}",
        regime=regime,
        F=spec["F"],
        k=spec["k"],
        N=N,
        dt=dt,
        T_final=8000.0,
        diag_interval=500.0,
        seed=seed,
    )
    snap_path = (CONTROLS_DIR / f"CTRL_T10000_{regime}_N{N}_s{seed}.npz") if save_snap else None
    res_10k = run_simulation(
        cfg_8k,
        save_path=snap_path,
        initial_state=(res_2k["U"], res_2k["V"]),
        return_fields=True,
    )
    m_10k, _, _, _, _ = extract_all_metrics(res_10k["V"], L=2.5, threshold=0.15)

    return {
        "regime": regime,
        "N": N,
        "dt": res_2k["dt"],
        "seed": seed,
        "status_T2000": res_2k["status"],
        "status_T10000": res_10k["status"],
        "T2000": {
            "mean_V": m_2k["mean_V"],
            "area_fraction": m_2k["area_fraction"],
            "characteristic_wavelength": m_2k["characteristic_wavelength"],
            "perimeter_density": m_2k["perimeter_density"],
            "euler_density": m_2k["euler_density"],
            "final_dv_dt_l2": res_2k["final_dv_dt_l2"],
        },
        "T10000": {
            "mean_V": m_10k["mean_V"],
            "area_fraction": m_10k["area_fraction"],
            "characteristic_wavelength": m_10k["characteristic_wavelength"],
            "perimeter_density": m_10k["perimeter_density"],
            "euler_density": m_10k["euler_density"],
            "final_dv_dt_l2": res_10k["final_dv_dt_l2"],
        },
        "growth_ratio_area_10k_over_2k": m_10k["area_fraction"] / max(m_2k["area_fraction"], 1e-12),
        "growth_ratio_meanV_10k_over_2k": m_10k["mean_V"] / max(m_2k["mean_V"], 1e-12),
    }


def _run_stencil_task(args: Tuple[int, str, int, bool]) -> Dict[str, Any]:
    N, stencil, seed, save_snap = args
    spec = REGIMES["coral"]
    cfg = SimulationConfig(
        experiment_id=f"CTRL_STENCIL_coral_N{N}_{stencil}_s{seed}",
        regime="coral",
        F=spec["F"],
        k=spec["k"],
        N=N,
        dt=0.5,
        T_final=2000.0,
        stencil=stencil,
        diag_interval=200.0,
        seed=seed,
    )
    snap_path = (CONTROLS_DIR / f"CTRL_STENCIL_coral_N{N}_{stencil}_s{seed}.npz") if save_snap else None
    res = run_simulation(cfg, save_path=snap_path, return_fields=True)
    m, _, _, _, _ = extract_all_metrics(res["V"], L=2.5, threshold=0.15)
    return {
        "N": N,
        "stencil": stencil,
        "seed": seed,
        "dt": res["dt"],
        "status": res["status"],
        "area_fraction": m["area_fraction"],
        "mean_V": m["mean_V"],
        "perimeter_density": m["perimeter_density"],
        "characteristic_wavelength": m["characteristic_wavelength"],
        "fourfold_anisotropy_A4": m["fourfold_anisotropy_A4"],
        "abs_fourfold_anisotropy": abs(m["fourfold_anisotropy_A4"]),
    }


def _run_integrator_task(args: Tuple[str, float, int]) -> Dict[str, Any]:
    integrator, dt, seed = args
    spec = REGIMES["coral"]
    cfg = SimulationConfig(
        experiment_id=f"CTRL_INTEG_coral_N128_{integrator}_dt{dt:.3f}_s{seed}",
        regime="coral",
        F=spec["F"],
        k=spec["k"],
        N=128,
        dt=dt,
        T_final=2000.0,
        integrator=integrator,
        stencil="5pt",
        diag_interval=200.0,
        seed=seed,
    )
    res = run_simulation(cfg, return_fields=True)
    m, _, _, _, _ = extract_all_metrics(res["V"], L=2.5, threshold=0.15)
    return {
        "integrator": integrator,
        "dt_requested": dt,
        "dt_actual": res["dt"],
        "seed": seed,
        "status": res["status"],
        "area_fraction": m["area_fraction"],
        "mean_V": m["mean_V"],
        "perimeter_density": m["perimeter_density"],
        "final_dv_dt_l2": res["final_dv_dt_l2"],
    }


def _run_fixed_dt_task(args: Tuple[str, int, int]) -> Dict[str, Any]:
    regime, N, seed = args
    spec = REGIMES[regime]
    cfg = SimulationConfig(
        experiment_id=f"CTRL_FIXEDDT_{regime}_N{N}_dt025_s{seed}",
        regime=regime,
        F=spec["F"],
        k=spec["k"],
        N=N,
        dt=0.25,
        T_final=2000.0,
        diag_interval=200.0,
        seed=seed,
    )
    res = run_simulation(cfg, return_fields=True)
    m, _, _, _, _ = extract_all_metrics(res["V"], L=2.5, threshold=0.15)
    return {
        "regime": regime,
        "N": N,
        "dt": res["dt"],
        "seed": seed,
        "status": res["status"],
        "area_fraction": m["area_fraction"],
        "mean_V": m["mean_V"],
        "characteristic_wavelength": m["characteristic_wavelength"],
        "perimeter_density": m["perimeter_density"],
        "euler_density": m["euler_density"],
        "fourfold_anisotropy_A4": m["fourfold_anisotropy_A4"],
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run GrayScott-Bench mechanistic and long-horizon control experiments.")
    parser.add_argument("--phase", choices=("1", "2", "all"), default="all")
    args = parser.parse_args()

    CONTROLS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    workers = min(3, max(1, os.cpu_count() or 2))
    print(f"Executing remediation control suite (phase={args.phase}) with {workers} workers...", flush=True)

    payload: Dict[str, Any] = {}
    if OUTPUT_JSON.exists() and args.phase == "2":
        payload = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))

    if args.phase in ("1", "all"):
        stencil_tasks: List[Tuple[int, str, int, bool]] = [
            (N, st, s, s == 101)
            for N in (128, 256)
            for st in ("5pt", "9pt_isotropic")
            for s in (101, 202, 303, 404, 505)
        ]
        integ_tasks: List[Tuple[str, float, int]] = [
            (integ, dt, s)
            for dt in (4.057, 4.0541)
            for integ in ("euler", "rk2", "rk4")
            for s in (101, 202, 303, 404, 505)
        ]
        long_tasks_fast: List[Tuple[str, int, float, int, bool]] = []
        for reg in ("spots", "labyrinth", "coral"):
            for s in (101, 202, 303):
                long_tasks_fast.append((reg, 128, 1.0, s, s == 101))
                long_tasks_fast.append((reg, 256, 0.5, s, s == 101))

        fixed_dt_tasks: List[Tuple[str, int, int]] = [
            (reg, N, s)
            for reg in ("spots", "labyrinth", "coral")
            for N in (128, 256, 512)
            for s in (101, 202, 303)
        ]

        with ProcessPoolExecutor(max_workers=workers) as ex:
            st_res = list(ex.map(_run_stencil_task, stencil_tasks))
            print(f"  [Control B] 5pt vs 9pt stencil done ({time.perf_counter()-t0:.1f}s)", flush=True)
            int_res = list(ex.map(_run_integrator_task, integ_tasks))
            print(f"  [Control C] Euler/RK2/RK4 done ({time.perf_counter()-t0:.1f}s)", flush=True)
            long_res_fast = list(ex.map(_run_long_horizon_task, long_tasks_fast))
            print(f"  [Control A] T=10,000 N=128,256 done ({time.perf_counter()-t0:.1f}s)", flush=True)
            fdt_res = list(ex.map(_run_fixed_dt_task, fixed_dt_tasks))
            print(f"  [Control D] Fixed dt=0.25 done ({time.perf_counter()-t0:.1f}s)", flush=True)

        stencil_summary: Dict[str, Any] = {}
        for N in (128, 256):
            stencil_summary[f"N{N}"] = {}
            for st in ("5pt", "9pt_isotropic"):
                sub = [r for r in st_res if r["N"] == N and r["stencil"] == st]
                stencil_summary[f"N{N}"][st] = _summarize_group(
                    sub, ["area_fraction", "mean_V", "perimeter_density", "characteristic_wavelength", "fourfold_anisotropy_A4", "abs_fourfold_anisotropy"]
                )

        integ_summary: Dict[str, Any] = {}
        for dt_key, dt_val in (("dt_4.057", 4.057), ("dt_4.0541", 4.0541)):
            integ_summary[dt_key] = {}
            for integ in ("euler", "rk2", "rk4"):
                sub = [r for r in int_res if r["integrator"] == integ and abs(r["dt_requested"] - dt_val) < 1e-6]
                integ_summary[dt_key][integ] = _summarize_group(
                    sub, ["area_fraction", "mean_V", "perimeter_density", "final_dv_dt_l2"]
                )

        fixed_dt_summary: Dict[str, Any] = {}
        for reg in ("spots", "labyrinth", "coral"):
            fixed_dt_summary[reg] = {}
            for N in (128, 256, 512):
                sub = [r for r in fdt_res if r["regime"] == reg and r["N"] == N]
                fixed_dt_summary[reg][f"N{N}"] = _summarize_group(
                    sub, ["area_fraction", "mean_V", "characteristic_wavelength", "perimeter_density", "euler_density"]
                )

        payload["control_A_long_horizon_T10000"] = {"runs": long_res_fast, "summary": {}}
        payload["control_B_stencil_5pt_vs_9pt_coral"] = {"summary": stencil_summary, "runs": st_res}
        payload["control_C_integrator_euler_rk2_rk4_coral_N128"] = {"summary": integ_summary, "runs": int_res}
        payload["control_D_fixed_dt_025_spatial_refinement"] = {"summary": fixed_dt_summary, "runs": fdt_res}

    if args.phase in ("2", "all"):
        long_tasks_n512: List[Tuple[str, int, float, int, bool]] = [
            (reg, 512, 0.2533, 101, True) for reg in ("spots", "labyrinth", "coral")
        ]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            long_res_n512 = list(ex.map(_run_long_horizon_task, long_tasks_n512))
        print(f"  [Control A] T=10,000 N=512 done ({time.perf_counter()-t0:.1f}s)", flush=True)
        existing_runs = [
            r for r in payload.get("control_A_long_horizon_T10000", {}).get("runs", [])
            if r["N"] != 512
        ]
        payload["control_A_long_horizon_T10000"] = {
            "runs": existing_runs + long_res_n512,
            "summary": {},
        }

    # Recompute Control A summary from whatever runs are present
    long_res = payload["control_A_long_horizon_T10000"]["runs"]
    long_summary: Dict[str, Any] = {}
    for reg in ("spots", "labyrinth", "coral"):
        long_summary[reg] = {}
        for N in (128, 256, 512):
            sub = [r for r in long_res if r["regime"] == reg and r["N"] == N]
            if not sub:
                continue
            long_summary[reg][f"N{N}"] = {
                "n_seeds": len(sub),
                "T2000": _summarize_group([r["T2000"] for r in sub], ["mean_V", "area_fraction", "characteristic_wavelength", "perimeter_density", "euler_density"]),
                "T10000": _summarize_group([r["T10000"] for r in sub], ["mean_V", "area_fraction", "characteristic_wavelength", "perimeter_density", "euler_density"]),
                "growth_ratio_area_mean": float(np.mean([r["growth_ratio_area_10k_over_2k"] for r in sub])),
                "growth_ratio_meanV_mean": float(np.mean([r["growth_ratio_meanV_10k_over_2k"] for r in sub])),
            }
        if "N128" in long_summary[reg] and "N256" in long_summary[reg]:
            v128 = long_summary[reg]["N128"]["T10000"]["mean_V_mean"]
            v256 = long_summary[reg]["N256"]["T10000"]["mean_V_mean"]
            long_summary[reg]["T10000_meanV_rel_diff_N128_vs_N256_pct"] = 100.0 * abs(v128 - v256) / max(v256, 1e-12)
        if "N256" in long_summary[reg] and "N512" in long_summary[reg]:
            v256 = long_summary[reg]["N256"]["T10000"]["mean_V_mean"]
            v512 = long_summary[reg]["N512"]["T10000"]["mean_V_mean"]
            long_summary[reg]["T10000_meanV_rel_diff_N256_vs_N512_pct"] = 100.0 * abs(v256 - v512) / max(v512, 1e-12)
    payload["control_A_long_horizon_T10000"]["summary"] = long_summary
    payload["generated_utc"] = datetime.now(timezone.utc).isoformat()
    payload["wall_time_s"] = round(time.perf_counter() - t0, 2)

    OUTPUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Control suite phase={args.phase} completed in {payload['wall_time_s']:.1f}s -> {OUTPUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
