"""Independent numerical validation and reproducibility suite.

Evaluates `model.py` and `simulation.py` across:
  1. Explicit CFL stability sweep (detecting blow-up/NaN/negatives without clipping)
  2. Temporal integration convergence order (Euler vs. RK2 vs. RK4)
  3. Spatial Laplacian accuracy (5pt vs. 9pt_isotropic, O(h^2) convergence) & PDE stencil comparison
  4. Boundary condition correctness & discrete mass conservation (periodic, neumann, dirichlet)
  5. Positivity and boundedness across all 3 production regimes without silent clipping
  6. Bit-exact random seed reproducibility & restart/continuation reproducibility
  7. Analytical steady-state and parameter validation consistency

Writes JSON report to `TURING_LAB_RESEARCH/data/processed/validation_results.json`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from configuration import REGIMES
from model import (
    GrayScottParams,
    apply_boundary_padding,
    compute_laplacian,
    homogeneous_steady_states,
    von_neumann_dt_max,
)
from simulation import SimulationConfig, initialize_fields, run_simulation

RESEARCH_ROOT = THIS_DIR.parent
OUTPUT_JSON = RESEARCH_ROOT / "data" / "processed" / "validation_results.json"


def test_cfl_stability_sweep() -> Dict[str, Any]:
    """Sweep CFL fractions from 0.20 (stable) to 1.25 (unstable) at N=128 without clipping."""
    alphas = [0.20, 0.50, 0.85, 0.95, 1.05, 1.25]
    rows: List[Dict[str, Any]] = []
    for alpha in alphas:
        cfg = SimulationConfig(
            experiment_id=f"VAL_CFL_{int(round(alpha * 100))}",
            regime="spots",
            F=0.030,
            k=0.062,
            N=128,
            cfl_label=f"alpha_{alpha:.2f}",
            cfl_fraction=alpha,
            T_final=300.0,
            integrator="euler",
            stencil="5pt",
            seed=101,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            res = run_simulation(cfg, save_path=None, return_fields=False)
        rows.append(
            {
                "cfl_fraction": alpha,
                "dt": res["dt"],
                "status": res["status"],
                "steps_completed": res["steps_completed"],
                "n_steps": res["n_steps"],
                "nan_detected": res["nan_detected"],
                "inf_detected": res["inf_detected"],
                "blowup_detected": res["blowup_detected"],
                "neg_u_detected": res["neg_u_detected"],
                "neg_v_detected": res["neg_v_detected"],
                "min_U": res["min_U"],
                "max_U": res["max_U"],
                "min_V": res["min_V"],
                "max_V": res["max_V"],
            }
        )
    stable_ok = all(
        r["status"] == "completed" and not r["nan_detected"] and not r["blowup_detected"]
        for r in rows
        if r["cfl_fraction"] <= 0.95
    )
    unstable_caught = all(
        r["status"] != "completed" or r["blowup_detected"] or r["nan_detected"] or r["neg_v_detected"]
        for r in rows
        if r["cfl_fraction"] >= 1.05
    )
    return {
        "passed": bool(stable_ok and unstable_caught),
        "N": 128,
        "stable_regime_clean": bool(stable_ok),
        "unstable_regime_detected_without_clipping": bool(unstable_caught),
        "sweep": rows,
    }


def test_temporal_convergence() -> Dict[str, Any]:
    """Measure empirical temporal convergence order for Euler (O(dt)) and RK2 (O(dt^2)) vs RK4 reference."""
    N = 64
    T = 20.0
    ref_cfg = SimulationConfig(
        experiment_id="VAL_TIME_REF",
        regime="spots",
        F=0.030,
        k=0.062,
        N=N,
        dt=0.05,
        T_final=T,
        integrator="rk4",
        stencil="5pt",
        init_protocol="center_square_deterministic",
        seed=101,
    )
    ref = run_simulation(ref_cfg, return_fields=True)
    V_ref = ref["V"]

    dts = [2.0, 1.0, 0.5, 0.25]
    euler_errs: List[float] = []
    rk2_errs: List[float] = []
    for dt in dts:
        for integ, bucket in (("euler", euler_errs), ("rk2", rk2_errs)):
            cfg = SimulationConfig(
                experiment_id=f"VAL_TIME_{integ}_{dt}",
                regime="spots",
                F=0.030,
                k=0.062,
                N=N,
                dt=dt,
                T_final=T,
                integrator=integ,
                stencil="5pt",
                init_protocol="center_square_deterministic",
                seed=101,
            )
            res = run_simulation(cfg, return_fields=True)
            l2_err = float(np.sqrt(np.mean((res["V"] - V_ref) ** 2)))
            bucket.append(l2_err)

    euler_orders = [math.log2(euler_errs[i] / euler_errs[i + 1]) for i in range(len(dts) - 1)]
    rk2_orders = [math.log2(rk2_errs[i] / rk2_errs[i + 1]) for i in range(len(dts) - 1)]

    # Euler should converge at ~1.0 (allow [0.85, 1.25]); RK2 at ~2.0 (allow [1.75, 2.35])
    euler_order_mean = float(np.mean(euler_orders))
    rk2_order_mean = float(np.mean(rk2_orders))
    passed = (0.85 <= euler_order_mean <= 1.25) and (1.75 <= rk2_order_mean <= 2.35)
    return {
        "passed": bool(passed),
        "dts": dts,
        "euler_l2_errors": euler_errs,
        "euler_orders": euler_orders,
        "euler_order_mean": euler_order_mean,
        "rk2_l2_errors": rk2_errs,
        "rk2_orders": rk2_orders,
        "rk2_order_mean": rk2_order_mean,
    }


def test_spatial_operator_and_stencils() -> Dict[str, Any]:
    """Verify O(h^2) Laplacian convergence for 5pt and 9pt_isotropic stencils + PDE stencil comparison."""
    L = 2.5
    Ns = [32, 64, 128, 256]
    errors: Dict[str, List[float]] = {"5pt": [], "9pt_isotropic": []}

    for N in Ns:
        dx = L / N
        coords = (np.arange(N, dtype=np.float64) + 0.5) * dx
        X, Y = np.meshgrid(coords, coords, indexing="ij")
        k_mode = 2.0 * math.pi / L
        f = np.sin(k_mode * X) * np.cos(k_mode * Y)
        exact_lap = -2.0 * (k_mode ** 2) * f

        pad = np.empty((N + 2, N + 2), dtype=np.float64)
        out = np.empty((N, N), dtype=np.float64)
        apply_boundary_padding(f, pad, bc="periodic")
        for stencil in ("5pt", "9pt_isotropic"):
            compute_laplacian(pad, 1.0 / (dx * dx), stencil, out)
            l2_err = float(np.sqrt(np.mean((out - exact_lap) ** 2)))
            errors[stencil].append(l2_err)

    orders = {
        s: [math.log2(errors[s][i] / errors[s][i + 1]) for i in range(len(Ns) - 1)]
        for s in ("5pt", "9pt_isotropic")
    }

    # PDE-level comparison between 5pt and 9pt_isotropic at N=128, T=500
    res_5pt = run_simulation(
        SimulationConfig(
            experiment_id="VAL_STENCIL_5PT",
            regime="labyrinth",
            F=0.029,
            k=0.057,
            N=128,
            dt=1.0,
            T_final=500.0,
            stencil="5pt",
            init_protocol="center_square_deterministic",
            seed=101,
        ),
        return_fields=True,
    )
    res_9pt = run_simulation(
        SimulationConfig(
            experiment_id="VAL_STENCIL_9PT",
            regime="labyrinth",
            F=0.029,
            k=0.057,
            N=128,
            dt=1.0,
            T_final=500.0,
            stencil="9pt_isotropic",
            init_protocol="center_square_deterministic",
            seed=101,
        ),
        return_fields=True,
    )
    stencil_pde_l2 = float(np.sqrt(np.mean((res_5pt["V"] - res_9pt["V"]) ** 2)))
    stencil_area_diff = abs(res_5pt["final_area_frac_V"] - res_9pt["final_area_frac_V"])

    passed = (
        all(1.90 <= o <= 2.10 for o in orders["5pt"])
        and all(1.90 <= o <= 2.10 for o in orders["9pt_isotropic"])
        and res_5pt["status"] == "completed"
        and res_9pt["status"] == "completed"
    )
    return {
        "passed": bool(passed),
        "Ns": Ns,
        "laplacian_l2_errors": errors,
        "laplacian_orders": orders,
        "pde_5pt_vs_9pt_l2_diff": stencil_pde_l2,
        "pde_5pt_vs_9pt_area_diff": stencil_area_diff,
    }


def test_boundary_conditions_and_conservation() -> Dict[str, Any]:
    """Verify pure-diffusion mass conservation for periodic & Neumann BCs and Dirichlet relaxation."""
    N = 64
    L = 2.5
    dx = L / N
    D = 2.0e-5
    dt = 0.25 * von_neumann_dt_max(dx, D, D, stencil="5pt")
    rng = np.random.default_rng(777)
    base = rng.uniform(0.1, 0.9, size=(N, N))

    mass_drifts: Dict[str, float] = {}
    for bc in ("periodic", "neumann"):
        C = base.copy()
        pad = np.empty((N + 2, N + 2), dtype=np.float64)
        lap = np.empty((N, N), dtype=np.float64)
        m0 = float(np.sum(C))
        for _ in range(100):
            apply_boundary_padding(C, pad, bc=bc)
            compute_laplacian(pad, 1.0 / (dx * dx), "5pt", lap)
            C += dt * D * lap
        m1 = float(np.sum(C))
        mass_drifts[bc] = abs(m1 - m0) / max(abs(m0), 1e-12)

    # Dirichlet BC with reservoir U=1, V=0: initialize non-zero V touching the boundary
    # so the boundary condition actively relaxes edge concentrations toward 0.
    U_dir0 = np.full((64, 64), 0.50, dtype=np.float64)
    V_dir0 = np.full((64, 64), 0.25, dtype=np.float64)
    edge_V_initial = float(
        np.mean(
            np.concatenate([V_dir0[0, :], V_dir0[-1, :], V_dir0[:, 0], V_dir0[:, -1]])
        )
    )
    dir_res = run_simulation(
        SimulationConfig(
            experiment_id="VAL_BC_DIRICHLET",
            regime="spots",
            F=0.030,
            k=0.062,
            N=64,
            cfl_fraction=0.40,
            T_final=200.0,
            boundary_condition="dirichlet",
            init_protocol="center_square_deterministic",
            seed=101,
        ),
        initial_state=(U_dir0, V_dir0),
        return_fields=True,
    )
    edge_V_mean = float(
        np.mean(
            np.concatenate([
                dir_res["V"][0, :],
                dir_res["V"][-1, :],
                dir_res["V"][:, 0],
                dir_res["V"][:, -1],
            ])
        )
    )
    passed = (
        mass_drifts["periodic"] < 1e-12
        and mass_drifts["neumann"] < 1e-12
        and dir_res["status"] == "completed"
        and edge_V_initial >= 0.20
        and edge_V_mean < 0.05
        and edge_V_mean < 0.2 * edge_V_initial
    )
    return {
        "passed": bool(passed),
        "periodic_relative_mass_drift": mass_drifts["periodic"],
        "neumann_relative_mass_drift": mass_drifts["neumann"],
        "dirichlet_status": dir_res["status"],
        "dirichlet_edge_initial_V": edge_V_initial,
        "dirichlet_edge_mean_V": edge_V_mean,
    }


def test_boundedness_production_regimes() -> Dict[str, Any]:
    """Verify all 3 production regimes remain bounded in [0, 1] without clipping at N=128."""
    details: Dict[str, Any] = {}
    all_ok = True
    for name, spec in REGIMES.items():
        cfg = SimulationConfig(
            experiment_id=f"VAL_BOUND_{name}",
            regime=name,
            F=spec["F"],
            k=spec["k"],
            N=128,
            cfl_fraction=0.50,
            T_final=1000.0,
            seed=101,
        )
        res = run_simulation(cfg, return_fields=False)
        ok = (
            res["status"] == "completed"
            and not res["nan_detected"]
            and not res["inf_detected"]
            and not res["neg_u_detected"]
            and not res["neg_v_detected"]
            and res["max_U"] <= 1.0001
            and res["max_V"] <= 1.0001
        )
        all_ok = all_ok and ok
        details[name] = {
            "status": res["status"],
            "min_U": res["min_U"],
            "max_U": res["max_U"],
            "min_V": res["min_V"],
            "max_V": res["max_V"],
            "neg_u": res["neg_u_detected"],
            "neg_v": res["neg_v_detected"],
            "ok": ok,
        }
    return {"passed": bool(all_ok), "regimes": details}


def test_reproducibility_seed_and_restart() -> Dict[str, Any]:
    """Verify bit-exact seed determinism, inter-seed divergence, in-memory float64 restart, and .npz float32 restart drift."""
    import tempfile

    cfg_a = SimulationConfig(
        experiment_id="VAL_REPRO_A",
        regime="labyrinth",
        F=0.029,
        k=0.057,
        N=64,
        dt=1.0,
        T_final=200.0,
        seed=101,
    )
    cfg_b = SimulationConfig(
        experiment_id="VAL_REPRO_B",
        regime="labyrinth",
        F=0.029,
        k=0.057,
        N=64,
        dt=1.0,
        T_final=200.0,
        seed=101,
    )
    cfg_diff = SimulationConfig(
        experiment_id="VAL_REPRO_DIFF",
        regime="labyrinth",
        F=0.029,
        k=0.057,
        N=64,
        dt=1.0,
        T_final=200.0,
        seed=202,
    )
    res_a = run_simulation(cfg_a, return_fields=True)
    res_b = run_simulation(cfg_b, return_fields=True)
    res_diff = run_simulation(cfg_diff, return_fields=True)

    same_seed_max_diff = float(
        max(np.max(np.abs(res_a["U"] - res_b["U"])), np.max(np.abs(res_a["V"] - res_b["V"])))
    )
    diff_seed_rmse = float(np.sqrt(np.mean((res_a["V"] - res_diff["V"]) ** 2)))

    # In-memory float64 restart: 0 -> 100 then 100 -> 200 vs continuous 0 -> 200
    cfg_half = SimulationConfig(
        experiment_id="VAL_RESTART_1",
        regime="labyrinth",
        F=0.029,
        k=0.057,
        N=64,
        dt=1.0,
        T_final=100.0,
        seed=101,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "ckpt_half.npz"
        res_h1 = run_simulation(cfg_half, save_path=ckpt_path, return_fields=True)
        res_h2 = run_simulation(
            cfg_half,
            initial_state=(res_h1["U"], res_h1["V"]),
            return_fields=True,
        )
        with np.load(ckpt_path, allow_pickle=False) as ckpt:
            U_npz = ckpt["U"].astype(np.float64)
            V_npz = ckpt["V"].astype(np.float64)
        res_h2_npz = run_simulation(
            cfg_half,
            initial_state=(U_npz, V_npz),
            return_fields=True,
        )

    restart_max_diff = float(
        max(
            np.max(np.abs(res_a["U"] - res_h2["U"])),
            np.max(np.abs(res_a["V"] - res_h2["V"])),
        )
    )
    npz_restart_max_diff = float(
        max(
            np.max(np.abs(res_a["U"] - res_h2_npz["U"])),
            np.max(np.abs(res_a["V"] - res_h2_npz["V"])),
        )
    )
    npz_restart_v_rmse = float(np.sqrt(np.mean((res_a["V"] - res_h2_npz["V"]) ** 2)))

    passed = (
        (same_seed_max_diff == 0.0)
        and (diff_seed_rmse > 0.01)
        and (restart_max_diff < 1e-14)
        and (npz_restart_v_rmse < 1e-5)
    )
    return {
        "passed": bool(passed),
        "same_seed_max_abs_diff": same_seed_max_diff,
        "different_seed_v_rmse": diff_seed_rmse,
        "restart_max_abs_diff": restart_max_diff,
        "npz_float32_restart_max_abs_diff": npz_restart_max_diff,
        "npz_float32_restart_v_rmse": npz_restart_v_rmse,
    }


def test_parameter_and_analytical_consistency() -> Dict[str, Any]:
    """Verify invalid parameter rejection and exact homogeneous steady-state root check."""
    rejected_invalid = True
    for bad_kwargs in ({"Du": -1.0}, {"F": 0.0}, {"L": -2.5}):
        try:
            GrayScottParams(**bad_kwargs).validate()
            rejected_invalid = False
        except ValueError:
            pass

    # Check non-trivial steady states satisfy reaction RHS = 0
    F, k = 0.040, 0.055  # F = 0.04 > 4*(0.095)^2 = 0.0361 -> 3 steady states
    states = homogeneous_steady_states(F, k)
    max_residual = 0.0
    for u_s, v_s in states:
        r_u = -u_s * v_s * v_s + F * (1.0 - u_s)
        r_v = u_s * v_s * v_s - (F + k) * v_s
        max_residual = max(max_residual, abs(r_u), abs(r_v))

    passed = rejected_invalid and len(states) == 3 and max_residual < 1e-14
    return {
        "passed": bool(passed),
        "rejected_invalid_params": rejected_invalid,
        "n_steady_states_found": len(states),
        "max_steady_state_residual": max_residual,
    }


def test_digital_topology_and_perimeter() -> Dict[str, Any]:
    """Verify dual-consistent 4-connected periodic Euler formula (chi = b0 - b1) and Cauchy-Crofton perimeter."""
    from morphology import compute_minkowski_and_topology

    cases: List[Dict[str, Any]] = []

    # Case 1: Two diagonally touching pixels (pinch point) -> b0=2, b1=0, chi=2
    grid = np.zeros((16, 16), dtype=np.float64)
    grid[4, 4] = 1.0
    grid[5, 5] = 1.0
    res1 = compute_minkowski_and_topology(grid, L=2.5, threshold=0.5)
    cases.append({
        "case": "diagonal_pinch_2px",
        "expected_b0": 2, "expected_chi": 2,
        "got_b0": int(res1["n_components"]), "got_chi": int(res1["euler_characteristic"]),
        "ok": int(res1["n_components"]) == 2 and int(res1["euler_characteristic"]) == 2,
    })

    # Case 2: Two diagonally touching 3x3 hollow rings -> b0=2 (4-conn), b1=2 holes, chi=0
    grid2 = np.zeros((16, 16), dtype=np.float64)
    grid2[2:5, 2:5] = 1.0
    grid2[3, 3] = 0.0
    grid2[5:8, 5:8] = 1.0
    grid2[6, 6] = 0.0
    res2 = compute_minkowski_and_topology(grid2, L=2.5, threshold=0.5)
    cases.append({
        "case": "two_diagonal_hollow_rings",
        "expected_b0": 2, "expected_chi": 0,
        "got_b0": int(res2["n_components"]), "got_chi": int(res2["euler_characteristic"]),
        "ok": int(res2["n_components"]) == 2 and int(res2["euler_characteristic"]) == 0,
    })

    # Case 3: Periodic torus-wrapping hollow ring crossing seam -> b0=1, b1=1, chi=0
    grid3 = np.zeros((16, 16), dtype=np.float64)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            grid3[di % 16, dj % 16] = 1.0
    res3 = compute_minkowski_and_topology(grid3, L=2.5, threshold=0.5)
    cases.append({
        "case": "periodic_seam_ring",
        "expected_b0": 1, "expected_chi": 0,
        "got_b0": int(res3["n_components"]), "got_chi": int(res3["euler_characteristic"]),
        "ok": int(res3["n_components"]) == 1 and int(res3["euler_characteristic"]) == 0,
    })

    # Case 4: Cauchy-Crofton perimeter accuracy on a disk of radius R=0.5 (L=2.5, N=256)
    N = 256
    L = 2.5
    R = 0.5
    coords = (np.arange(N, dtype=np.float64) + 0.5) * (L / N)
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    disk = (((X - 1.25) ** 2 + (Y - 1.25) ** 2) <= R * R).astype(np.float64)
    res_disk = compute_minkowski_and_topology(disk, L=L, threshold=0.5)
    exact_perim_dens = (2.0 * math.pi * R) / (L * L)
    rel_err = abs(res_disk["perimeter_density"] - exact_perim_dens) / exact_perim_dens

    topo_ok = all(c["ok"] for c in cases)
    perim_ok = rel_err < 0.015
    return {
        "passed": bool(topo_ok and perim_ok),
        "topology_cases": cases,
        "disk_exact_perimeter_density": exact_perim_dens,
        "disk_cauchy_crofton_perimeter_density": res_disk["perimeter_density"],
        "disk_perimeter_relative_error": rel_err,
    }


def run_all_validations(write_json: bool = True) -> Dict[str, Any]:
    """Run the full independent numerical validation suite."""
    tests = {
        "cfl_stability_sweep": test_cfl_stability_sweep(),
        "temporal_convergence": test_temporal_convergence(),
        "spatial_operator_and_stencils": test_spatial_operator_and_stencils(),
        "boundary_conditions_and_conservation": test_boundary_conditions_and_conservation(),
        "boundedness_production_regimes": test_boundedness_production_regimes(),
        "reproducibility_seed_and_restart": test_reproducibility_seed_and_restart(),
        "parameter_and_analytical_consistency": test_parameter_and_analytical_consistency(),
        "digital_topology_and_perimeter": test_digital_topology_and_perimeter(),
    }
    n_passed = sum(1 for t in tests.values() if t["passed"])
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "total_checks": len(tests),
        "passed_checks": n_passed,
        "failed_checks": len(tests) - n_passed,
        "all_passed": n_passed == len(tests),
        "results": tests,
    }
    if write_json:
        OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = run_all_validations(write_json=True)
    print(f"=== Numerical Validation Summary ({report['passed_checks']}/{report['total_checks']} passed) ===")
    for name, res in report["results"].items():
        status = "PASS" if res["passed"] else "FAIL"
        print(f"  [{status}] {name}")
    print(f"Detailed results written to {OUTPUT_JSON}")
    raise SystemExit(0 if report["all_passed"] else 1)
