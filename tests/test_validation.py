"""Executable unittest suite for Gray-Scott numerical validation."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

SOURCE_DIR = Path(__file__).resolve().parent.parent / "source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import validation  # noqa: E402


class TestGrayScottNumericalValidation(unittest.TestCase):
    """Automated unit and numerical verification tests for the Gray-Scott solver."""

    def test_01_cfl_stability_and_no_silent_clipping(self) -> None:
        res = validation.test_cfl_stability_sweep()
        self.assertTrue(res["stable_regime_clean"], f"Stable CFL runs failed: {res}")
        self.assertTrue(
            res["unstable_regime_detected_without_clipping"],
            f"Unstable CFL runs were not explicitly flagged: {res}",
        )
        self.assertTrue(res["passed"])

    def test_02_temporal_convergence_orders(self) -> None:
        res = validation.test_temporal_convergence()
        self.assertTrue(
            res["passed"],
            f"Unexpected convergence order: Euler={res['euler_order_mean']:.3f}, "
            f"RK2={res['rk2_order_mean']:.3f}",
        )

    def test_03_spatial_laplacian_second_order_and_stencils(self) -> None:
        res = validation.test_spatial_operator_and_stencils()
        self.assertTrue(res["passed"], f"Spatial stencil check failed: {res}")

    def test_04_boundary_conditions_and_mass_conservation(self) -> None:
        res = validation.test_boundary_conditions_and_conservation()
        self.assertLess(res["periodic_relative_mass_drift"], 1e-12)
        self.assertLess(res["neumann_relative_mass_drift"], 1e-12)
        self.assertGreaterEqual(res["dirichlet_edge_initial_V"], 0.20)
        self.assertLess(res["dirichlet_edge_mean_V"], 0.05)
        self.assertTrue(res["passed"])

    def test_05_production_regime_boundedness(self) -> None:
        res = validation.test_boundedness_production_regimes()
        self.assertTrue(res["passed"], f"Boundedness check failed: {res}")

    def test_06_seed_and_restart_reproducibility(self) -> None:
        res = validation.test_reproducibility_seed_and_restart()
        self.assertEqual(res["same_seed_max_abs_diff"], 0.0)
        self.assertGreater(res["different_seed_v_rmse"], 0.01)
        self.assertLess(res["restart_max_abs_diff"], 1e-14)
        self.assertLess(res["npz_float32_restart_v_rmse"], 1e-5)
        self.assertTrue(res["passed"])

    def test_07_parameter_and_steady_state_consistency(self) -> None:
        res = validation.test_parameter_and_analytical_consistency()
        self.assertTrue(res["passed"], f"Parameter/steady-state check failed: {res}")

    def test_08_digital_topology_and_cauchy_crofton_perimeter(self) -> None:
        res = validation.test_digital_topology_and_perimeter()
        self.assertTrue(res["passed"], f"Digital topology/perimeter check failed: {res}")
        self.assertLess(res["disk_perimeter_relative_error"], 0.015)


if __name__ == "__main__":
    unittest.main(verbosity=2)
