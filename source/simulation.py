"""Executable numerical solver for the 2D Gray-Scott reaction-diffusion system.

Features:
- Fixed physical domain Omega = [0, L]^2 with resolution-independent physical seeding.
- Supports Forward Euler ('euler'), Heun RK2 ('rk2'), and classical RK4 ('rk4').
- Supports periodic, Neumann (zero-flux), and Dirichlet boundary conditions.
- Strictly avoids silent concentration clipping; detects and records NaN/Inf,
  negative concentrations, and numerical blow-up explicitly.
- Saves compressed raw snapshots (.npz) with full time-series diagnostics and
  machine-readable JSON metadata.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from model import (
    GrayScottParams,
    SUPPORTED_BOUNDARIES,
    SUPPORTED_STENCILS,
    compute_rhs,
    von_neumann_dt_max,
)

SUPPORTED_INTEGRATORS = ("euler", "rk2", "rk4")
BLOWUP_THRESHOLD = 10.0


@dataclass(frozen=True)
class SimulationConfig:
    """Complete reproducible configuration for a single Gray-Scott run."""

    experiment_id: str
    regime: str
    F: float
    k: float
    Du: float = 2.0e-5
    Dv: float = 1.0e-5
    L: float = 2.5
    N: int = 256
    cfl_label: str = "medium"
    cfl_fraction: float = 0.50
    dt: Optional[float] = None
    T_final: float = 4000.0
    integrator: str = "euler"
    stencil: str = "5pt"
    boundary_condition: str = "periodic"
    seed: int = 101
    init_protocol: str = "physical_multi_patch_v1"
    diag_interval: float = 200.0
    model_id: str = "gray_scott_2d_v1"

    def resolved_dx(self) -> float:
        return self.L / self.N

    def resolved_dt_max(self) -> float:
        return von_neumann_dt_max(self.resolved_dx(), self.Du, self.Dv, stencil=self.stencil)

    def resolved_dt(self) -> float:
        if self.dt is not None:
            return float(self.dt)
        return float(self.cfl_fraction * self.resolved_dt_max())

    def to_params(self) -> GrayScottParams:
        params = GrayScottParams(
            Du=self.Du,
            Dv=self.Dv,
            F=self.F,
            k=self.k,
            L=self.L,
            regime=self.regime,
        )
        params.validate()
        return params


def _upsample_nearest_periodic(coarse: np.ndarray, N: int) -> np.ndarray:
    """Map a coarse M x M field onto an N x N grid consistently in physical space."""
    M = coarse.shape[0]
    if M == N:
        return coarse.copy()
    idx = (np.arange(N) * M) // N
    return coarse[np.ix_(idx, idx)].copy()


def initialize_fields(
    N: int,
    L: float,
    seed: int,
    init_protocol: str = "physical_multi_patch_v1",
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate resolution-independent initial fields (U0, V0) on [0, L]^2.

    The perturbation geometry is defined strictly in physical coordinates so
    that grids of size N in {128, 256, 512} represent the same physical initial
    condition. A deterministic RNG seeded by `seed` places 16 circular patches
    of physical radius r0 = 0.08 across [0, L]^2 with periodic distance wrapping
    and adds low-amplitude physical-scale noise (sigma = 0.01) sampled on a
    fixed 128 x 128 master grid.
    """
    rng = np.random.default_rng(seed)
    U = np.ones((N, N), dtype=np.float64)
    V = np.zeros((N, N), dtype=np.float64)

    # Physical coordinates of cell centers in [0, L)
    coords = (np.arange(N, dtype=np.float64) + 0.5) * (L / N)
    X, Y = np.meshgrid(coords, coords, indexing="ij")

    if init_protocol == "physical_multi_patch_v1":
        n_patches = 16
        radius = 0.08
        centers_x = rng.uniform(0.0, L, size=n_patches)
        centers_y = rng.uniform(0.0, L, size=n_patches)

        mask = np.zeros((N, N), dtype=bool)
        r2 = radius * radius
        for cx, cy in zip(centers_x, centers_y):
            dx_p = np.abs(X - cx)
            dx_p = np.minimum(dx_p, L - dx_p)
            dy_p = np.abs(Y - cy)
            dy_p = np.minimum(dy_p, L - dy_p)
            mask |= (dx_p * dx_p + dy_p * dy_p) <= r2

        U[mask] = 0.50
        V[mask] = 0.25

        # Master-grid noise (128x128) mapped onto N x N so spectral energy is resolution-invariant
        master_noise_u = rng.normal(0.0, 0.01, size=(128, 128))
        master_noise_v = rng.normal(0.0, 0.01, size=(128, 128))
        noise_u = _upsample_nearest_periodic(master_noise_u, N)
        noise_v = _upsample_nearest_periodic(master_noise_v, N)
        U = np.clip(U + noise_u, 0.0, 1.0)
        V = np.clip(V + noise_v, 0.0, 1.0)
        return U, V

    if init_protocol == "center_square_deterministic":
        # Deterministic control protocol (zero noise, central physical square)
        half_w = 0.125
        center = 0.5 * L
        mask = (np.abs(X - center) <= half_w) & (np.abs(Y - center) <= half_w)
        U[mask] = 0.50
        V[mask] = 0.25
        return U, V

    raise ValueError(f"Unsupported init_protocol '{init_protocol}'.")


def _step_euler(
    U: np.ndarray,
    V: np.ndarray,
    dt: float,
    params: GrayScottParams,
    dx: float,
    stencil: str,
    bc: str,
    work: Dict[str, np.ndarray],
) -> None:
    dU, dV = compute_rhs(
        U, V, params, dx, stencil, bc,
        work["pad_U"], work["pad_V"], work["lap_U"], work["lap_V"],
        work["dU"], work["dV"], work["tmp1"], work["tmp2"],
    )
    dU *= dt
    U += dU
    dV *= dt
    V += dV


def _step_rk2(
    U: np.ndarray,
    V: np.ndarray,
    dt: float,
    params: GrayScottParams,
    dx: float,
    stencil: str,
    bc: str,
    work: Dict[str, np.ndarray],
) -> None:
    # Heun's explicit 2nd-order Runge-Kutta
    k1u, k1v = compute_rhs(
        U, V, params, dx, stencil, bc,
        work["pad_U"], work["pad_V"], work["lap_U"], work["lap_V"],
        work["k1u"], work["k1v"], work["tmp1"], work["tmp2"],
    )
    np.multiply(k1u, dt, out=work["tmp_U"])
    work["tmp_U"] += U
    np.multiply(k1v, dt, out=work["tmp_V"])
    work["tmp_V"] += V
    k2u, k2v = compute_rhs(
        work["tmp_U"], work["tmp_V"], params, dx, stencil, bc,
        work["pad_U"], work["pad_V"], work["lap_U"], work["lap_V"],
        work["k2u"], work["k2v"], work["tmp1"], work["tmp2"],
    )
    U += (0.5 * dt) * (k1u + k2u)
    V += (0.5 * dt) * (k1v + k2v)


def _step_rk4(
    U: np.ndarray,
    V: np.ndarray,
    dt: float,
    params: GrayScottParams,
    dx: float,
    stencil: str,
    bc: str,
    work: Dict[str, np.ndarray],
) -> None:
    # Classical 4th-order Runge-Kutta
    k1u, k1v = compute_rhs(
        U, V, params, dx, stencil, bc,
        work["pad_U"], work["pad_V"], work["lap_U"], work["lap_V"],
        work["k1u"], work["k1v"], work["tmp1"], work["tmp2"],
    )
    np.add(U, 0.5 * dt * k1u, out=work["tmp_U"])
    np.add(V, 0.5 * dt * k1v, out=work["tmp_V"])
    k2u, k2v = compute_rhs(
        work["tmp_U"], work["tmp_V"], params, dx, stencil, bc,
        work["pad_U"], work["pad_V"], work["lap_U"], work["lap_V"],
        work["k2u"], work["k2v"], work["tmp1"], work["tmp2"],
    )
    np.add(U, 0.5 * dt * k2u, out=work["tmp_U"])
    np.add(V, 0.5 * dt * k2v, out=work["tmp_V"])
    k3u, k3v = compute_rhs(
        work["tmp_U"], work["tmp_V"], params, dx, stencil, bc,
        work["pad_U"], work["pad_V"], work["lap_U"], work["lap_V"],
        work["k3u"], work["k3v"], work["tmp1"], work["tmp2"],
    )
    np.add(U, dt * k3u, out=work["tmp_U"])
    np.add(V, dt * k3v, out=work["tmp_V"])
    k4u, k4v = compute_rhs(
        work["tmp_U"], work["tmp_V"], params, dx, stencil, bc,
        work["pad_U"], work["pad_V"], work["lap_U"], work["lap_V"],
        work["k4u"], work["k4v"], work["tmp1"], work["tmp2"],
    )
    U += (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
    V += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)


def _allocate_workspace(N: int, integrator: str) -> Dict[str, np.ndarray]:
    work: Dict[str, np.ndarray] = {
        "pad_U": np.empty((N + 2, N + 2), dtype=np.float64),
        "pad_V": np.empty((N + 2, N + 2), dtype=np.float64),
        "lap_U": np.empty((N, N), dtype=np.float64),
        "lap_V": np.empty((N, N), dtype=np.float64),
        "dU": np.empty((N, N), dtype=np.float64),
        "dV": np.empty((N, N), dtype=np.float64),
        "tmp1": np.empty((N, N), dtype=np.float64),
        "tmp2": np.empty((N, N), dtype=np.float64),
    }
    if integrator in ("rk2", "rk4"):
        for key in ("tmp_U", "tmp_V", "k1u", "k1v", "k2u", "k2v"):
            work[key] = np.empty((N, N), dtype=np.float64)
    if integrator == "rk4":
        for key in ("k3u", "k3v", "k4u", "k4v"):
            work[key] = np.empty((N, N), dtype=np.float64)
    return work


def run_simulation(
    config: SimulationConfig,
    save_path: Optional[Path] = None,
    initial_state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    return_fields: bool = False,
) -> Dict[str, Any]:
    """Execute a Gray-Scott simulation and optionally save raw .npz outputs.

    Returns a dictionary of execution metadata, numerical health indicators,
    and summary diagnostics suitable for CSV logging.
    """
    if config.integrator not in SUPPORTED_INTEGRATORS:
        raise ValueError(f"Unsupported integrator '{config.integrator}'.")
    if config.stencil not in SUPPORTED_STENCILS:
        raise ValueError(f"Unsupported stencil '{config.stencil}'.")
    if config.boundary_condition not in SUPPORTED_BOUNDARIES:
        raise ValueError(f"Unsupported boundary_condition '{config.boundary_condition}'.")

    params = config.to_params()
    N = int(config.N)
    dx = config.resolved_dx()
    dt_max = config.resolved_dt_max()
    dt_nominal = config.resolved_dt()
    n_steps = max(1, int(round(config.T_final / dt_nominal)))
    dt = config.T_final / n_steps  # Exact hit of T_final
    cfl_actual = dt / dt_max

    if initial_state is not None:
        U = initial_state[0].astype(np.float64, copy=True)
        V = initial_state[1].astype(np.float64, copy=True)
    else:
        U, V = initialize_fields(N, config.L, config.seed, config.init_protocol)

    work = _allocate_workspace(N, config.integrator)
    stepper = {"euler": _step_euler, "rk2": _step_rk2, "rk4": _step_rk4}[config.integrator]

    diag_every = max(1, int(round(config.diag_interval / dt)))
    times = [0.0]
    mean_U_hist = [float(np.mean(U))]
    mean_V_hist = [float(np.mean(V))]
    std_V_hist = [float(np.std(V))]
    area_frac_hist = [float(np.mean(V > 0.15))]
    dv_dt_l2_hist = [0.0]

    prev_V_diag = V.copy()
    prev_t_diag = 0.0

    # Health tracking without silent clipping
    nan_detected = False
    inf_detected = False
    blowup_detected = False
    neg_u_detected = False
    neg_v_detected = False
    min_U_seen = float(np.min(U))
    max_U_seen = float(np.max(U))
    min_V_seen = float(np.min(V))
    max_V_seen = float(np.max(V))

    status = "completed"
    steps_completed = 0
    t_start = time.perf_counter()

    # Check stability every check_every steps to keep overhead negligible
    check_every = min(diag_every, max(10, n_steps // 100))

    for step in range(1, n_steps + 1):
        stepper(U, V, dt, params, dx, config.stencil, config.boundary_condition, work)
        steps_completed = step

        need_diag = (step % diag_every == 0) or (step == n_steps)
        need_check = need_diag or (step % check_every == 0)

        if need_check:
            u_min = float(np.min(U))
            u_max = float(np.max(U))
            v_min = float(np.min(V))
            v_max = float(np.max(V))

            if math.isnan(u_min) or math.isnan(u_max) or math.isnan(v_min) or math.isnan(v_max):
                nan_detected = True
                status = "unstable_nan"
                break
            if math.isinf(u_min) or math.isinf(u_max) or math.isinf(v_min) or math.isinf(v_max):
                inf_detected = True
                status = "unstable_inf"
                break
            if u_min < min_U_seen:
                min_U_seen = u_min
            if u_max > max_U_seen:
                max_U_seen = u_max
            if v_min < min_V_seen:
                min_V_seen = v_min
            if v_max > max_V_seen:
                max_V_seen = v_max
            if u_min < -1e-12:
                neg_u_detected = True
            if v_min < -1e-12:
                neg_v_detected = True
            if max(abs(u_min), abs(u_max), abs(v_min), abs(v_max)) > BLOWUP_THRESHOLD:
                blowup_detected = True
                status = "unstable_blowup"
                break

        if need_diag:
            t_now = step * dt
            dt_span = max(t_now - prev_t_diag, 1e-12)
            dv_l2 = float(np.sqrt(np.mean((V - prev_V_diag) ** 2)) / dt_span)
            times.append(t_now)
            mean_U_hist.append(float(np.mean(U)))
            mean_V_hist.append(float(np.mean(V)))
            std_V_hist.append(float(np.std(V)))
            area_frac_hist.append(float(np.mean(V > 0.15)))
            dv_dt_l2_hist.append(dv_l2)
            prev_V_diag = V.copy()
            prev_t_diag = t_now

    wall_time_s = time.perf_counter() - t_start
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    record: Dict[str, Any] = {
        "experiment_id": config.experiment_id,
        "model_id": config.model_id,
        "regime": config.regime,
        "F": config.F,
        "k": config.k,
        "Du": config.Du,
        "Dv": config.Dv,
        "L": config.L,
        "N": N,
        "dx": dx,
        "integrator": config.integrator,
        "stencil": config.stencil,
        "dt": dt,
        "dt_max_euler": dt_max,
        "cfl_label": config.cfl_label,
        "cfl_fraction": cfl_actual,
        "T_final": config.T_final,
        "n_steps": n_steps,
        "steps_completed": steps_completed,
        "boundary_condition": config.boundary_condition,
        "seed": config.seed,
        "init_protocol": config.init_protocol,
        "status": status,
        "nan_detected": nan_detected,
        "inf_detected": inf_detected,
        "blowup_detected": blowup_detected,
        "neg_u_detected": neg_u_detected,
        "neg_v_detected": neg_v_detected,
        "min_U": min_U_seen,
        "max_U": max_U_seen,
        "min_V": min_V_seen,
        "max_V": max_V_seen,
        "final_mean_U": mean_U_hist[-1],
        "final_mean_V": mean_V_hist[-1],
        "final_std_V": std_V_hist[-1],
        "final_area_frac_V": area_frac_hist[-1],
        "final_dv_dt_l2": dv_dt_l2_hist[-1],
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "timestamp_utc": timestamp_utc,
        "wall_time_s": round(wall_time_s, 4),
        "raw_data_path": str(save_path) if save_path is not None else "",
    }

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_path,
            U=U.astype(np.float32),
            V=V.astype(np.float32),
            times=np.asarray(times, dtype=np.float64),
            mean_U=np.asarray(mean_U_hist, dtype=np.float64),
            mean_V=np.asarray(mean_V_hist, dtype=np.float64),
            std_V=np.asarray(std_V_hist, dtype=np.float64),
            area_frac_V=np.asarray(area_frac_hist, dtype=np.float64),
            dv_dt_l2=np.asarray(dv_dt_l2_hist, dtype=np.float64),
            metadata_json=np.asarray(json.dumps(record)),
        )

    if return_fields:
        record["U"] = U
        record["V"] = V
        record["times"] = np.asarray(times, dtype=np.float64)
        record["mean_V_hist"] = np.asarray(mean_V_hist, dtype=np.float64)
        record["dv_dt_l2_hist"] = np.asarray(dv_dt_l2_hist, dtype=np.float64)

    return record
