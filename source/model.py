"""Mathematical specification and spatial operators for the 2D Gray-Scott model.

System of coupled reaction-diffusion PDEs on Omega = [0, L]^2:
    dU/dt = Du * laplacian(U) - U * V^2 + F * (1 - U)
    dV/dt = Dv * laplacian(V) + U * V^2 - (F + k) * V

References:
    Gray, P., & Scott, S. K. (1983, 1984). Chemical Engineering Science.
    Pearson, J. E. (1993). Science, 261(5118), 189-192.
    Patra, M., & Karttunen, M. (2006). Numer. Methods Partial Differ. Eq., 22(4), 936-953.
    LeVeque, R. J. (2007). Finite Difference Methods for ODEs and PDEs. SIAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np


SUPPORTED_STENCILS = ("5pt", "9pt_isotropic")
SUPPORTED_BOUNDARIES = ("periodic", "neumann", "dirichlet")


@dataclass(frozen=True)
class GrayScottParams:
    """Physical and kinetic parameters of the 2D Gray-Scott model."""

    Du: float = 2.0e-5
    Dv: float = 1.0e-5
    F: float = 0.030
    k: float = 0.062
    L: float = 2.5
    regime: str = "spots"

    def validate(self) -> None:
        if self.Du <= 0.0 or self.Dv <= 0.0:
            raise ValueError(f"Diffusion coefficients must be positive: Du={self.Du}, Dv={self.Dv}")
        if self.F <= 0.0 or self.k <= 0.0:
            raise ValueError(f"Kinetic rates must be positive: F={self.F}, k={self.k}")
        if self.L <= 0.0:
            raise ValueError(f"Physical domain length L must be positive: L={self.L}")


def homogeneous_steady_states(F: float, k: float) -> List[Tuple[float, float]]:
    """Compute spatially homogeneous steady states (U*, V*) of the Gray-Scott ODEs.

    The trivial state (1, 0) always exists. Two non-trivial states exist via a
    saddle-node bifurcation when F >= 4 * (F + k)^2.
    """
    states: List[Tuple[float, float]] = [(1.0, 0.0)]
    discriminant = 1.0 - 4.0 * ((F + k) ** 2) / F
    if discriminant >= 0.0:
        root = math.sqrt(discriminant)
        for sign in (-1.0, 1.0):
            u_star = 0.5 * (1.0 + sign * root)
            v_star = (F / (F + k)) * (1.0 - u_star)
            states.append((u_star, v_star))
    return states


def reaction_jacobian(U: float, V: float, F: float, k: float) -> np.ndarray:
    """Return the 2x2 reaction Jacobian J(U, V) at concentration (U, V)."""
    return np.array(
        [
            [-(V * V) - F, -2.0 * U * V],
            [V * V, 2.0 * U * V - (F + k)],
        ],
        dtype=np.float64,
    )


def von_neumann_dt_max(dx: float, Du: float, Dv: float, stencil: str = "5pt") -> float:
    """Exact linear diffusion stability bound dt_max for explicit Forward Euler.

    For 2D diffusion dC/dt = D * L_h(C), Forward Euler requires:
        dt <= 2 / (D_max * lambda_max)
    where lambda_max is the largest magnitude eigenvalue of the discrete
    Laplacian operator -L_h:
      - 5-point stencil:          lambda_max = 8 / dx^2      -> dt_max = dx^2 / (4 * D_max)
      - 9-point isotropic stencil (cardinal 4/6, diagonal 1/6, center -20/6):
                                  lambda_max = 16 / (3*dx^2) -> dt_max = 3 * dx^2 / (8 * D_max)
    """
    if dx <= 0.0:
        raise ValueError(f"Grid spacing dx must be positive: {dx}")
    d_max = max(Du, Dv)
    if stencil == "5pt":
        return (dx * dx) / (4.0 * d_max)
    if stencil == "9pt_isotropic":
        return (3.0 * dx * dx) / (8.0 * d_max)
    raise ValueError(f"Unsupported stencil '{stencil}'. Expected one of {SUPPORTED_STENCILS}.")


def apply_boundary_padding(
    field: np.ndarray,
    pad_buf: np.ndarray,
    bc: str = "periodic",
    dirichlet_val: float = 0.0,
) -> None:
    """Fill interior and 1-cell ghost halo of pad_buf (N+2 x N+2) from field (N x N)."""
    pad_buf[1:-1, 1:-1] = field
    if bc == "periodic":
        pad_buf[0, 1:-1] = field[-1, :]
        pad_buf[-1, 1:-1] = field[0, :]
        pad_buf[1:-1, 0] = field[:, -1]
        pad_buf[1:-1, -1] = field[:, 0]
        pad_buf[0, 0] = field[-1, -1]
        pad_buf[0, -1] = field[-1, 0]
        pad_buf[-1, 0] = field[0, -1]
        pad_buf[-1, -1] = field[0, 0]
    elif bc == "neumann":
        # Zero-flux reflection across domain walls
        pad_buf[0, 1:-1] = field[0, :]
        pad_buf[-1, 1:-1] = field[-1, :]
        pad_buf[1:-1, 0] = field[:, 0]
        pad_buf[1:-1, -1] = field[:, -1]
        pad_buf[0, 0] = field[0, 0]
        pad_buf[0, -1] = field[0, -1]
        pad_buf[-1, 0] = field[-1, 0]
        pad_buf[-1, -1] = field[-1, -1]
    elif bc == "dirichlet":
        pad_buf[0, :] = dirichlet_val
        pad_buf[-1, :] = dirichlet_val
        pad_buf[:, 0] = dirichlet_val
        pad_buf[:, -1] = dirichlet_val
    else:
        raise ValueError(f"Unsupported boundary condition '{bc}'. Expected one of {SUPPORTED_BOUNDARIES}.")


def compute_laplacian(
    pad_buf: np.ndarray,
    inv_dx2: float,
    stencil: str,
    out: np.ndarray,
    tmp: np.ndarray | None = None,
) -> np.ndarray:
    """Compute discrete 2D Laplacian from a padded (N+2 x N+2) array into out (N x N).

    All arithmetic is performed in float64 with zero temporary allocations when
    `tmp` is provided.
    """
    c = pad_buf[1:-1, 1:-1]
    n = pad_buf[:-2, 1:-1]
    s = pad_buf[2:, 1:-1]
    w = pad_buf[1:-1, :-2]
    e = pad_buf[1:-1, 2:]

    if stencil == "5pt":
        np.add(n, s, out=out)
        out += w
        out += e
        if tmp is not None:
            np.multiply(c, 4.0, out=tmp)
            out -= tmp
        else:
            out -= 4.0 * c
        out *= inv_dx2
        return out

    if stencil == "9pt_isotropic":
        nw = pad_buf[:-2, :-2]
        ne = pad_buf[:-2, 2:]
        sw = pad_buf[2:, :-2]
        se = pad_buf[2:, 2:]
        # Weights: cardinal = 4/6, diagonal = 1/6, center = -20/6
        np.add(n, s, out=out)
        out += w
        out += e
        out *= 4.0
        out += nw
        out += ne
        out += sw
        out += se
        if tmp is not None:
            np.multiply(c, 20.0, out=tmp)
            out -= tmp
        else:
            out -= 20.0 * c
        out *= inv_dx2 / 6.0
        return out

    raise ValueError(f"Unsupported stencil '{stencil}'. Expected one of {SUPPORTED_STENCILS}.")


def compute_rhs(
    U: np.ndarray,
    V: np.ndarray,
    params: GrayScottParams,
    dx: float,
    stencil: str,
    bc: str,
    pad_U: np.ndarray,
    pad_V: np.ndarray,
    lap_U: np.ndarray,
    lap_V: np.ndarray,
    dU: np.ndarray,
    dV: np.ndarray,
    tmp1: np.ndarray | None = None,
    tmp2: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate (dU/dt, dV/dt) in-place for the 2D Gray-Scott PDEs."""
    inv_dx2 = 1.0 / (dx * dx)
    apply_boundary_padding(U, pad_U, bc=bc, dirichlet_val=1.0)
    apply_boundary_padding(V, pad_V, bc=bc, dirichlet_val=0.0)

    compute_laplacian(pad_U, inv_dx2, stencil, lap_U, tmp=tmp1)
    compute_laplacian(pad_V, inv_dx2, stencil, lap_V, tmp=tmp1)

    if tmp1 is None:
        tmp1 = np.empty_like(U)
    if tmp2 is None:
        tmp2 = np.empty_like(U)

    # Reaction term tmp1 = U * V^2
    np.multiply(V, V, out=tmp1)
    tmp1 *= U

    # dU/dt = Du * lap_U - U*V^2 + F*(1 - U)
    np.multiply(lap_U, params.Du, out=dU)
    dU -= tmp1
    np.subtract(1.0, U, out=tmp2)
    tmp2 *= params.F
    dU += tmp2

    # dV/dt = Dv * lap_V + U*V^2 - (F + k)*V
    np.multiply(lap_V, params.Dv, out=dV)
    dV += tmp1
    np.multiply(V, params.F + params.k, out=tmp2)
    dV -= tmp2

    return dU, dV


def model_summary(params: GrayScottParams, N: int, stencil: str = "5pt") -> Dict[str, object]:
    """Return analytical diagnostics for a given parameter set and grid size."""
    dx = params.L / N
    dt_max = von_neumann_dt_max(dx, params.Du, params.Dv, stencil=stencil)
    return {
        "regime": params.regime,
        "Du": params.Du,
        "Dv": params.Dv,
        "F": params.F,
        "k": params.k,
        "L": params.L,
        "N": N,
        "dx": dx,
        "stencil": stencil,
        "dt_max_euler": dt_max,
        "homogeneous_steady_states": homogeneous_steady_states(params.F, params.k),
    }
