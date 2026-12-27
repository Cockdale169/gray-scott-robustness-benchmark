"""Factorial experiment configuration generator for GrayScott-Bench.

Generates the 135-run factorial matrix:
    3 parameter regimes (spots, labyrinth, coral)
  x 3 spatial resolutions (128x128, 256x256, 512x512) at fixed L = 2.5
  x 3 CFL-normalized time-step conditions (fine=0.20, medium=0.50, coarse=0.85)
  x 5 random seeds (101, 202, 303, 404, 505)
  = 135 runs.

Writes:
  - TURING_LAB_RESEARCH/experiments/experiment_config.json
  - TURING_LAB_RESEARCH/data/metadata/environment.json
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List

import numpy as np
import scipy

from model import von_neumann_dt_max
from simulation import SimulationConfig


RESEARCH_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = RESEARCH_ROOT / "experiments"
RAW_DATA_DIR = RESEARCH_ROOT / "data" / "raw"
METADATA_DIR = RESEARCH_ROOT / "data" / "metadata"

# Three representative Gray-Scott regimes verified via preliminary simulation:
# - spots:     isolated self-replicating circular spots (Pearson 1993)
# - labyrinth: interwoven uniform-width labyrinthine channels (classic Turing-like stripes)
# - coral:     elevated feed-rate dendritic / branching coral growth
REGIMES: Dict[str, Dict[str, Any]] = {
    "spots": {
        "F": 0.030,
        "k": 0.062,
        "description": "Isolated self-replicating circular spots (mitosis regime)",
        "source": "Pearson (1993) & companion interactive web simulator",
    },
    "labyrinth": {
        "F": 0.029,
        "k": 0.057,
        "description": "Interwoven uniform-width labyrinthine channels and stripes",
        "source": "Pearson (1993) & companion interactive web simulator",
    },
    "coral": {
        "F": 0.054,
        "k": 0.062,
        "description": "Dendritic / branching coral growth with elevated feed rate",
        "source": "Pearson (1993) & companion interactive web simulator",
    },
}

RESOLUTIONS: List[int] = [128, 256, 512]

CFL_CONDITIONS: List[Dict[str, Any]] = [
    {"label": "fine", "fraction": 0.20},
    {"label": "medium", "fraction": 0.50},
    {"label": "coarse", "fraction": 0.85},
]

SEEDS: List[int] = [101, 202, 303, 404, 505]

DEFAULT_PHYSICAL_PARAMS: Dict[str, Any] = {
    "Du": 2.0e-5,
    "Dv": 1.0e-5,
    "L": 2.5,
    "T_final": 2000.0,
    "diag_interval": 100.0,
    "integrator": "euler",
    "stencil": "5pt",
    "boundary_condition": "periodic",
    "init_protocol": "physical_multi_patch_v1",
    "model_id": "gray_scott_2d_v1",
}


def build_factorial_configs(
    T_final: float = DEFAULT_PHYSICAL_PARAMS["T_final"],
) -> List[SimulationConfig]:
    """Construct all 135 SimulationConfig objects for the factorial study."""
    configs: List[SimulationConfig] = []
    Du = DEFAULT_PHYSICAL_PARAMS["Du"]
    Dv = DEFAULT_PHYSICAL_PARAMS["Dv"]
    L = DEFAULT_PHYSICAL_PARAMS["L"]
    stencil = DEFAULT_PHYSICAL_PARAMS["stencil"]

    for regime_name, rspec in REGIMES.items():
        for N in RESOLUTIONS:
            dx = L / N
            dt_max = von_neumann_dt_max(dx, Du, Dv, stencil=stencil)
            for cfl in CFL_CONDITIONS:
                dt_nom = cfl["fraction"] * dt_max
                for seed in SEEDS:
                    exp_id = f"GS_{regime_name}_N{N}_{cfl['label']}_s{seed}"
                    configs.append(
                        SimulationConfig(
                            experiment_id=exp_id,
                            regime=regime_name,
                            F=rspec["F"],
                            k=rspec["k"],
                            Du=Du,
                            Dv=Dv,
                            L=L,
                            N=N,
                            cfl_label=cfl["label"],
                            cfl_fraction=cfl["fraction"],
                            dt=dt_nom,
                            T_final=T_final,
                            integrator=DEFAULT_PHYSICAL_PARAMS["integrator"],
                            stencil=stencil,
                            boundary_condition=DEFAULT_PHYSICAL_PARAMS["boundary_condition"],
                            seed=seed,
                            init_protocol=DEFAULT_PHYSICAL_PARAMS["init_protocol"],
                            diag_interval=DEFAULT_PHYSICAL_PARAMS["diag_interval"],
                            model_id=DEFAULT_PHYSICAL_PARAMS["model_id"],
                        )
                    )
    return configs


def write_environment_metadata(output_path: Path) -> Dict[str, Any]:
    """Record exact computational environment metadata for reproducibility."""
    env = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    return env


def write_experiment_config(
    output_path: Path = EXPERIMENTS_DIR / "experiment_config.json",
    T_final: float = DEFAULT_PHYSICAL_PARAMS["T_final"],
) -> Dict[str, Any]:
    """Generate and save the master 135-run experiment_config.json."""
    configs = build_factorial_configs(T_final=T_final)
    payload = {
        "study_title": "Numerical Robustness of Pattern Formation in Reaction-Diffusion Systems: A Sensitivity Study of the Gray-Scott Model",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "design_summary": {
            "n_regimes": len(REGIMES),
            "n_resolutions": len(RESOLUTIONS),
            "n_cfl_levels": len(CFL_CONDITIONS),
            "n_seeds": len(SEEDS),
            "total_runs": len(configs),
            "regimes": REGIMES,
            "resolutions": RESOLUTIONS,
            "cfl_conditions": CFL_CONDITIONS,
            "seeds": SEEDS,
            "physical_defaults": {**DEFAULT_PHYSICAL_PARAMS, "T_final": T_final},
        },
        "experiments": [asdict(cfg) for cfg in configs],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_experiment_configs(
    config_path: Path = EXPERIMENTS_DIR / "experiment_config.json",
) -> List[SimulationConfig]:
    """Load SimulationConfig entries from experiment_config.json."""
    data = json.loads(config_path.read_text(encoding="utf-8"))
    return [SimulationConfig(**entry) for entry in data["experiments"]]


if __name__ == "__main__":
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    env = write_environment_metadata(METADATA_DIR / "environment.json")
    payload = write_experiment_config(EXPERIMENTS_DIR / "experiment_config.json")
    print(
        f"Generated {payload['design_summary']['total_runs']} experiment configurations -> "
        f"{EXPERIMENTS_DIR / 'experiment_config.json'}"
    )
    print(
        f"Environment metadata -> {METADATA_DIR / 'environment.json'} "
        f"(Python {platform.python_version()}, NumPy {env['packages']['numpy']}, "
        f"SciPy {env['packages']['scipy']}, CPUs={env['cpu_count']})"
    )
