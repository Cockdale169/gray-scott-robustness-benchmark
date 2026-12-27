"""Parallel CLI experiment runner for GrayScott-Bench Gray-Scott simulations.

Executes configurations from `experiments/experiment_config.json`, writes raw
compressed `.npz` snapshots to `data/raw/`, and maintains a machine-readable
log in `experiments/experiment_log.csv`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

from configuration import (
    EXPERIMENTS_DIR,
    RAW_DATA_DIR,
    load_experiment_configs,
    write_experiment_config,
)
from simulation import SimulationConfig, run_simulation


LOG_COLUMNS: List[str] = [
    "experiment_id",
    "model_id",
    "regime",
    "F",
    "k",
    "Du",
    "Dv",
    "L",
    "N",
    "dx",
    "integrator",
    "stencil",
    "dt",
    "dt_max_euler",
    "cfl_label",
    "cfl_fraction",
    "T_final",
    "n_steps",
    "steps_completed",
    "boundary_condition",
    "seed",
    "init_protocol",
    "status",
    "nan_detected",
    "inf_detected",
    "blowup_detected",
    "neg_u_detected",
    "neg_v_detected",
    "min_U",
    "max_U",
    "min_V",
    "max_V",
    "final_mean_U",
    "final_mean_V",
    "final_std_V",
    "final_area_frac_V",
    "final_dv_dt_l2",
    "python_version",
    "numpy_version",
    "timestamp_utc",
    "wall_time_s",
    "raw_data_path",
]


def _execute_one(cfg_dict: Dict[str, Any], raw_dir_str: str) -> Dict[str, Any]:
    cfg = SimulationConfig(**cfg_dict)
    save_path = Path(raw_dir_str) / f"{cfg.experiment_id}.npz"
    return run_simulation(cfg, save_path=save_path, return_fields=False)


def _load_existing_log(log_path: Path) -> Dict[str, Dict[str, Any]]:
    if not log_path.exists():
        return {}
    existing: Dict[str, Dict[str, Any]] = {}
    with log_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            existing[row["experiment_id"]] = row
    return existing


def _write_log(log_path: Path, records_by_id: Dict[str, Dict[str, Any]], ordered_ids: List[str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        seen = set()
        for exp_id in ordered_ids:
            if exp_id in records_by_id:
                writer.writerow(records_by_id[exp_id])
                seen.add(exp_id)
        for exp_id, rec in records_by_id.items():
            if exp_id not in seen:
                writer.writerow(rec)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute Gray-Scott factorial experiments.")
    parser.add_argument(
        "--config",
        type=Path,
        default=EXPERIMENTS_DIR / "experiment_config.json",
        help="Path to experiment_config.json",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Output directory for raw .npz snapshots",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=EXPERIMENTS_DIR / "experiment_log.csv",
        help="Output CSV path for experiment metadata log",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, os.cpu_count() or 1)),
        help="Number of parallel worker processes",
    )
    parser.add_argument("--regime", type=str, default=None, help="Filter by regime name")
    parser.add_argument("--resolution", type=int, default=None, help="Filter by grid size N")
    parser.add_argument("--cfl", type=str, default=None, help="Filter by cfl_label (fine/medium/coarse)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of runs executed")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip runs whose .npz file already exists and is logged as completed",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print selected runs without executing")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not args.config.exists():
        write_experiment_config(args.config)

    all_configs = load_experiment_configs(args.config)
    ordered_ids = [c.experiment_id for c in all_configs]

    selected = all_configs
    if args.regime:
        selected = [c for c in selected if c.regime == args.regime]
    if args.resolution is not None:
        selected = [c for c in selected if c.N == args.resolution]
    if args.cfl:
        selected = [c for c in selected if c.cfl_label == args.cfl]

    records_by_id = _load_existing_log(args.log)
    if args.resume:
        pending = []
        for c in selected:
            npz_path = args.raw_dir / f"{c.experiment_id}.npz"
            prev = records_by_id.get(c.experiment_id)
            if npz_path.exists() and prev and prev.get("status") == "completed":
                continue
            pending.append(c)
        selected = pending

    if args.limit is not None:
        selected = selected[: args.limit]

    if args.dry_run:
        print(f"Dry run: {len(selected)} runs selected out of {len(all_configs)} total.")
        for c in selected[:10]:
            print(f"  {c.experiment_id}: N={c.N}, dt={c.resolved_dt():.5f}, T={c.T_final}")
        return 0

    if not selected:
        print("No pending experiments to run.")
        return 0

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    # Sort heaviest runs (largest N, finest CFL) first to improve parallel load balancing
    selected_sorted = sorted(selected, key=lambda c: (-c.N, c.cfl_fraction, c.experiment_id))
    print(
        f"Executing {len(selected_sorted)} simulations using {args.workers} worker(s) -> {args.raw_dir}"
    )

    t0 = time.perf_counter()
    completed_count = 0
    failed_count = 0

    if args.workers <= 1:
        for cfg in selected_sorted:
            rec = _execute_one(cfg.__dict__, str(args.raw_dir))
            records_by_id[rec["experiment_id"]] = rec
            completed_count += 1
            if rec["status"] != "completed":
                failed_count += 1
            print(
                f"[{completed_count}/{len(selected_sorted)}] {rec['experiment_id']} "
                f"status={rec['status']} meanV={rec['final_mean_V']:.4f} "
                f"area={rec['final_area_frac_V']:.3f} ({rec['wall_time_s']:.2f}s)",
                flush=True,
            )
            _write_log(args.log, records_by_id, ordered_ids)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(_execute_one, cfg.__dict__, str(args.raw_dir)): cfg.experiment_id
                for cfg in selected_sorted
            }
            for fut in as_completed(futures):
                rec = fut.result()
                records_by_id[rec["experiment_id"]] = rec
                completed_count += 1
                if rec["status"] != "completed":
                    failed_count += 1
                print(
                    f"[{completed_count}/{len(selected_sorted)}] {rec['experiment_id']} "
                    f"status={rec['status']} meanV={rec['final_mean_V']:.4f} "
                    f"area={rec['final_area_frac_V']:.3f} ({rec['wall_time_s']:.2f}s)",
                    flush=True,
                )
                _write_log(args.log, records_by_id, ordered_ids)

    _write_log(args.log, records_by_id, ordered_ids)
    elapsed = time.perf_counter() - t0
    print(
        f"Finished {completed_count} runs in {elapsed:.2f}s "
        f"(completed={completed_count - failed_count}, non-completed={failed_count}). "
        f"Log written to {args.log}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
