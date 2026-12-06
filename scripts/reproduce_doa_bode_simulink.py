"""Reproduce 3D Post-Fault DOA Volume, Sampled-Loop Bode Phase Margins, and
MATLAB/Simulink vs. Discrete State-Space Switching EMT Verification.

Specifically reproduces:
  1) 3D Post-Fault Domain-of-Attraction (DOA) Volume (3,120 dynamic runs across
     initial post-fault state space at SCR = 1.20, X/R = 0.85 -> 92.3% safe
     volume for ICF-CVC vs. 15.9% for Circular Clipping and 10.9% for Cross-Forming);
  2) 10-kHz Sampled Saturation-Exit Loop Bode Frequency Response & Phase Margin
     Erosion (77.5 deg, 66.1 deg, 56.3 deg, 48.1 deg) + Discrete LCL Inner-Loop
     Lyapunov Spectral Certification (rho(F) < 1);
  3) Cross-Platform Switching EMT Solver Agreement across SCR in {1.15, 1.45,
     1.90, 2.15} (Voltage RMSE: 0.0017--0.0035 pu, Angle RMSE: 0.099--0.188 deg).
     Pass --run-matlab-simulink if MATLAB/Simulink is installed locally to
     re-generate the Simulink trajectories live from ``matlab/icfcvc_sim_step.p``;
     otherwise pre-exported Simulink trajectories in ``results/`` are used.

Usage:
    python scripts/reproduce_doa_bode_simulink.py
    python scripts/reproduce_doa_bode_simulink.py --run-matlab-simulink
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

import icfcvc_engine as eng  # noqa: E402

DOA_LABELS = {
    "icf_cvc": "ICF-CVC (Proposed)",
    "circular_clipping": "Circular clipping",
    "cross_forming": "Cross-forming",
}


def _doa_job(args):
    st, im = args
    return eng.run_doa3d_slice(st, im)


def load_simulink_traces(run_live_matlab: bool) -> dict[float, pd.DataFrame]:
    rerun_dir = ROOT / "results" / "rerun"
    rerun_dir.mkdir(parents=True, exist_ok=True)

    if run_live_matlab:
        matlab_bin = shutil.which("matlab")
        if not matlab_bin:
            raise RuntimeError("MATLAB executable not found on PATH; omit --run-matlab-simulink to use archived Simulink traces.")
        ml_dir = (ROOT / "matlab").as_posix()
        print("\n[MATLAB/Simulink Live Run] Executing matlab/run_simulink_verification.m on icfcvc_sim_step.p ...")
        cmd = [matlab_bin, "-batch", f"cd('{ml_dir}'); run_simulink_verification();"]
        subprocess.run(cmd, check=True)

    out: dict[float, pd.DataFrame] = {}
    all_live = all((rerun_dir / f"simulink_{scr:.2f}.csv").is_file() for scr in (1.15, 1.45, 1.90, 2.15))
    if all_live:
        for scr in (1.15, 1.45, 1.90, 2.15):
            out[scr] = pd.read_csv(rerun_dir / f"simulink_{scr:.2f}.csv")
        return out

    npz_path = ROOT / "results" / "reference_simulink_scr_traces.npz"
    raw = np.load(npz_path)
    cols = ["time_s", "v_mag_pu", "angle_error_deg", "i_mag_pu", "i_inst_mag_pu", "running_peak_pu"]
    for scr in (1.15, 1.45, 1.90, 2.15):
        tag = f"s{int(round(scr * 100))}"
        out[scr] = pd.DataFrame({c: raw[f"{tag}_{c}"] for c in cols})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--run-matlab-simulink", action="store_true",
                    help="Invoke local MATLAB/Simulink on matlab/icfcvc_sim_step.p before computing cross-solver RMSE")
    args = ap.parse_args()

    out_dir = ROOT / "results" / "rerun"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. 10-kHz Sampled Saturation-Exit Loop Bode & Discrete LCL Lyapunov Certification
    print("[1/3] Computing 10-kHz sampled saturation-exit Bode response & LCL spectral margins...")
    df_bode_sum, df_bode_curves, df_lcl = eng.run_sampled_loop_bode()
    df_bode_sum.to_csv(out_dir / "sampled_bode_summary.csv", index=False)
    df_bode_curves.to_csv(out_dir / "sampled_bode_curves.csv", index=False)
    df_lcl.to_csv(out_dir / "lcl_lyapunov_certification.csv", index=False)

    print("\n=== 10-kHz Sampled Loop Bode Phase-Margin Summary (Case T06) ===")
    print(df_bode_sum.to_string(index=False))

    print("\n=== Discrete LCL Inner-Loop Spectral Radius & Lyapunov Certification ===")
    print(df_lcl.to_string(index=False))

    # 2. Live 3D Post-Fault DOA Volume Scan (3,120 dynamic simulations in parallel)
    print(f"\n[2/3] Running live 3D post-fault DOA state-space scan (3,120 runs, {args.workers} workers)...", flush=True)
    t_doa = time.perf_counter()
    doa_jobs = [(st, float(im)) for st in ("icf_cvc", "circular_clipping", "cross_forming")
                for im in np.linspace(0.30, 1.20, 5)]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            chunks = list(pool.map(_doa_job, doa_jobs))
    else:
        chunks = [_doa_job(j) for j in doa_jobs]
    pt_rows = [r for ch in chunks for r in ch]
    df_doa_sum, df_doa_pts = eng.summarize_doa3d(pt_rows)
    df_doa_sum["Strategy"] = df_doa_sum["strategy"].map(DOA_LABELS)
    df_doa_sum.to_csv(out_dir / "doa3d_summary.csv", index=False)
    df_doa_pts.to_csv(out_dir / "doa3d_points.csv", index=False)
    print(f"Completed 3,120 DOA trajectories in {time.perf_counter() - t_doa:.1f} s.")
    print(df_doa_sum[["Strategy", "safe_states", "total_states", "doa_volume_pct", "expansion_vs_circular"]]
          .to_string(index=False))

    # 3. Cross-Platform Switching EMT Verification (Discrete State-Space vs MATLAB/Simulink)
    print("\n[3/3] Running live full-order switching EMT cross-solver comparison across SCR = [1.15, 1.45, 1.90, 2.15]...")
    sim_traces = load_simulink_traces(args.run_matlab_simulink)
    df_emt, df_tr145 = eng.run_cross_solver_emt_verification(sim_traces)
    df_emt.to_csv(out_dir / "emt_cross_solver_summary.csv", index=False)
    df_tr145.to_csv(out_dir / "emt_scr145_overlay_trace.csv", index=False)

    print("\n=== MATLAB/Simulink vs. Discrete State-Space Switching EMT Agreement ===")
    print(df_emt.to_string(index=False))

    print(f"\nAll three verification suites finished in {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    main()
