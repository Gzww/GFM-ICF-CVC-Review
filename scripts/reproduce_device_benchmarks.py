"""Reproduce device-level full-order switching EMT benchmarks via the protected engine.

Runs all 12 orthogonal weak-grid contingencies (T01--T12) across 7 current-limiting
strategies (84 full-order switching EMT simulations), saves per-contingency and
summary tables to ``results/rerun/``, and verifies agreement with archived results.

Optional flags:
    --with-operating-grid   Also run the 8-preset (96-run) operating sensitivity grid
    --with-dwell-sweep      Also run the 6-level post-fault dwell & ripple sweep on T06
    --cases T01 T06 T10     Run a selected subset of contingencies
    --workers 6             Number of parallel worker processes

Usage:
    python scripts/reproduce_device_benchmarks.py
    python scripts/reproduce_device_benchmarks.py --with-operating-grid --with-dwell-sweep
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

import icfcvc_engine as eng  # noqa: E402

LABELS = {
    "circular_clipping": "Circular clipping",
    "avz": "AVZ",
    "cross_forming": "Cross-forming",
    "decoupled_scalar": "Decoupled scalar",
    "ablation_variant": "Ablation variant",
    "icf_cvc_preset_a": "ICF-CVC (Preset A)",
    "icf_cvc_preset_b": "ICF-CVC (Preset B)",
}


def _job_bench(args):
    cid, st = args
    t0 = time.perf_counter()
    out = eng.run_device_case(cid, st)
    out["runtime_s"] = time.perf_counter() - t0
    return out


def _job_preset(args):
    pid, cid = args
    return eng.run_operating_preset_case(pid, cid)


def summarize_benchmark(df_cases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for st in eng.DEVICE_STRATEGIES:
        g = df_cases[df_cases["strategy"] == st]
        if g.empty:
            continue
        passed = int(g["certified_safe"].sum())
        safe = g[g["certified_safe"]]
        rows.append({
            "strategy": st,
            "label": LABELS.get(st, st),
            "passed": passed,
            "total": len(g),
            "retention_given_pass": float(safe["retention"].mean()) if passed else float("nan"),
            "area_A_lambda": float(g["area_contribution"].mean()),
            "current_peak_max_pu": float(g["current_peak_pu"].max()),
            "angle_p95_deg": float(np.quantile(g["max_angle_deg"], 0.95)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=list(eng.DEVICE_CASES))
    ap.add_argument("--strategies", nargs="*", default=list(eng.DEVICE_STRATEGIES))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--with-operating-grid", action="store_true")
    ap.add_argument("--with-dwell-sweep", action="store_true")
    args = ap.parse_args()

    out_dir = ROOT / "results" / "rerun"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(c, s) for s in args.strategies for c in args.cases]
    print(f"[Device Benchmark] Running {len(jobs)} switching EMT simulations ({args.workers} workers)...")
    t0 = time.perf_counter()
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_job_bench, jobs))
    else:
        rows = [_job_bench(j) for j in jobs]
    print(f"Completed in {time.perf_counter() - t0:.1f} s.")

    df_cases = pd.DataFrame(rows)
    df_cases.to_csv(out_dir / "device_benchmark_cases.csv", index=False)
    df_sum = summarize_benchmark(df_cases)
    df_sum.to_csv(out_dir / "device_benchmark_summary.csv", index=False)

    print("\n=== Re-Computed Device-Level Ride-Through Summary ===")
    print(df_sum[["label", "passed", "total", "retention_given_pass",
                  "area_A_lambda", "current_peak_max_pu", "angle_p95_deg"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    ref_file = ROOT / "results" / "reference_device_benchmark.csv"
    if ref_file.is_file() and set(args.cases) == set(eng.DEVICE_CASES):
        ref = pd.read_csv(ref_file).set_index("strategy")
        worst = 0.0
        print("\n=== Verification Against Archived Reference ===")
        for _, r in df_sum.iterrows():
            if r["strategy"] in ref.index:
                ref_a = float(ref.loc[r["strategy"], "area_A_lambda"])
                diff = abs(ref_a - r["area_A_lambda"])
                worst = max(worst, diff)
                tag = "OK" if diff < 1e-3 else "CHECK"
                print(f"  {r['label']:<22s}  live={r['area_A_lambda']:.4f}  ref={ref_a:.4f}  |diff|={diff:.2e}  [{tag}]")
        print(f"Max absolute deviation: {worst:.2e}")

    if args.with_operating_grid:
        p_jobs = [(p, c) for p in eng.OPERATING_PRESETS for c in eng.DEVICE_CASES]
        print(f"\n[Operating Sensitivity Grid] Running {len(p_jobs)} switching EMT simulations...")
        t1 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            p_rows = list(pool.map(_job_preset, p_jobs))
        print(f"Completed in {time.perf_counter() - t1:.1f} s.")
        df_p = pd.DataFrame(p_rows)
        df_p.to_csv(out_dir / "operating_grid_cases.csv", index=False)
        df_psum = (
            df_p.groupby("preset_id", sort=False)
            .agg(
                passed=("certified_safe", "sum"),
                fault_v_mean_pu=("fault_voltage_mean_pu", "mean"),
                area_A_lambda=("area_contribution", "mean"),
                angle_p95_deg=("max_angle_deg", lambda s: float(np.quantile(s, 0.95))),
            )
            .reset_index()
        )
        df_psum.to_csv(out_dir / "operating_grid_summary.csv", index=False)
        print(df_psum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.with_dwell_sweep:
        print("\n[Post-Fault Dwell & Ripple Sweep] Running 6 switching levels on T06...")
        df_dw = eng.run_t06_dwell_sweep()
        df_dw.to_csv(out_dir / "t06_dwell_sweep.csv", index=False)
        print(df_dw.to_string(index=False))


if __name__ == "__main__":
    main()
