"""Reproduce parameter-mismatch, sensor-noise, and sensing-delay stress tests.

Usage:
    python scripts/reproduce_robustness_audit.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

import icfcvc_engine as eng  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    print("Running parameter-mismatch, Gaussian sensor-noise, and sensing-delay stress tests...")
    df_stress, df_delay = eng.run_robustness_suite()

    out_dir = ROOT / "results" / "rerun"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_stress.to_csv(out_dir / "robustness_stress_summary.csv", index=False)
    df_delay.to_csv(out_dir / "sensing_delay_summary.csv", index=False)

    print("\n=== Parameter Mismatch & Gaussian Sensor Noise Stress Tests (T01--T12) ===")
    print(df_stress.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== Sensing Delay Stress Test (0 -> 5 ms) ===")
    print(df_delay.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    ref_path = ROOT / "results" / "reference_robustness_audit.csv"
    if ref_path.is_file():
        ref = pd.read_csv(ref_path).set_index("condition")
        worst = 0.0
        for _, r in df_stress.iterrows():
            if r["condition"] in ref.index:
                worst = max(worst, abs(r["area_A_lambda"] - float(ref.loc[r["condition"], "area_A_lambda"])))
        print(f"\nArchive consistency check: max |diff| in A_lambda = {worst:.2e} "
              f"({'OK' if worst < 1e-3 else 'CHECK'})")

    print(f"Completed in {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    main()
