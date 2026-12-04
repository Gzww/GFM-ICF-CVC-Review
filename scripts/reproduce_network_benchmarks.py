"""Reproduce 10-machine 39-bus multi-machine network benchmarks and waveforms.

Evaluates:
  - Scenario A (Strong Interconnection): 16 contingencies across 5 strategies
  - Scenario B (Resistive Weak Tie Corridor, SCR_eff = 1.57, X/R = 1.38):
    12 bolted three-phase contingencies across Buses 2, 3, 16, and 25
  - Scenario B Bus-2 200-ms bolted-fault multi-machine electromechanical waveforms

Usage:
    python scripts/reproduce_network_benchmarks.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

import icfcvc_engine as eng  # noqa: E402

LABELS = {
    "active_priority": "P-priority",
    "ablation_variant": "Ablation variant",
    "circular_clipping": "Circular clipping",
    "reactive_priority": "Q-priority",
    "icf_cvc": "ICF-CVC",
}


def main() -> None:
    t0 = time.perf_counter()
    print("Running 10-machine 39-bus Scenario A (16 cases) & Scenario B (12 cases)...")
    df_a, df_b = eng.run_network39_benchmarks()
    df_tr = eng.run_network39_bus2_waveforms()

    out_dir = ROOT / "results" / "rerun"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_a.to_csv(out_dir / "network39_scenario_a_cases.csv", index=False)
    df_b.to_csv(out_dir / "network39_scenario_b_cases.csv", index=False)
    df_tr.to_csv(out_dir / "network39_bus2_200ms_traces.csv", index=False)

    rows = []
    for st in eng.NETWORK_STRATEGIES:
        ga = df_a[df_a["strategy"] == st]
        gb = df_b[df_b["strategy"] == st]
        rows.append({
            "strategy": st,
            "Strategy": LABELS[st],
            "ScenA_Pass": int(ga["certified_safe"].sum()),
            "ScenA_Total": len(ga),
            "ScenA_Area": float(ga["area_contribution"].mean()),
            "ScenB_Pass": int(gb["certified_safe"].sum()),
            "ScenB_Total": len(gb),
            "ScenB_Vf_pu": float(gb["v_fault_mean_pu"].mean()),
            "ScenB_EndAng_deg": float(gb["end_angle_deg"].mean()),
            "ScenB_MeanPeakAng_deg": float(gb["max_angle_deg"].mean()),
            "ScenB_Area": float(gb["area_contribution"].mean()),
        })
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(out_dir / "network39_summary.csv", index=False)

    print("\n=== Multi-Machine 39-Bus Ride-Through Benchmark Summary ===")
    cols = ["Strategy", "ScenA_Pass", "ScenA_Area", "ScenB_Pass",
            "ScenB_Vf_pu", "ScenB_EndAng_deg", "ScenB_MeanPeakAng_deg", "ScenB_Area"]
    print(df_sum[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\nCompleted in {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    main()
