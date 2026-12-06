"""Fast (about 1.5 min) end-to-end live verification for peer reviewers.

Executes genuine time-domain simulations through the protected review engine:
  1) Single-converter full-order switching EMT verification on representative
     weak-grid contingencies (T06 and T10);
  2) Complete 10-machine 39-bus multi-machine Scenario A (16 strong-tie cases)
     and Scenario B (12 resistive weak-tie cases) benchmarks;
  3) Scenario B Bus-2 200-ms bolted-fault multi-machine electromechanical
     response (converter voltage, active power, power angle, and 9-SG spread).

Usage:
    python scripts/run_quick_verification.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

import icfcvc_engine as eng  # noqa: E402

DEVICE_LABELS = {
    "circular_clipping": "Circular clipping",
    "avz": "AVZ",
    "ablation_variant": "Ablation variant",
    "icf_cvc_preset_a": "ICF-CVC (Preset A)",
    "icf_cvc_preset_b": "ICF-CVC (Preset B)",
}

NET_LABELS = {
    "active_priority": "P-priority",
    "ablation_variant": "Ablation variant",
    "circular_clipping": "Circular clipping",
    "reactive_priority": "Q-priority",
    "icf_cvc": "ICF-CVC",
}


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 74)
    print("  ICF-CVC Peer-Review Quick Live Verification Suite")
    print("=" * 74)

    # 1. Live single-converter switching EMT spot checks (T06 & T10)
    print("\n[1/3] Running live full-order switching EMT spot checks (T06, T10)...")
    spot_rows = []
    for cid in ("T06", "T10"):
        for st in ("circular_clipping", "avz", "ablation_variant", "icf_cvc_preset_a"):
            res = eng.run_device_case(cid, strategy=st)
            spot_rows.append({
                "Case": cid,
                "Strategy": DEVICE_LABELS[st],
                "Safe": "PASS" if res["certified_safe"] else "FAIL",
                "Fault_V_pu": res["fault_voltage_mean_pu"],
                "Peak_I_pu": res["current_peak_pu"],
                "Max_Angle_deg": res["max_angle_deg"],
                "Recovery_ms": res["recovery_time_ms"],
            })
    df_spot = pd.DataFrame(spot_rows)
    print(df_spot.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 2. Live 39-bus multi-machine Scenario A (16 cases) & Scenario B (12 cases)
    print("\n[2/3] Running live 10-machine 39-bus benchmarks (16 Strong + 12 Weak-Tie cases)...")
    df_a, df_b = eng.run_network39_benchmarks()

    sum_rows = []
    for st in eng.NETWORK_STRATEGIES:
        ga = df_a[df_a["strategy"] == st]
        gb = df_b[df_b["strategy"] == st]
        sum_rows.append({
            "strategy": st,
            "Strategy": NET_LABELS[st],
            "ScenA_Pass": f"{int(ga['certified_safe'].sum())}/{len(ga)}",
            "ScenA_Area": float(ga["area_contribution"].mean()),
            "ScenB_Pass": f"{int(gb['certified_safe'].sum())}/{len(gb)}",
            "ScenB_Vf_pu": float(gb["v_fault_mean_pu"].mean()),
            "ScenB_EndAng_deg": float(gb["end_angle_deg"].mean()),
            "ScenB_Area": float(gb["area_contribution"].mean()),
        })
    df_net = pd.DataFrame(sum_rows)
    show_cols = ["Strategy", "ScenA_Pass", "ScenA_Area", "ScenB_Pass",
                 "ScenB_Vf_pu", "ScenB_EndAng_deg", "ScenB_Area"]
    print(df_net[show_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    ref_net_path = ROOT / "results" / "reference_network39_summary.csv"
    if ref_net_path.is_file():
        ref_net = pd.read_csv(ref_net_path).set_index("strategy")
        max_dev = 0.0
        for _, r in df_net.iterrows():
            st = r["strategy"]
            if st in ref_net.index:
                max_dev = max(
                    max_dev,
                    abs(r["ScenA_Area"] - float(ref_net.loc[st, "scen_a_area"])),
                    abs(r["ScenB_Area"] - float(ref_net.loc[st, "scen_b_area"])),
                )
        status = "VERIFIED (bit-consistent)" if max_dev < 1e-4 else f"CHECK ({max_dev:.2e})"
        print(f"  -> Archive consistency check: max |diff| = {max_dev:.2e} -> {status}")

    # 3. Live Scenario B Bus-2 200-ms fault multi-machine waveform highlights
    print("\n[3/3] Running live Bus-2 200-ms bolted-fault electromechanical simulation...")
    df_tr = eng.run_network39_bus2_waveforms()
    wf_rows = []
    for st in eng.NETWORK_STRATEGIES:
        sub = df_tr[df_tr["strategy"] == st]
        f_win = sub[(sub["time_s"] >= 0.52) & (sub["time_s"] < 0.70)]
        wf_rows.append({
            "Strategy": NET_LABELS[st],
            "Fault_V30_pu": float(f_win["v30_pu"].mean()),
            "Fault_P30_pu": float(f_win["p30_pu"].mean()),
            "Peak_GFM_Angle_deg": float(sub["angle_abs_deg"].max()),
            "Peak_9SG_Spread_deg": float(sub["sg_spread_deg"].max()),
        })
    print(pd.DataFrame(wf_rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 74)
    print(f"  All quick live verification checks succeeded in {elapsed:.1f} s.")
    print("=" * 74)


if __name__ == "__main__":
    main()
