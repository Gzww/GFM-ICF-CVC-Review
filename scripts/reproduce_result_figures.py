"""Generate validation result figures directly from simulation outputs.

If simulation outputs are already present in ``results/`` or ``results/rerun/``,
they are plotted immediately; otherwise the protected engine is invoked to
compute the required simulation data first.

Usage:
    python scripts/reproduce_result_figures.py
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

import icfcvc_engine as eng  # noqa: E402

NAVY = "#32384C"       # rgb(50, 56, 76)
GOLD = "#C57F1A"       # rgb(197, 127, 26)
CRIMSON = "#A90000"    # rgb(169, 0, 0)
INK = "#1E222D"
DARK_GRAY = "#5A6072"
MID_GRAY = "#858B9C"
GRID_COLOR = "#DFE2E8"
WHITE = "#FFFFFF"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.unicode_minus": False,
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.8,
        "legend.fontsize": 7.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.linewidth": 0.80,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })


def style_ax(ax, xlabel: str = "", ylabel: str = "", grid_axis: str = "both") -> None:
    ax.set_facecolor(WHITE)
    for sp in ax.spines.values():
        sp.set_color(INK)
        sp.set_linewidth(0.80)
    ax.tick_params(colors=INK, width=0.70, length=3.0)
    ax.grid(True, axis=grid_axis, ls=":", lw=0.55, color=GRID_COLOR, alpha=0.9)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK)


def _job(args):
    cid, st = args
    return eng.run_device_case(cid, st)


def ensure_data():
    res_dir = ROOT / "results"
    rerun_dir = res_dir / "rerun"
    rerun_dir.mkdir(parents=True, exist_ok=True)

    cases_csv = res_dir / "reference_device_cases.csv"
    if not cases_csv.is_file():
        cases_csv = rerun_dir / "device_benchmark_cases.csv"
    if not cases_csv.is_file():
        jobs = [(c, s) for s in eng.DEVICE_STRATEGIES for c in eng.DEVICE_CASES]
        workers = max(1, (os.cpu_count() or 2) - 1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            df_dev = pd.DataFrame(list(pool.map(_job, jobs)))
        df_dev.to_csv(cases_csv, index=False)
    else:
        df_dev = pd.read_csv(cases_csv)

    dw_csv = res_dir / "reference_t06_dwell_sweep.csv"
    if not dw_csv.is_file():
        dw_csv = rerun_dir / "t06_dwell_sweep.csv"
    df_dw = pd.read_csv(dw_csv) if dw_csv.is_file() else eng.run_t06_dwell_sweep()

    rob_csv = res_dir / "reference_robustness_audit.csv"
    if not rob_csv.is_file():
        rob_csv = rerun_dir / "robustness_stress_summary.csv"
    df_rob = pd.read_csv(rob_csv) if rob_csv.is_file() else eng.run_robustness_suite()[0]

    net_b_csv = res_dir / "reference_network39_scenario_b.csv"
    tr_csv = res_dir / "reference_network39_bus2_traces.csv"
    if net_b_csv.is_file() and tr_csv.is_file():
        df_b = pd.read_csv(net_b_csv)
        df_tr = pd.read_csv(tr_csv)
    else:
        _, df_b = eng.run_network39_benchmarks()
        df_tr = eng.run_network39_bus2_waveforms()

    return df_dev, df_dw, df_rob, df_b, df_tr


def plot_all(out_dir: Path) -> None:
    configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    df_dev, df_dw, df_rob, df_b, df_tr = ensure_data()

    # 1. Coverage Frontier across T01--T12
    u_grid = np.linspace(0.50, 0.86, 361)
    specs = [
        ("icf_cvc_preset_a", "ICF-CVC (Proposed)", NAVY, "-", 1.85),
        ("ablation_variant", "Ablation Variant", GOLD, "--", 1.50),
        ("circular_clipping", "Circular Clipping", CRIMSON, "-.", 1.45),
        ("avz", "AVZ", DARK_GRAY, ":", 1.45),
        ("decoupled_scalar", "Decoupled Scalar", MID_GRAY, "--", 1.25),
        ("cross_forming", "Cross-Forming", CRIMSON, ":", 1.25),
    ]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for st, lbl, col, ls, lw in specs:
        sub = df_dev[df_dev["strategy"] == st]
        safe_ret = sub.loc[sub["certified_safe"].astype(bool), "retention"].to_numpy()
        counts = [int(np.sum(safe_ret >= u)) for u in u_grid]
        ax.step(u_grid, counts, where="post", color=col, ls=ls, lw=lw, label=lbl)
    ax.axvline(0.70, color=NAVY, ls=":", lw=0.85)
    style_ax(ax, xlabel=r"Fault-Voltage Retention Threshold $u$", ylabel="Certified Safe Contingencies (out of 12)")
    ax.set_xlim(0.495, 0.865)
    ax.set_ylim(-0.4, 11.2)
    ax.legend(frameon=True, facecolor=WHITE, edgecolor="#9BA1B0", loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_01_coverage_frontier.png", dpi=360, facecolor=WHITE)
    plt.close(fig)

    # 2. Post-Fault Dwell & Tail Ripple Sweep on T06
    fig, ax = plt.subplots(figsize=(4.6, 2.95))
    x = np.arange(len(df_dw))
    wins = df_dw["max_inband_dwell_ms"].to_numpy()
    rip = df_dw["tail_voltage_ripple_pu"].to_numpy()
    for xi, wv in enumerate(wins):
        opt = xi in (1, 2)
        ec = NAVY if opt else GOLD
        ax.bar(xi, wv, width=0.34, facecolor="none", edgecolor=ec, hatch="///" if opt else None, lw=1.2)
        ax.text(xi, wv + 0.9, f"{wv:.1f}", ha="center", va="bottom", fontsize=7.5, color=ec)
    ax.axhline(20.0, color=MID_GRAY, ls="--", lw=0.85)
    style_ax(ax, xlabel="Operating Feedback Setting Index", ylabel="Max In-Band Dwell (ms)", grid_axis="y")
    ax.set_xticks(x)
    ax.set_xticklabels(df_dw["operating_level"].tolist())
    ax.set_ylim(0.0, 42.5)
    axr = ax.twinx()
    axr.plot(x, rip, color=CRIMSON, lw=1.5, marker="o", ms=4.5, mfc=WHITE, mec=CRIMSON, mew=1.2)
    axr.set_ylabel("Tail Peak-to-Peak Voltage Ripple (pu)", color=CRIMSON)
    axr.set_ylim(0.09, 0.222)
    axr.tick_params(direction="in", colors=CRIMSON)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_02_postfault_dwell_foldback.png", dpi=360, facecolor=WHITE)
    plt.close(fig)

    # 3. Robustness Stress Audit
    fig, ax = plt.subplots(figsize=(4.8, 2.85))
    xr = np.arange(len(df_rob))
    areas = df_rob["area_A_lambda"].to_numpy()
    ax.bar(xr, areas, width=0.42, facecolor="none", edgecolor=NAVY, hatch="///", lw=1.2)
    for xi, (ar, ps) in enumerate(zip(areas, df_rob["passed"])):
        ax.text(xi, ar + 0.015, f"{int(ps)}/12 ({ar:.3f})", ha="center", va="bottom", fontsize=7.4, color=NAVY)
    style_ax(ax, xlabel="Perturbation Condition", ylabel="Joint Effective Operating Area", grid_axis="y")
    ax.set_xticks(xr)
    ax.set_xticklabels(["Mismatch\n(+45%R,-38%X)", "Mismatch\n(+80%R,-50%X)", "Gaussian Noise\n(0.5%)", "Gaussian Noise\n(1.5%)"])
    ax.set_ylim(0.0, 0.80)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_03_robustness_stress_audit.png", dpi=360, facecolor=WHITE)
    plt.close(fig)

    # 4. 39-Bus Scenario B Bus-2 200-ms Power-Angle Swing (Broken Axis for 93.9 deg spike)
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, sharex=True, figsize=(4.6, 3.15),
                                         gridspec_kw={"height_ratios": [1.0, 2.7], "hspace": 0.08})
    net_specs = [
        ("icf_cvc", "ICF-CVC (Proposed)", NAVY, "-", 1.85),
        ("ablation_variant", "Ablation Variant", GOLD, ":", 1.45),
        ("reactive_priority", "Q-Priority", GOLD, "--", 1.45),
        ("circular_clipping", "Circular Clipping", DARK_GRAY, "-.", 1.25),
        ("active_priority", "P-Priority", CRIMSON, "-", 1.40),
    ]
    for st, lbl, col, ls, lw in net_specs:
        sub = df_tr[df_tr["strategy"] == st]
        ax_top.plot(sub["time_s"], sub["angle_abs_deg"], color=col, ls=ls, lw=lw)
        ax_bot.plot(sub["time_s"], sub["angle_abs_deg"], color=col, ls=ls, lw=lw, label=lbl)
    style_ax(ax_top)
    style_ax(ax_bot, xlabel="Time (s)", ylabel=r"Converter Power Angle $|\delta_v|$ (deg)")
    ax_bot.yaxis.set_label_coords(-0.085, 0.68)
    ax_top.set_ylim(72.0, 99.0)
    ax_bot.set_ylim(-0.6, 31.0)
    ax_bot.set_xlim(0.42, 1.28)
    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.tick_params(bottom=False, labelbottom=False)
    brk = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=7, linestyle="none",
               color=INK, mec=INK, mew=0.9, clip_on=False)
    ax_top.plot([0, 1], [0, 0], transform=ax_top.transAxes, **brk)
    ax_bot.plot([0, 1], [1, 1], transform=ax_bot.transAxes, **brk)
    ax_bot.legend(frameon=True, facecolor=WHITE, edgecolor="#9BA1B0", loc="upper right")
    fig.savefig(out_dir / "fig_04_network39_angle_swing.png", dpi=360, bbox_inches="tight", facecolor=WHITE)
    plt.close(fig)

    # 5. 39-Bus Active Synchronizing Power & 9-SG Rotor Spread Inset
    fig, ax = plt.subplots(figsize=(4.6, 3.05))
    for st, lbl, col, ls, lw in net_specs:
        sub = df_tr[df_tr["strategy"] == st]
        ax.plot(sub["time_s"], sub["p30_pu"], color=col, ls=ls, lw=lw, label=lbl)
    style_ax(ax, xlabel="Time (s)", ylabel=r"Converter Active Power $P_{30}$ (pu)")
    ax.set_xlim(0.42, 1.55)
    ax.set_ylim(-1.85, 1.95)
    ax.legend(frameon=True, facecolor=WHITE, edgecolor="#9BA1B0", loc="upper right", ncol=2, fontsize=6.6)

    ins = ax.inset_axes([0.53, 0.13, 0.44, 0.26])
    for st, _, col, ls, lw in net_specs[:4]:
        sub = df_tr[(df_tr["strategy"] == st) & (df_tr["time_s"].between(1.02, 1.30))]
        ins.plot(sub["time_s"], sub["sg_spread_deg"], color=col, ls=ls, lw=lw * 0.9)
    style_ax(ins)
    ins.set_xlim(1.02, 1.30)
    ins.set_ylim(35.0, 39.8)
    ins.text(0.03, 0.93, "9-SG rotor spread (deg)", transform=ins.transAxes, fontsize=6.5,
             color=INK, ha="left", va="top", bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.6))
    ins.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_05_network39_power_and_sg_spread.png", dpi=360, facecolor=WHITE)
    plt.close(fig)

    # 6. 39-Bus Spatial Electrical-Distance Profile Across Buses 2, 25, 3, 16
    buses = [2, 25, 3, 16]
    xb = np.arange(len(buses))
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    bar_specs = [
        ("icf_cvc", r"ICF-CVC $\bar{V}_{30}$", NAVY, "///", -0.27),
        ("reactive_priority", r"Q-Priority $\bar{V}_{30}$", GOLD, None, -0.09),
        ("ablation_variant", r"Ablation $\bar{V}_{30}$", DARK_GRAY, "...", 0.09),
        ("active_priority", r"P-Priority $\bar{V}_{30}$", CRIMSON, "\\\\\\", 0.27),
    ]
    for st, lbl, col, ht, dx in bar_specs:
        vals = [float(df_b[(df_b["fault_bus"] == b) & (df_b["strategy"] == st)]["v_fault_mean_pu"].mean()) for b in buses]
        ax.bar(xb + dx, vals, width=0.16, facecolor="none", edgecolor=col, hatch=ht, lw=1.0, label=lbl)
    style_ax(ax, xlabel="Faulted Bus Along Electrical Distance", ylabel=r"Mean Fault Voltage $\bar{V}_{30}$ (pu)", grid_axis="y")
    ax.set_xticks(xb)
    ax.set_xticklabels([f"Bus {b}" for b in buses])
    ax.set_ylim(0.35, 1.04)

    axr = ax.twinx()
    v_icf = [float(df_b[(df_b["fault_bus"] == b) & (df_b["strategy"] == "icf_cvc")]["max_angle_deg"].mean()) for b in buses]
    v_qp = [float(df_b[(df_b["fault_bus"] == b) & (df_b["strategy"] == "reactive_priority")]["max_angle_deg"].mean()) for b in buses]
    axr.plot(xb, v_icf, color=NAVY, lw=1.6, marker="o", ms=4.5, label="ICF-CVC Peak Angle")
    axr.plot(xb, v_qp, color=CRIMSON, lw=1.45, ls="--", marker="s", ms=4.2, mfc=WHITE, mec=CRIMSON, label="Q-Priority Peak Angle")
    axr.set_ylabel(r"Mean Peak Angle $|\delta_v|_{\max}$ (deg)", color=CRIMSON)
    axr.set_ylim(0.0, 22.5)
    axr.tick_params(direction="in", colors=CRIMSON)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor=WHITE, edgecolor="#9BA1B0",
              loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.4)
    fig.savefig(out_dir / "fig_06_network39_spatial_corridor.png", dpi=360, bbox_inches="tight", facecolor=WHITE)
    plt.close(fig)
    print(f"Generated 6 validation figures in: {out_dir}")


if __name__ == "__main__":
    plot_all(ROOT / "figures")
