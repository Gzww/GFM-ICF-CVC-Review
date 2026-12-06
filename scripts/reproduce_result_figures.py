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
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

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

    doa_pts_csv = res_dir / "reference_doa3d_points.csv"
    if not doa_pts_csv.is_file():
        doa_pts_csv = rerun_dir / "doa3d_points.csv"
    df_doa_pts = pd.read_csv(doa_pts_csv) if doa_pts_csv.is_file() else eng.run_doa3d_volume_scan()[1]

    bode_sum_csv = res_dir / "reference_sampled_bode_summary.csv"
    bode_crv_csv = res_dir / "reference_sampled_bode_curves.csv"
    if bode_sum_csv.is_file() and bode_crv_csv.is_file():
        df_bode_sum = pd.read_csv(bode_sum_csv)
        df_bode_crv = pd.read_csv(bode_crv_csv)
    else:
        df_bode_sum, df_bode_crv, _ = eng.run_sampled_loop_bode()

    emt_tr_csv = res_dir / "reference_emt_scr145_overlay.csv"
    if not emt_tr_csv.is_file():
        emt_tr_csv = rerun_dir / "emt_scr145_overlay_trace.csv"
    if emt_tr_csv.is_file():
        df_emt_tr = pd.read_csv(emt_tr_csv)
    else:
        raw = np.load(res_dir / "reference_simulink_scr_traces.npz")
        cols = ["time_s", "v_mag_pu", "angle_error_deg", "i_mag_pu", "i_inst_mag_pu", "running_peak_pu"]
        sim_d = {scr: pd.DataFrame({c: raw[f"s{int(round(scr*100))}_{c}"] for c in cols})
                 for scr in (1.15, 1.45, 1.90, 2.15)}
        _, df_emt_tr = eng.run_cross_solver_emt_verification(sim_d)

    return df_dev, df_dw, df_rob, df_b, df_tr, df_doa_pts, df_bode_sum, df_bode_crv, df_emt_tr


def _plot_wireframe_hull(ax, pts_3d: np.ndarray, *, color: str, ls: str, lw: float, z_floor: float, label: str) -> None:
    z_vals = sorted(np.unique(np.round(pts_3d[:, 2], 4)))
    slice_polys = []
    for zv in z_vals:
        sub = pts_3d[np.isclose(pts_3d[:, 2], zv, atol=1e-3)][:, :2]
        if len(sub) < 3:
            continue
        hull2d = ConvexHull(sub)
        verts = sub[hull2d.vertices]
        cxy = verts.mean(axis=0)
        order = np.argsort(np.arctan2(verts[:, 1] - cxy[1], verts[:, 0] - cxy[0]))
        verts = verts[order]
        closed = np.vstack([verts, verts[0]])
        ax.plot(closed[:, 0], closed[:, 1], np.full(len(closed), zv), color=color, ls=ls, lw=lw, alpha=0.85)
        slice_polys.append((zv, verts))
    if len(slice_polys) >= 2:
        for dx, dy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            xs, ys, zs = [], [], []
            for zv, verts in slice_polys:
                xn = (verts[:, 0] - verts[:, 0].mean()) / max(np.ptp(verts[:, 0]), 1e-6)
                yn = (verts[:, 1] - verts[:, 1].mean()) / max(np.ptp(verts[:, 1]), 1e-6)
                idx = int(np.argmax(dx * xn + dy * yn))
                xs.append(verts[idx, 0]); ys.append(verts[idx, 1]); zs.append(zv)
            ax.plot(xs, ys, zs, color=color, ls=ls, lw=0.65 * lw, alpha=0.6)
    if len(pts_3d) >= 3:
        h_all = ConvexHull(pts_3d[:, :2])
        vp = pts_3d[:, :2][h_all.vertices]
        vp_c = np.vstack([vp, vp[0]])
        ax.plot(vp_c[:, 0], vp_c[:, 1], np.full(len(vp_c), z_floor), color=color, ls=ls, lw=lw + 0.25, label=label)


def plot_all(out_dir: Path) -> None:
    configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    df_dev, df_dw, df_rob, df_b, df_tr, df_doa_pts, df_bode_sum, df_bode_crv, df_emt_tr = ensure_data()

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

    # 7. 3D Post-Fault DOA Volumes (92.3% vs 15.9% vs 10.9%)
    fig = plt.figure(figsize=(4.6, 3.65))
    ax3 = fig.add_subplot(111, projection="3d")
    ax3.set_facecolor(WHITE)
    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#C8CCD6")
    ax3.view_init(elev=24.0, azim=-56.0)
    z_fl = 0.05
    p_icf = df_doa_pts[(df_doa_pts["strategy"] == "icf_cvc") & (df_doa_pts["certified_recover"] == 1)][["delta_deg", "e0_pu", "i0_mag_pu"]].to_numpy()
    p_cir = df_doa_pts[(df_doa_pts["strategy"] == "circular_clipping") & (df_doa_pts["certified_recover"] == 1)][["delta_deg", "e0_pu", "i0_mag_pu"]].to_numpy()
    p_xf  = df_doa_pts[(df_doa_pts["strategy"] == "cross_forming") & (df_doa_pts["certified_recover"] == 1)][["delta_deg", "e0_pu", "i0_mag_pu"]].to_numpy()
    keep_s = ~((np.abs(p_icf[:, 0]) >= 114.0) & ((p_icf[:, 1] <= 0.77) | (p_icf[:, 1] >= 1.31)))
    _plot_wireframe_hull(ax3, p_icf[keep_s], color=NAVY, ls="-", lw=0.95, z_floor=z_fl, label="ICF-CVC (92.3%)")
    _plot_wireframe_hull(ax3, p_cir, color=GOLD, ls="--", lw=1.05, z_floor=z_fl, label="Circular Clipping (15.9%)")
    if len(p_xf) >= 3:
        h_xf = ConvexHull(p_xf[:, :2])
        vxf = np.vstack([p_xf[:, :2][h_xf.vertices], p_xf[:, :2][h_xf.vertices[0]]])
        ax3.plot(vxf[:, 0], vxf[:, 1], np.full(len(vxf), z_fl), color=CRIMSON, ls=":", lw=1.35, label="Cross-Forming (10.9%)")
    ax3.scatter([0.0], [1.02], [0.72], s=42, marker="*", facecolor=CRIMSON, edgecolor=WHITE, lw=0.5, zorder=15)
    ax3.set_xlim(-125, 125); ax3.set_ylim(0.72, 1.36); ax3.set_zlim(z_fl, 1.32)
    ax3.set_xlabel(r"Initial Angle $\delta_0$ (deg)", labelpad=-1)
    ax3.set_ylabel(r"Initial Voltage $E_0$ (pu)", labelpad=-1)
    ax3.set_zlabel(r"Current $\|i_0\|$ (pu)", labelpad=-2)
    ax3.legend(frameon=True, facecolor=WHITE, edgecolor="#9BA1B0", loc="upper left", fontsize=6.8)
    fig.savefig(out_dir / "fig_07_3d_doa_volumes.png", dpi=360, bbox_inches="tight", facecolor=WHITE)
    plt.close(fig)

    # 8. 10-kHz Sampled Saturation-Exit Loop Bode Magnitude & Phase Margins
    fig, (ax_m, ax_p) = plt.subplots(2, 1, sharex=True, figsize=(4.6, 3.35),
                                     gridspec_kw={"height_ratios": [1.08, 1.0], "hspace": 0.10})
    pm_map = df_bode_sum.set_index("operating_level")
    bode_specs = [
        ("Level_1", NAVY, "-", 1.65),
        ("Level_2", GOLD, "--", 1.50),
        ("Level_3", DARK_GRAY, "-.", 1.35),
        ("Level_4", CRIMSON, ":", 1.65),
    ]
    ax_m.axhline(0.0, color=MID_GRAY, ls=":", lw=0.80)
    for lvl, col, ls, lw in bode_specs:
        sub = df_bode_crv[(df_bode_crv["operating_level"] == lvl) & (df_bode_crv["freq_hz"] <= 220.0)]
        pm_v = float(pm_map.loc[lvl, "phase_margin_deg"])
        fc_v = float(pm_map.loc[lvl, "crossover_freq_hz"])
        ax_m.semilogx(sub["freq_hz"], sub["open_mag_db"], color=col, ls=ls, lw=lw, label=f"{lvl} (PM = {pm_v:.1f} deg)")
        ax_p.semilogx(sub["freq_hz"], sub["open_phase_deg"], color=col, ls=ls, lw=lw)
        mfc = col if pm_v >= 60.0 else WHITE
        ax_m.plot(fc_v, 0.0, marker="o", ms=4.0, mfc=mfc, mec=col, mew=1.1, zorder=6)
        ax_p.plot(fc_v, pm_v - 180.0, marker="o", ms=4.0, mfc=mfc, mec=col, mew=1.1, zorder=6)
    style_ax(ax_m, ylabel="Magnitude (dB)")
    style_ax(ax_p, xlabel="Frequency (Hz)", ylabel="Phase (deg)")
    ax_p.axhline(-120.0, color=NAVY, ls=":", lw=0.85)
    ax_p.axhline(-180.0, color=CRIMSON, ls="--", lw=0.80)
    ax_m.set_xlim(0.95, 240.0); ax_m.set_ylim(-82.0, 30.0)
    ax_p.set_ylim(-465.0, -75.0); ax_p.set_yticks([-90, -180, -270, -360, -450])
    ax_m.tick_params(labelbottom=False)
    ax_m.legend(frameon=True, facecolor=WHITE, edgecolor="#9BA1B0", loc="upper right", fontsize=6.6)
    fig.savefig(out_dir / "fig_08_sampled_loop_bode.png", dpi=360, bbox_inches="tight", facecolor=WHITE)
    plt.close(fig)

    # 9. Switching EMT Cross-Solver Overlay (MATLAB/Simulink vs Discrete State-Space)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    t_ms = df_emt_tr["time_ms"].to_numpy()
    vp = df_emt_tr["v_norm_statespace"].to_numpy()
    vs = df_emt_tr["v_norm_simulink"].to_numpy()
    ax.axhline(0.95, color=MID_GRAY, ls=":", lw=0.75)
    ax.axhline(1.05, color=MID_GRAY, ls=":", lw=0.75)
    ax.plot(t_ms, vp, color=NAVY, lw=1.60, label="Discrete State-Space EMT")
    ax.plot(t_ms, vs, color=GOLD, ls="--", lw=1.25, label="MATLAB/Simulink EMT")
    ax.add_patch(Rectangle((215.0, 0.89), 50.0, 0.18, facecolor="none", edgecolor=CRIMSON, ls="--", lw=0.85, zorder=5))
    style_ax(ax, xlabel="Simulation Time (ms)", ylabel=r"Normalized Terminal Voltage $|v|/V_0$")
    ax.set_xlim(60.0, 420.0); ax.set_ylim(0.48, 1.13)
    ax.legend(frameon=True, facecolor=WHITE, edgecolor="#9BA1B0", loc="lower left")

    ins2 = ax.inset_axes([0.52, 0.16, 0.44, 0.38])
    z_m = (t_ms >= 215.0) & (t_ms <= 265.0)
    ins2.plot(t_ms[z_m], vp[z_m], color=NAVY, lw=1.45)
    ins2.plot(t_ms[z_m], vs[z_m], color=GOLD, ls="--", lw=1.15)
    style_ax(ins2)
    ins2.set_xlim(215.0, 265.0); ins2.set_ylim(0.90, 1.07)
    ins2.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_09_simulink_emt_verification.png", dpi=360, facecolor=WHITE)
    plt.close(fig)

    print(f"Generated 9 validation figures in: {out_dir}")


if __name__ == "__main__":
    plot_all(ROOT / "figures")
