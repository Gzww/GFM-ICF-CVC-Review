# Constrained Current-Limiting Control and Cross-Scale Security-Boundary Verification for Grid-Forming Converters in Resistive Weak Grids

> [!IMPORTANT]
> **Peer-Review Evaluation & Post-Acceptance Full Source Release Notice**
>
> This repository serves as the executable verification companion for a manuscript currently under peer review. Because the manuscript has not yet been formally accepted, the core simulation and control modules (`engine/icfcvc_engine/`) are packaged in **compiled, binary-protected form** (supporting Python 3.11 on Windows `x86_64`, Linux `x86_64`, macOS Apple Silicon `arm64`, and macOS Intel `x86_64`).
>
> Reviewers can directly run all verification scripts in `scripts/` to execute **genuine live time-domain simulations**, reproduce every quantitative benchmark table and validation figure, and test custom grid contingencies within the validated operating domain. **Immediately upon formal acceptance of the manuscript, the complete, unencrypted, human-readable, and fully editable source code (including all control modules, network solvers, Simulink benchmark models, and plotting utilities) will be uploaded to this repository.**

---

## 1. Research Motivation and Engineering Significance

Grid-forming (GFM) converters—such as utility-scale battery energy storage stations—play a vital role in establishing voltage and frequency support in modern power-electronics-dominated power systems. In medium-voltage cable–overhead hybrid feeders and long resistive tie corridors, elevated line resistance and low short-circuit ratios (`SCR`) create **resistive weak-grid conditions** where active and reactive power strongly cross-couple with terminal voltage magnitude and phase angle.

Because power semiconductor switches can tolerate only `1.05–1.20 pu` current for microseconds, engaging an overcurrent limiter during grid disturbances is mandatory for hardware protection. However, current clamping dynamically alters the effective output behavior of a GFM converter and introduces critical cross-scale stability challenges:

- **Device-Level Voltage–Synchronism Trade-Off**: Conventional current-limiting schemes struggle to simultaneously sustain fault-stage terminal voltage and preserve post-clearance large-signal synchronization across resistive weak feeders, shrinking the post-fault domain of attraction (`DOA`) under combined deep voltage sags and phase jumps.
- **Discrete Switching-Stage Stability Boundaries**: Sampling delays, modulation ceilings, and LCL filter dynamics introduce post-fault recovery boundaries and high-gain foldback oscillations that are overlooked by simplified quasi-static average-value models.
- **System-Level Multi-Machine Interactions**: Across weak resistive tie corridors in multi-machine power networks, converter current-limiting trajectories directly shape corridor voltage retention, active synchronizing power delivery, and electromechanical rotor-angle swings of neighboring synchronous generators (`SGs`).

This verification package provides an end-to-end cross-scale evaluation suite—spanning **10-kHz full-order LCL–PWM switching electromagnetic transient (`EMT`) simulations**, **robustness stress audits**, and **10-machine 39-bus multi-machine network studies**—to substantiate the reported large-signal security boundaries and ride-through performance gains.

---

## 2. Summary of Key Validation Results

### 2.1 Device-Level Full-Order Switching EMT Benchmarks (`T01–T12`)

Across twelve orthogonal weak-grid contingencies (`SCR` $\in [1.15, 2.15]$, `X/R` $\in [0.85, 4.00]$, sag residual voltages `0.12–0.22 pu`, and phase jumps `9°–21°`), every contingency is evaluated under four simultaneous security criteria: discrete inner-loop spectral stability, instantaneous overcurrent ceiling (`<= 1.26 pu` including switching ripple), transient angle bound (`< 120°`), and sustained post-fault in-band dwell (`>= 20 ms` within `±5%` voltage and `±7°` angle).

| Strategy | Safe Pass | Mean Retention | Effective Area $A_\lambda$ | Peak Current (pu) | 95th-Pct Angle ($^\circ$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Circular clipping | 7 / 12 | 0.609 | 0.3553 | 1.243 | 108.5 |
| AVZ | 3 / 12 | 0.778 | 0.1945 | 1.259 | 50.4 |
| Cross-forming | 2 / 12 | 0.537 | 0.0896 | 1.310 | 156.0 |
| Decoupled scalar | 3 / 12 | 0.764 | 0.1909 | 1.252 | 51.0 |
| Ablation variant | 9 / 12 | 0.676 | 0.5069 | 1.253 | 52.8 |
| **ICF-CVC (Preset A)** | **10 / 12** | **0.686** | **0.5714** | **1.253** | **51.4** |
| **ICF-CVC (Preset B, out-of-sample)** | **10 / 12** | **0.686** | **0.5712** | **1.253** | **52.8** |

- **Coverage Frontier & Operating Area Expansion**: `ICF-CVC` dominates all benchmark limiters across retention thresholds `u in [0.50, 0.73]`, expanding the joint effective operating area $A_\lambda$ by **`+60.8%`** over circular clipping and **`+193.8%`** over adaptive virtual impedance (`AVZ`), while expanding the 3D post-fault `DOA` volume at `SCR = 1.2, X/R = 0.85` to **`92.3%`** (`5.8x` over circular clipping and `8.5x` over cross-forming).
- **Sampled Switching-Loop Foldback Boundary**: Sweeping the operating feedback level on marginal contingency `T06` confirms a preferred operating interval with `26.2–34.2 ms` post-fault in-band dwell and a **`32.4%` reduction** in tail peak-to-peak voltage ripple (`0.190 -> 0.128 pu`), whereas excessive feedback triggers sampled-loop foldback (`5.5–6.1 ms` dwell).

<p align="center">
  <img src="figures/fig_01_coverage_frontier.png" width="48%" alt="Voltage-retention coverage frontier" />
  <img src="figures/fig_07_3d_doa_volumes.png" width="48%" alt="3D post-fault DOA volumes" />
</p>
<p align="center">
  <img src="figures/fig_02_postfault_dwell_foldback.png" width="48%" alt="Post-fault dwell and tail ripple sweep" />
  <img src="figures/fig_08_sampled_loop_bode.png" width="48%" alt="10-kHz sampled loop Bode phase-margin response" />
</p>

---

### 2.2 Parameter Mismatch, Sensor Noise, and Solver-Independent Fidelity

- **Cross-Solver Switching Fidelity**: Full-bridge MATLAB/Simulink EMT waveforms and the discrete state-space switching solver agree within **`0.0017–0.0035 pu`** voltage RMSE and **`0.099°–0.188°`** angle RMSE across `SCR in [1.15, 2.15]`.
- **Perturbation Stress Tests**: Under severe initial feeder parameter mismatch (`+80% R, -50% X`) and `0.5%–1.5%` Gaussian measurement noise, `ICF-CVC` consistently sustains **`11 / 12`** short-window recoveries with $A_\lambda \in [0.659, 0.678]$, while maintaining bounded trajectories under sensing delays up to `5 ms`.

| Perturbation Stress Condition | Safe Pass | Effective Area $A_\lambda$ | Key Diagnostic Metric |
| :--- | :---: | :---: | :--- |
| Parameter mismatch (`+45% R, -38% X`) | 11 / 12 | 0.6686 | Steady angle offset `8.6°` |
| Parameter mismatch (`+80% R, -50% X`) | 11 / 12 | 0.6779 | Steady angle offset `12.3°` |
| Gaussian sensor noise (`0.5%`) | 11 / 12 | 0.6586 | Steady angle offset `20.3°` |
| Gaussian sensor noise (`1.5%`) | 11 / 12 | 0.6649 | 95th-pct angle `27.5°` |
| Sensing delay sweep (`0 -> 5 ms`) | Bounded | — | `T06` peak angle `16.8° -> 51.3°` |

<p align="center">
  <img src="figures/fig_09_simulink_emt_verification.png" width="48%" alt="MATLAB/Simulink vs state-space EMT verification" />
  <img src="figures/fig_03_robustness_stress_audit.png" width="48%" alt="Robustness stress audit" />
</p>

---

### 2.3 Multi-Machine 10-Machine 39-Bus Network Validation

System-level transient interactions are evaluated by replacing the synchronous unit at Bus 30 in the 10-machine 39-bus benchmark network with a `300-MVA` GFM converter station across **Scenario A (Strong Interconnection, 16 contingencies, `SCR_eff = 15.05`)** and **Scenario B (Resistive Weak Tie Corridor, 12 bolted contingencies, `SCR_eff = 1.57, X/R = 1.38`)**.

| Strategy | Scenario A Pass | Scenario A $A_\lambda$ | Scenario B Pass | Scenario B $\bar{V}_{30}$ (pu) | Scenario B $\|\delta_v\|_{\text{end}}$ ($^\circ$) | Scenario B $A_\lambda$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| P-priority | 15 / 16 | 0.7380 | 7 / 12 | 0.6666 | 1.95 | 0.4005 |
| Ablation variant | 15 / 16 | 0.7653 | 8 / 12 | 0.8033 | 2.05 | 0.5155 |
| Circular clipping | 15 / 16 | 0.7632 | 8 / 12 | 0.8171 | 2.02 | 0.5242 |
| Q-priority | 15 / 16 | 0.7663 | 8 / 12 | 0.8251 | 2.00 | 0.5295 |
| **ICF-CVC** | **15 / 16** | **0.7656** | **8 / 12** | **0.8266** | **1.97** | **0.5297** |

- **Elimination of Active-Power Collapse & Near-Tie Swing Reduction**: During a `200-ms` bolted fault at Bus 2 in Scenario B, `P-priority` suffers severe voltage collapse (`0.459 pu`), depressing active power to `0.10 pu` and provoking a `93.9°` clearing angle spike (and pole-slipping on `0.12-s` Bus-2 and `0.28-s` Bus-25 faults). `Q-priority` restores voltage but doubles peak converter angle to `19.0°`. `ICF-CVC` sustains `0.755 pu` terminal voltage and `0.88 pu` synchronizing power, **cutting peak converter angle by `49.0%` down to `9.7°`** while narrowing the nine-SG first-swing rotor-spread peak from `38.8°` to **`37.7°`**.
- **Spatial Electrical-Distance Dominance**: Within the active current-saturation zone at near-corridor Buses 2 and 25, `ICF-CVC` achieves simultaneous improvements in corridor fault voltage (`0.826 pu` at Bus 25) and peak angle (`3.88°`, **`-34.4%`** vs `Q-priority`), whereas remote faults at Buses 3 and 16 remain below `I_max` and converge across all strategies.

<p align="center">
  <img src="figures/fig_04_network39_angle_swing.png" width="32%" alt="39-bus converter angle swing" />
  <img src="figures/fig_05_network39_power_and_sg_spread.png" width="32%" alt="39-bus active power and 9-SG spread" />
  <img src="figures/fig_06_network39_spatial_corridor.png" width="32%" alt="39-bus spatial corridor profile" />
</p>

---

## 3. Repository Structure and Quick Verification Guide

```text
GFM-ICF-CVC-Review/
├── README.md                              # Overview, validation results, and reproduction guide
├── LICENSE_REVIEW_NOTICE.txt              # Peer-review usage and post-acceptance release notice
├── requirements.txt                       # Minimal Python 3.11 dependencies
├── engine/
│   ├── icfcvc_engine/                     # Binary-protected single-converter & 39-bus simulation engine
│   └── pyarmor_runtime_000000/            # Cross-platform native runtime (Win / Linux / macOS)
├── matlab/
│   ├── icfcvc_sim_step.p                  # Binary-protected MATLAB R2022a+ Simulink plant step module
│   ├── exogenous_noise_seed17.csv         # Synchronized exogenous sensor-noise sequence
│   └── run_simulink_verification.m        # Builds & simulates the 2-us fixed-step Simulink EMT model
├── scripts/
│   ├── run_quick_verification.py          # ~1.5 min live verification of device EMT & 39-bus benchmarks
│   ├── reproduce_device_benchmarks.py     # Full 84-run switching EMT benchmark + 96-run grid & dwell sweeps
│   ├── reproduce_doa_bode_simulink.py     # Live 3,120-run 3D DOA scan, Bode margins & Simulink EMT RMSE
│   ├── reproduce_robustness_audit.py      # Live parameter-mismatch, sensor-noise & delay stress tests
│   ├── reproduce_network_benchmarks.py    # Live 140-run 39-bus strong/weak-tie benchmarks & Bus-2 waveforms
│   └── reproduce_result_figures.py        # Regenerates all 9 validation figures from simulation outputs
├── results/                               # Reference benchmark CSVs for automated deviation checks
└── figures/                               # Validation result figures generated by reproduce_result_figures.py
```

### 3.1 Environment Setup

The pre-compiled cross-platform verification runtime requires **Python 3.11** (`Windows x86_64`, `Linux x86_64`, `macOS arm64`, or `macOS x86_64`) and standard scientific packages:

```bash
pip install -r requirements.txt
```

### 3.2 Step-by-Step Live Reproduction

1. **Quick End-to-End Live Smoke Verification (about 1.5 minutes on a 8-core laptop)**  
   Runs live switching EMT spot checks (`T06`, `T10`), all `28` contingencies (`140` multi-machine runs) in the 10-machine 39-bus network, and the `200-ms` Bus-2 bolted-fault electromechanical simulation, automatically verifying numerical agreement against archived benchmarks:
   ```bash
   python scripts/run_quick_verification.py
   ```

2. **Full Device-Level Switching EMT Suite (`T01–T12`)**  
   Re-computes all `84` full-order 10-kHz LCL–PWM switching EMT runs (`12` contingencies $\times$ `7` strategies), plus optional `96`-run operating-grid and `T06` post-fault dwell sweeps:
   ```bash
   python scripts/reproduce_device_benchmarks.py --with-operating-grid --with-dwell-sweep
   ```

3. **3D Post-Fault DOA Volume, Sampled-Loop Bode Phase Margins & Simulink Cross-Solver RMSE**  
   Re-computes all `3,120` initial-state post-fault `DOA` trajectories (`92.3%` vs `15.9%` vs `10.9%`), the `10-kHz` sampled Bode phase-margin curve (`77.5° -> 48.1°`) with discrete LCL Lyapunov certification (`rho < 1`), and the `SCR in [1.15, 2.15]` cross-solver switching EMT comparison (`0.0017–0.0035 pu` voltage RMSE). If MATLAB/Simulink is installed locally, pass `--run-matlab-simulink` to also execute `matlab/run_simulink_verification.m` on the protected `icfcvc_sim_step.p` module live:
   ```bash
   python scripts/reproduce_doa_bode_simulink.py
   # Optional (if MATLAB R2022a+ & Simulink are installed locally):
   python scripts/reproduce_doa_bode_simulink.py --run-matlab-simulink
   ```

4. **Parameter Mismatch, Sensor Noise, and Delay Stress Suite**  
   ```bash
   python scripts/reproduce_robustness_audit.py
   ```

5. **Multi-Machine 10-Machine 39-Bus Strong & Weak-Tie Benchmarks**  
   ```bash
   python scripts/reproduce_network_benchmarks.py
   ```

6. **Regenerate All 9 Validation Figures from Simulation Outputs**  
   ```bash
   python scripts/reproduce_result_figures.py
   ```

### 3.3 Custom Disturbance Testing (Verifying Live Time-Domain Execution)

To confirm that the protected engine performs genuine time-domain numerical integration rather than replaying static tables, reviewers can evaluate arbitrary grid disturbances (`0.8 <= scr <= 5.0`, `0.3 <= xr <= 12.0`, `0.0 <= fault_voltage <= 0.9`) directly from Python:

```python
import sys
sys.path.insert(0, "engine")
import icfcvc_engine as eng

summary, trace = eng.run_custom_device_contingency(
    scr=1.35,
    xr=1.10,
    fault_voltage=0.18,
    fault_angle_deg=16.0,
    strategy="icf_cvc_preset_a",
    return_trace=True,
)
print(summary)
print(trace.head())
```

---

## 4. Code Availability and Post-Acceptance Release Commitment

To protect unpublished methodological details while the manuscript is undergoing peer review, the internal implementation modules under `engine/icfcvc_engine/` are distributed as compiled binary packages during the review stage. **Upon formal acceptance of the manuscript, we will immediately replace the binary-protected engine in this repository with the complete, unencrypted, human-readable, and editable source code, together with the full MATLAB/Simulink models and parameter-design scripts.**
