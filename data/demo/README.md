# Demonstration and Verification Test Datasets: PG-SBD Designer

**Project Title:** *Physics-Guided ML Surrogate and Inverse Design Framework for Power Semiconductor Devices*  
**Device Reference Vehicle:** Vertical $\beta\text{-Ga}_2\text{O}_3$ Schottky Barrier Diode (SBD)  
**Package Version:** `1.0.0` (Comprehensive Academic Demonstration Release)  
**Manifest:** [`demo_manifest.json`](file:///c:/Users/T14%20GEN%203/Desktop/Major%20Project/data/demo/demo_manifest.json)

---

## 1. Overview and Purpose

This directory (`data/demo/`) contains a complete, verified collection of reproducible test inputs and expected outputs designed specifically for live demonstrations and academic evaluations. 

Every test case in this package has been executed directly against the live, trained physics-guided surrogate ensemble, the 9-start normalized L-BFGS-B reverse parameter recovery engine, and the dual-engine multi-objective inverse synthesizer (NSGA-II and Sobol+Adam). All numbers, figures of merit, and curves in this directory represent actual model outputs—**zero fabricated metrics, zero NaNs, and zero unverified claims**.

```
data/demo/
├── README.md                                # Comprehensive test dataset guide (this document)
├── demo_manifest.json                       # Machine-readable package inventory & metadata
├── forward/
│   ├── forward_test_cases.json              # 8 structured API payloads for Forward Prediction
│   └── forward_test_cases.csv               # Tabular overview of inputs & extracted metrics
├── reverse/
│   ├── reverse_test_cases.json              # 6 Reverse Mode test cases with ground-truth
│   ├── reverse_test_cases.csv               # Recovery errors, uncertainties, & execution times
│   └── reverse_iv_curves.csv                # Complete 52-point I-V curves for all 6 test cases
├── design/
│   ├── design_test_cases.json               # 6 Design Mode scenarios with targets & tolerances
│   └── design_test_cases.csv                # Top candidates, synthesized parameters, & verdicts
└── expected_outputs/
    ├── forward_expected_outputs.json        # Full PredictResponse JSON for FWD-01 to FWD-08
    ├── reverse_expected_outputs.json        # Full ReverseResponse JSON for REV-01 to REV-06
    └── design_expected_outputs.json         # Full DesignResponse JSON for DSG-01 to DSG-06
```

---

## 2. Scientific Evidence Classification Framework

In accordance with strict academic research integrity, all variables, predictions, and extracted parameters are tagged with transparent evidence tiers:

| Evidence Tier | Scope & Definition | Examples in Test Suite |
| :--- | :--- | :--- |
| **`tcad_validated`** | Interpolated within the verified Sentaurus TCAD parameter box ($\text{WF} \in [4.99, 5.19]\,\text{eV}$, $T \in [300, 500]\,\text{K}$, $t_D = 9.0\,\mu\text{m}$, $N_{\text{net}} = 6.0\times 10^{15}\,\text{cm}^{-3}$). Passes rigorous train/val/test data leakage checks. | All Forward ($I\text{--}V$, $V_o$, $SS$, $R_{\text{on,sp}}$) and Reverse Mode recoveries. |
| **`physics_extrapolated`** | Evaluated outside the sampled TCAD grid via calibrated physical equations (thermionic emission, drift continuity, incomplete donor ionization, area scaling). | Structural synthesis of $t_D$, $N_{\text{net}}$, and anode diameter $d$ in Design Mode. |
| **`analytic_unvalidated`** | Closed-form 1-D parallel-plane impact ionization breakdown calculation assuming an unvalidated 50% termination efficiency ($\eta_{\text{term}} = 0.5$). | Breakdown voltage ($V_{\text{br}}$) and Baliga's FOM ($\text{BFOM}$). Not fabricated as experimental. |

> **Mandatory Honesty Disclaimer:**  
> *Research prototype trained on TCAD simulation data. Not validated for fabrication or experimental device design.*

---

## 3. Forward Prediction Workbench (`data/demo/forward/`)

### 3.1 Input Parameters and Allowed Domain

- **Anode Work Function ($\text{WF}$):** Range $[4.990, 5.190]\,\text{eV}$, step $0.001\,\text{eV}$. Governs Schottky barrier height: $\Phi_B = \text{WF} - \chi_s$ (where $\chi_s = 3.984\,\text{eV}$).
- **Lattice Temperature ($T$):** Range $[300.0, 500.0]\,\text{K}$ ($27^\circ\text{C}$ to $227^\circ\text{C}$), step $1\,\text{K}$. Governs thermal voltage $V_t = k_B T / q$ and thermionic saturation current.
- **Voltage Grid ($V$):** 52 uniformly spaced points from $0.0\,\text{V}$ to $4.0\,\text{V}$ ($\Delta V \approx 78.4\,\text{mV}$).

### 3.2 Test Cases Catalog

| Test ID | Case Name | WF ($\text{eV}$) | $T$ ($\text{K}$) | Turn-on $V_o$ | $R_{\text{on,sp}}$ ($\text{m}\Omega\cdot\text{cm}^2$) | $SS$ ($\text{mV/dec}$) | $I_{\text{on}}@4\text{V}$ ($\text{A}$) | Scientific Demonstration Focus |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`FWD-01`** | Nominal Room-Temp Baseline | **5.050** | **300.0** | 0.6206 V | 6.58 | 64.08 | 0.123 A | Standard laboratory baseline; pristine thermionic knee with near-zero $\pm 2\sigma$ uncertainty. |
| **`FWD-02`** | Low-Temperature Bound | **5.090** | **300.0** | 0.6617 V | 6.61 | 64.56 | 0.122 A | Steepest subthreshold swing ($64.56\,\text{mV/dec}$), suppressed reverse leakage floor ($10^{-14}\,\text{A}$). |
| **`FWD-03`** | High-Temperature Bound | **5.090** | **500.0** | 0.3510 V | 9.69 | 107.44 | 0.068 A | Severe thermal broadening; $V_o$ shifts left by $310\,\text{mV}$; series resistance increases with temperature. |
| **`FWD-04`** | Low Work-Function Contact | **5.000** | **350.0** | 0.4937 V | 7.18 | 74.74 | 0.107 A | Simulates Ti contact; early forward conduction onset reduces forward voltage drop ($V_F$). |
| **`FWD-05`** | High Work-Function Contact | **5.180** | **350.0** | 0.6731 V | 6.81 | 74.49 | 0.102 A | Simulates Pt contact; elevated barrier suppresses off-state leakage; delayed turn-on ($0.673\,\text{V}$). |
| **`FWD-06`** | Corner Boundary (Min WF, Min T) | **4.990** | **300.0** | 0.5597 V | 6.51 | 63.40 | 0.125 A | Rigorous coordinate corner test; verifies strict physical monotonicity without numerical divergence. |
| **`FWD-07`** | Corner Boundary (Max WF, Max T) | **5.190** | **500.0** | 0.4517 V | 9.71 | 107.22 | 0.067 A | Simultaneous maximum thermal excitation and barrier height; proves model stability across extremes. |
| **`FWD-08`** | Automotive Inverter Operating Point | **5.140** | **425.0** | 0.5185 V | 8.14 | 91.11 | 0.083 A | Simulates EV powertrain under-hood load ($152^\circ\text{C}$); demonstrates dynamic figures of merit. |

---

## 4. Reverse Mode Workbench (`data/demo/reverse/`)

### 4.1 Inverse Parameter Recovery Methodology

The reverse engine recovers unknown physical parameters $(\text{WF}, T)$ from arbitrary forward $I\text{--}V$ curves by executing a 9-start normalized L-BFGS-B optimization minimizing log-current profile error and subthreshold figures of merit:
$$\mathcal{L}(\text{WF}, T) = \frac{1}{N} \sum_{k=1}^N \left| \log_{10} I_{\text{meas}}(V_k) - \log_{10} I_{\text{pred}}(V_k; \text{WF}, T) \right| + w_{\text{fom}} \cdot \mathcal{L}_{\text{fom}}$$

### 4.2 Test Cases & Measured Accuracy

| Test ID | Case Description | Noise | True WF / $T$ | Recovered WF / $T$ | $\Delta\text{WF}$ | $\Delta T$ | MAE (dec) | Status & Warnings | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`REV-01`** | Held-Out Clean Curve (Preset B) | 0% | 5.050 eV / 380.0 K | 5.0499 eV / 379.95 K | **0.0001 eV** | **0.05 K** | 0.0001 | `met` (no warnings) | 3.8 s |
| **`REV-02`** | 1% Laboratory Noise (SMU) | 1% | 5.080 eV / 350.0 K | 5.0802 eV / 350.06 K | **0.0002 eV** | **0.06 K** | 0.0027 | `met` (no warnings) | 1.8 s |
| **`REV-03`** | 5% Severe Experimental Noise | 5% | 5.120 eV / 400.0 K | 5.1186 eV / 400.34 K | **0.0014 eV** | **0.34 K** | 0.0215 | `met` (no warnings) | 3.1 s |
| **`REV-04`** | Low Barrier Contact Variant | 0% | 5.010 eV / 330.0 K | 5.0098 eV / 329.85 K | **0.0002 eV** | **0.15 K** | 0.0004 | `met` (no warnings) | 2.5 s |
| **`REV-05`** | High-Temperature Leakage Variant | 0% | 5.150 eV / 460.0 K | 5.1499 eV / 459.91 K | **0.0001 eV** | **0.09 K** | 0.0002 | `met` (no warnings) | 3.8 s |
| **`REV-06`** | Coordinate Boundary Warning | 0% | 4.992 eV / 302.0 K | 4.9920 eV / 301.99 K | **0.0000 eV** | **0.01 K** | 0.0001 | `met` · **2 Boundary Warnings Fired** | 3.4 s |

> **Copy-Paste 52-Point Curves:**  
> The complete numerical voltage-current columns for all 6 reverse cases are stored in [`reverse_iv_curves.csv`](file:///c:/Users/T14%20GEN%203/Desktop/Major%20Project/data/demo/reverse/reverse_iv_curves.csv). Any column can be copied and pasted directly into the Reverse Mode text area.

---

## 5. Design Mode Workbench (`data/demo/design/`)

### 5.1 Multi-Objective Optimization Problem

The synthesis engine optimizes 5 physical parameters $[ \text{WF}, T, t_D, N_{\text{net}}, d ]$ across competitive objectives:
$$\min \left[ -V_{\text{br}}(\mathbf{x}), \, R_{\text{on,sp}}(\mathbf{x}), \, V_o(\mathbf{x}), \, -I_{\text{on}}(\mathbf{x}) \right]$$

### 5.2 Scenarios, Synthesized Parameters, and Verified Verdicts

| Scenario ID | Name & Target Specs | Solver | Target $V_{\text{br}}$ / $R_{\text{on,sp}}$ | Achieved $V_{\text{br}}$ / $R_{\text{on,sp}}$ | Synthesized Structure | Verdict | Key Observation for Panel |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DSG-01`** | **1.2 kV Power Rectifier** (Preset 1) | NSGA-II | $\ge 1200\,\text{V}$ / $\le 10.0\,\text{m}\Omega\cdot\text{cm}^2$ | **1591.5 V** / **0.39 $\text{m}\Omega\cdot\text{cm}^2$** | $t_D=5.94\,\mu\text{m}$, $N_{\text{net}}=4.91\times 10^{16}$, $d=485\,\mu\text{m}$ | `met` | Optimal EV onboard charger design; hyperbola frontier in Pareto plot. |
| **`DSG-02`** | **600 V Fast-Switching** (Preset 2) | NSGA-II | $\ge 600\,\text{V}$ / $\le 3.5\,\text{m}\Omega\cdot\text{cm}^2$ | **1657.0 V** / **0.44 $\text{m}\Omega\cdot\text{cm}^2$** | $t_D=5.32\,\mu\text{m}$, $N_{\text{net}}=3.68\times 10^{16}$, $d=500\,\mu\text{m}$ | `met` | Ultra-low conduction loss; thin drift layer visible in SVG cross-section. |
| **`DSG-03`** | **2.5 kV Heavy-Duty** (Preset 3) | NSGA-II | $\ge 2500\,\text{V}$ / $\le 25.0\,\text{m}\Omega\cdot\text{cm}^2$ | **4427.5 V** / **2.71 $\text{m}\Omega\cdot\text{cm}^2$** | $t_D=14.69\,\mu\text{m}$, $N_{\text{net}}=1.48\times 10^{16}$, $d=493\,\mu\text{m}$ | `met` | Grid-tie inverter; thick drift region prevents punch-through. |
| **`DSG-04`** | **Algorithm Comparison: Sobol+Adam** | Gradient | $\ge 1200\,\text{V}$ / $\le 10.0\,\text{m}\Omega\cdot\text{cm}^2$ | **2203.8 V** / **0.71 $\text{m}\Omega\cdot\text{cm}^2$** | $t_D=8.65\,\mu\text{m}$, $N_{\text{net}}=3.71\times 10^{16}$, $d=448\,\mu\text{m}$ | `met` | Demonstrates solver selection: 256 quasi-random starts with Adam local refinement. |
| **`DSG-05`** | **Aggressive Trade-Off** | Gradient | $\ge 1150\,\text{V}$ / $\le 0.18\,\text{m}\Omega\cdot\text{cm}^2$ | **995.3 V** / **0.19 $\text{m}\Omega\cdot\text{cm}^2$** | $t_D=3.00\,\mu\text{m}$, $N_{\text{net}}=5.01\times 10^{16}$, $d=351\,\mu\text{m}$ | `compromise` | 13.4% error triggers **yellow COMPROMISE** badge; transparently warns of trade-off. |
| **`DSG-06`** | **Physically Infeasible Target** | NSGA-II | $\ge 4800\,\text{V}$ / $\le 1.5\,\text{m}\Omega\cdot\text{cm}^2$ | **2548.0 V** / **0.92 $\text{m}\Omega\cdot\text{cm}^2$** | Violates unipolar Baliga limit | `infeasible` | Triggers **red INFEASIBLE** badge; protects engineers from hallucinated designs. |

---

## 6. How to Reproduce All Demonstration Data

To re-run the entire inference and synthesis pipeline from a clean environment and overwrite all files with newly measured values:

```bash
# Activate the Python virtual environment
.venv\Scripts\activate

# Execute the automated generator
python scripts/generate_demo_data.py
```

Execution runtime: **~25–35 seconds** total for all 20 test cases, including all 9-start inverse optimizations and 25-generation evolutionary Pareto searches.
