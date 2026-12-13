# ESC for NREL 5-MW Wind Turbine (Region II MPPT)

Simulated comparison of perturbation-based **Extremum-Seeking Control (ESC)** vs. conventional **Optimal Torque Control (OTC)** on a nonlinear one-mass NREL 5-MW turbine under aerodynamic $C_p(\lambda)$ mismatch, Kaimal turbulence, and measurement noise. All data are simulated.

## Folder Structure & Files

```
.
├── run_all.py                  # Master script: runs all 70 sims, CSVs, figures, MP4/GIF
├── requirements.txt            # Python dependencies
├── PLAN.md                     # Equations, tuning choices, scenario matrix, limitations
├── README.md                   # This file
├── refs/
│   ├── Cp_Ct_Cq.NREL5MW.txt    # ROSCO NREL 5-MW Cp/Ct/Cq table (beta=0 slice used)
│   └── EQUATION_CHECK.md       # Cross-check table tracing every equation/param to refs
├── src/
│   ├── __init__.py             # Package marker
│   ├── cp_models.py            # ROSCO table loader, Slootweg Cp fit, 3 mismatch curves
│   ├── plant.py                # NREL 5-MW params, one-mass ODE, RK4, actuator limits
│   ├── wind.py                 # Step, ramp, IEC Kaimal FFT wind + Gaussian sensor noise
│   ├── controllers.py          # OTC baseline, inertia-compensated ESC, closed-loop runner
│   ├── metrics.py              # Energy, MPPT loss, conv. time, torque TV/std, violations
│   ├── plots.py                # Generates figures fig01–fig07 in results/figures/
│   └── animate.py              # Generates side-by-side MP4, GIF, and still fig08
├── tests/
│   ├── plant_check.py          # Verifies Cp fit and open-loop Region II power curve
│   ├── wind_check.py           # Verifies Kaimal L_u, variance, PSD, and noise stds
│   └── controller_check.py     # Quick ESC vs. OTC sanity check across wind/mismatch
├── results/
│   ├── tables/                 # CSVs: cp_fit_summary, metrics_summary, sensitivity_summary
│   ├── figures/                # PNG plots (fig01–fig08) used in report and slides
│   └── animations/             # Mandatory MP4 + GIF side-by-side turbine animations
└── docs/
    ├── build_report.py         # Builds .docx report directly from CSVs and figures
    ├── build_slides.py         # Builds .pptx deck with embedded plots and GIF
    ├── KON447_Term_Project_Report.docx
    └── KON447_Term_Project_Slides.pptx
```

## How to Reproduce

```bash
pip install -r requirements.txt

# 1. Run unit/sanity checks
python3 tests/plant_check.py
python3 tests/wind_check.py
python3 tests/controller_check.py

# 2. Reproduce all tables, figures, and animations (fixed seeds)
python3 run_all.py

# 3. Rebuild Word report and PowerPoint deck from generated CSVs/figures
python3 docs/build_report.py
python3 docs/build_slides.py
```

## Libraries Used
- Core simulation & plotting: `numpy`, `scipy`, `matplotlib`, `Pillow` (plus system `ffmpeg` for MP4). No control toolboxes or Simulink.
- Deliverable generation: `python-docx`, `python-pptx`.
