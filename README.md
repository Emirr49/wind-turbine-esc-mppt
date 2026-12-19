# KON 447 Data-Driven Control Systems — Term Project

**Data-Driven Aerodynamic Regression and Adaptive Extremum-Seeking Control of a 5-MW Wind Turbine under Turbulent Wind and Aerodynamic Uncertainty**

## Project Overview

This repository contains the complete Python implementation, validation tests, simulation outputs, physical animations, technical report (Word `.docx` and Overleaf-ready LaTeX `.tex`), and PowerPoint presentation (`.pptx`) for the KON 447 Term Project. All simulations use synthetically generated data based on the NREL 5-MW reference wind turbine in below-rated operation (Region II, fixed blade pitch $\beta = 0^\circ$).

Key components implemented from scratch without control toolboxes or Simulink:
1. **Data-Driven $C_p(\lambda)$ Modeling & Model Selection (`src/cp_models.py`):** Stratified 60/20/20 Train/Validation/Test split, training-only feature standardization, polynomial least-squares regression implemented via normal equations, bias–variance model selection ($d^* = 6$), and aerodynamic degradation models (`none`, `moderate`, `large`).
2. **Nonlinear Plant & Dynamical Free-Run Validation (`src/plant.py`):** One-mass NREL 5-MW drivetrain ODE integrated via 4th-order Runge–Kutta (RK4, $\Delta t = 0.05\text{ s}$), generator torque magnitude and rate limits, and 600-s one-step vs. free-run dynamical rollout evaluation.
3. **Wind & Sensor Noise Synthesis (`src/wind.py`):** Step, ramp, and IEC 61400-1 Kaimal turbulent wind time-series synthesis via random-phase inverse FFT, plus three Gaussian sensor-noise regimes.
4. **Baseline OTC & Adaptive ESC (`src/controllers.py`):** Conventional Optimal Torque Control ($T_g = K_{\text{opt,nom}}\hat{\omega}_{g,f}^2$) and Perturbation-Based Extremum-Seeking Control with single-pole generator-speed low-pass filtering, backward-Euler matched kinetic-energy compensation, wake-bias-invariant logarithmic normalization, and Bode-derived demodulation phase compensation.
5. **Mandatory Physical Animation (`src/animate.py`):** Side-by-side rotating three-blade rotor visualization (OTC vs. ESC) driven directly by closed-loop simulation outputs and synchronized with wind, torque-gain, tip-speed-ratio, and electrical-power histories (exported as both `.mp4` and `.gif`).

## Repository Layout

```text
term_project/
├── run_all.py                  # Master script reproducing all CSVs, figures, and animations
├── requirements.txt            # Scientific Python dependencies
├── README.md                   # Project overview and reproduction instructions
├── data/
│   └── Cp_Ct_Cq.NREL5MW.txt    # NREL 5-MW rotor aerodynamic lookup table (beta = 0 deg slice)
├── src/
│   ├── __init__.py
│   ├── cp_models.py            # Train/Val/Test split, polynomial regression, Cp uncertainty suite
│   ├── plant.py                # NREL 5-MW parameters, RK4 solver, actuator limits, free-run rollout
│   ├── wind.py                 # Step, ramp, IEC 61400-1 Kaimal wind synthesis, sensor noise
│   ├── controllers.py          # Baseline OTC, Adaptive ESC, closed-loop simulation engine
│   ├── metrics.py              # Energy, MPPT loss, 1%-band convergence time, torque TV, violations
│   ├── plots.py                # Generates figures fig01 through fig09
│   └── animate.py              # Generates side-by-side MP4, GIF, and fig10 representative frame
├── tests/
│   ├── plant_check.py          # Verifies polynomial fit, Region II power curve, and free-run rollout
│   ├── wind_check.py           # Verifies Kaimal integral length scale, PSD variance, and noise stds
│   └── controller_check.py     # Verifies closed-loop OTC vs. ESC across wind and mismatch cases
├── results/
│   ├── tables/                 # Generated CSV summary tables
│   ├── figures/                # Generated high-resolution PNG plots (fig01 - fig10)
│   └── animations/             # Mandatory physical animations (.mp4 and .gif)
└── docs/
    ├── KON447_Term_Project_Report.docx
    ├── KON447_Term_Project_Slides.pptx
    └── latex_report/           # Overleaf-ready LaTeX source and figures
```

## How to Reproduce All Results

```bash
# 1. Install numerical and plotting libraries
pip install -r requirements.txt

# 2. Run unit and dynamical verification checks
python tests/plant_check.py
python tests/wind_check.py
python tests/controller_check.py

# 3. Reproduce all simulations, CSV tables, figures (fig01-fig10), and MP4/GIF animations
python run_all.py
```

## Numerical and Plotting Libraries Used

- `numpy` (array operations, linear algebra normal equations, FFT spectral synthesis)
- `scipy` (`CubicSpline` for reference BEM table interpolation, `welch` for PSD verification)
- `matplotlib` (static plots and `FuncAnimation` physical turbine animation)
- `Pillow` and `imageio-ffmpeg` (GIF and MP4 encoding)
