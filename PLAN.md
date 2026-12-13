# Project Plan — ESC for NREL 5-MW Wind Turbine (Region II)

## 1. Plant & Aerodynamic Models
- **Dynamics:** One-mass rotor-side model $J\dot{\omega} = T_{\text{aero}} - N T_g$, $\lambda = \omega R/v$, $\beta = 0^\circ$, RK4 integration ($\Delta t = 0.05\text{ s}$).
- **NREL 5-MW parameters (Jonkman et al., 2009):** $R=63\text{ m}$, $N=97$, $\rho=1.225\text{ kg/m}^3$, $J=4.047\times 10^7\text{ kg}\cdot\text{m}^2$, $\eta_g=0.944$, $\omega \in [6.9, 12.1]\text{ rpm}$, $T_g \in [0, 47{,}402.91]\text{ N}\cdot\text{m}$, $|\dot{T}_g| \le 15{,}000\text{ N}\cdot\text{m/s}$.
- **Nominal $C_p(\lambda)$:** Slootweg/Heier exponential form fitted via nonlinear least squares to the $\beta = 0^\circ$ slice of `refs/Cp_Ct_Cq.NREL5MW.txt` ($C_{p,\max} \approx 0.466$ at $\lambda_{\text{opt}} \approx 7.5$).
- **Perturbed ("True") $C_p(\lambda)$ mismatch levels:**
  1. `none` (0% mismatch): true = nominal.
  2. `moderate`: $\lambda_{\text{opt}}$ shifted by $+12\%$ (e.g., $\lambda \to \lambda/1.12$), peak scaled by $0.92$ (blade fouling/erosion).
  3. `large`: $\lambda_{\text{opt}}$ shifted by $-18\%$ ($\lambda \to \lambda/0.82$), peak scaled by $0.85$, sharper roll-off.

## 2. Controllers
- **Baseline OTC:** $T_g = K_{\text{opt,nom}}\omega_g^2$ using nominal $C_p$, with torque saturation and rate limiting.
- **ESC:** Perturbation-based ESC acting on torque gain $K$ (normalized around an initial guess $K_0$, never using true $\lambda_{\text{opt}}, C_{p,\max}, K_{\text{opt}}$).
  - *Why control $K$ instead of $T_g$ directly?* Because $T_g = K\omega_g^2$ automatically tracks wind-speed changes in Region II without requiring ESC to chase every wind gust; ESC only needs to adapt $K$ to the true aerodynamic optimum.
  - *Time-scale separation:* Rotor time constant $\tau_r \approx 10\text{–}20\text{ s}$ at $v=7\text{–}9\text{ m/s}$ $\Rightarrow$ dither period $T_d \approx 60\text{–}80\text{ s}$ ($\omega_d \approx 0.08\text{–}0.10\text{ rad/s}$), HPF $\omega_h < \omega_d$, LPF $\omega_l < \omega_d$, slow integral gain $k$.
  - **Sensitivity study:** Grid over adaptation gain $k$ and dither amplitude $a$ (speed of convergence vs. steady-state ripple/energy loss).

## 3. Scenarios (Wind, Noise, Mismatch)
- **Wind profiles (all in Region II, $v \in [5, 11]\text{ m/s}$):**
  1. Step: $7 \to 9\text{ m/s}$ at $t = 200\text{ s}$ ($T = 1200\text{ s}$).
  2. Ramp: $6 \to 10\text{ m/s}$ linear ramp ($T = 1200\text{ s}$).
  3. Turbulent (Kaimal, IEC 61400-1): $\bar{v} = 8.0\text{ m/s}$, $\text{TI} = 12\%$, $L_1 = 340.2\text{ m}$, fixed seed (`42`), $T = 1200\text{ s}$.
- **Measurement noise (Gaussian on $\omega$ and $P$):** Low ($\sigma_\omega = 0.002\text{ rad/s}$, $\sigma_P = 5\text{ kW}$) and High ($\sigma_\omega = 0.01\text{ rad/s}$, $\sigma_P = 25\text{ kW}$), plus noiseless reference.

## 4. File Layout
- `src/cp_models.py` — ROSCO table loader, Slootweg fit, perturbed true $C_p$ models.
- `src/plant.py` — NREL 5-MW parameters, one-mass ODE + RK4, actuator limits & violation counter.
- `src/wind.py` — Step, ramp, Kaimal spectral synthesis, measurement noise.
- `src/controllers.py` — Baseline OTC and perturbation-based ESC.
- `src/metrics.py` — Energy, ideal MPPT loss, convergence time (2% band), torque TV & std($\dot{T}_g$), RMS $\lambda$ error, constraint violations.
- `src/plots.py` — All report/slide figures.
- `src/animate.py` — Mandatory side-by-side ESC vs. OTC physical animation (MP4 + GIF).
- `run_all.py` — Reproduces all CSVs, figures, and animations with fixed seeds.
- `docs/build_report.py`, `docs/build_slides.py` — Generate `.docx` report and `.pptx` deck from CSVs/figures.
- `README.md` — Short guide to folder layout, every file, and reproduction steps.

## 5. Remaining Limitations
- **Single-realization turbulence bias:** Under high Kaimal turbulence ($\text{TI} = 12\%$), finite-horizon $v^3$ fluctuations near $\omega_d = 0.18\text{ rad/s}$ inject a realization-dependent bias into the demodulator (causing $-3.02\%$ on `moderate` mismatch while gaining $+1.38\%$ on `large`). Multi-seed ensemble averaging or longer horizons would quantify expected gain.
- **Region II one-mass model only:** Fixed pitch ($\beta = 0^\circ$), rigid drivetrain, no tower/blade aeroelastic modes, and no Region $2\frac{1}{2}$/3 pitch transition (causing $7.0\%$ rotor-speed overspeed excursions above $12.1\text{ rpm}$ when tracking shifted $\lambda^* = 9.04$ at $v = 9\text{ m/s}$).
- **Unfiltered speed measurement in $T_g = K\omega_g^2$:** Under high speed noise ($\sigma_\omega = 0.01\text{ rad/s}$), both OTC and ESC trigger $\sim 12\text{–}15\%$ torque-rate limit activations; adding a generator-speed low-pass filter (Jonkman et al., 2009, Sec. 7.1) would reduce torque chatter.
- **No formal stability proof:** All results are from numerical simulations; no closed-loop stability guarantees are claimed from simulations alone.
