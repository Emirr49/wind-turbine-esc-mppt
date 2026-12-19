"""Sanity check for Cp polynomial model selection, steady-state Region II MPPT,
and one-step vs. free-run dynamical prediction.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.cp_models import build_cp_suite
from src.plant import TurbineParams, evaluate_dynamical_rollout, k_opt_hss, rk4_step
from src.wind import generate_kaimal_wind

p = TurbineParams()
suite, stats, sweep_rows, data = build_cp_suite()
print("Selected Polynomial Cp Model:", stats)
for k in ["none", "moderate", "large"]:
    m = suite[k]
    print(f"  {k:8s}: lam_opt={m.lam_opt:.3f}, Cp_max={m.cp_max:.4f}, K_opt_hss={k_opt_hss(m, p):.4f} N*m/(rad/s)^2")

# Steady-state open-loop check across Region II winds under nominal K_opt
nom = suite["nominal"]
K_nom = k_opt_hss(nom, p)
print("\nSteady-state Region II check (nominal Cp + K_opt_nom):")
print("  v [m/s] | omega [rpm] |  lam  |  P_elec [MW] | P_ideal_elec [MW]")
for v in [6.5, 7.2, 8.0, 8.8, 9.5]:
    w = 0.85
    for _ in range(4000):
        Tg = min(K_nom * (p.N * w) ** 2, p.Tg_max)
        w = rk4_step(w, Tg, v, 0.05, nom, p)
    P_e = p.eta_g * p.N * (K_nom * (p.N * w) ** 2) * w / 1e6
    P_id = p.eta_g * 0.5 * p.rho * p.area * nom.cp_max * (v ** 3) / 1e6
    print(f"  {v:7.1f} | {w*60/(2*np.pi):11.2f} | {w*p.R/v:5.2f} | {P_e:12.3f} | {P_id:17.3f}")
    assert abs(P_e - P_id) / P_id < 1e-3

# Dynamical rollout check (one-step vs. 600-s free-run on unseen turbulent trajectory)
dt = 0.05
t_dyn = np.arange(0.0, 600.0, dt)
v_dyn = generate_kaimal_wind(t_dyn, u_hub=8.0, ti=0.10, seed=99)
Tg_dyn = 14500.0 + 3500.0 * np.sin(0.04 * t_dyn) + 1800.0 * np.cos(0.11 * t_dyn)
roll = evaluate_dynamical_rollout(nom, data["spline_ref"], t_dyn, v_dyn, Tg_dyn, p, omega_init=0.92)
print(
    f"\nDynamical Test Rollout (600 s): one-step RMSE = {roll['onestep_rmse_rpm']:.5f} rpm, "
    f"free-run RMSE = {roll['freerun_rmse_rpm']:.4f} rpm, free-run R^2 = {roll['freerun_r2']:.4f}"
)
assert roll["freerun_r2"] > 0.98
print("ALL PLANT & MODELING CHECKS PASSED")
