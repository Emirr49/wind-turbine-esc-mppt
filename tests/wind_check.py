"""Verification of wind profiles, Kaimal PSD variance, and Gaussian sensor noise."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.wind import (
    NOISE_LEVELS,
    kaimal_length_scale,
    kaimal_psd,
    generate_step_wind,
    generate_ramp_wind,
    generate_kaimal_wind,
    sample_measurement_noise,
)

dt = 0.05
t = np.arange(0.0, 1200.0, dt)

v_step = generate_step_wind(t)
v_ramp = generate_ramp_wind(t)
v_turb = generate_kaimal_wind(t, u_hub=8.1, ti=0.10, z_hub=90.0, seed=42)

L_u = kaimal_length_scale(90.0)
target_sigma = 0.10 * 8.1
emp_mean = float(np.mean(v_turb))
emp_std = float(np.std(v_turb))

print(f"Step wind: min={v_step.min():.2f}, max={v_step.max():.2f} m/s")
print(f"Ramp wind: min={v_ramp.min():.2f}, max={v_ramp.max():.2f} m/s")
print(f"Kaimal L_u (z=90m) = {L_u:.2f} m (expected 340.20 m)")
print(f"Kaimal wind: mean={emp_mean:.3f} m/s (target 8.100), std={emp_std:.3f} m/s (target {target_sigma:.3f}), range=[{v_turb.min():.2f}, {v_turb.max():.2f}]")

f = np.linspace(1e-4, 10.0, 50000)
trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
psd_int = float(trapz_fn(kaimal_psd(f, 8.1, 0.10, 90.0), f))
print(f"Theoretical PSD integral = {psd_int:.4f} vs target sigma^2 = {target_sigma**2:.4f}")

for name, cfg in NOISE_LEVELS.items():
    dw, dp = sample_measurement_noise(len(t), cfg, seed=100)
    print(f"Noise '{name}': std(dw)={dw.std():.5f} rad/s, std(dp)={dp.std()/1e3:.3f} kW")

assert abs(L_u - 340.2) < 1e-6
assert abs(emp_mean - 8.1) < 0.05
assert abs(emp_std - target_sigma) / target_sigma < 0.12
assert v_turb.min() >= 5.5 and v_turb.max() <= 10.6
print("ALL WIND & NOISE CHECKS PASSED")
