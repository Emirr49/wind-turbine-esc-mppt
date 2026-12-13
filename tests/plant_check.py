import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.cp_models import build_cp_suite
from src.plant import TurbineParams, k_opt_hss, rk4_step

p = TurbineParams()
suite, stats = build_cp_suite()
print("Nominal Cp fit:", {k: round(v, 5) for k, v in stats.items()})
for k in ["none", "moderate", "large"]:
    m = suite[k]
    print(f"  {k:8s}: lam_opt={m.lam_opt:.3f}, Cp_max={m.cp_max:.4f}, K_opt_hss={k_opt_hss(m, p):.6f} N*m/(rad/s)^2")

# Steady-state open-loop check across Region II winds under nominal K_opt
nom = suite["nominal"]
K_nom = k_opt_hss(nom, p)
print("\nSteady-state Region II check (nominal Cp + K_opt_nom):")
print("  v [m/s] | omega [rpm] |  lam  |  P_elec [MW] | P_ideal_elec [MW]")
for v in [6.0, 7.0, 8.0, 9.0, 10.0, 11.0]:
    w = 0.8
    for _ in range(4000):  # 200 s at dt=0.05 s
        Tg = min(K_nom * (p.N * w) ** 2, p.Tg_max)
        w = rk4_step(w, Tg, v, 0.05, nom, p)
    P_e = p.eta_g * p.N * (K_nom * (p.N * w) ** 2) * w / 1e6
    P_id = p.eta_g * 0.5 * p.rho * p.area * nom.cp_max * (v ** 3) / 1e6
    print(f"  {v:7.1f} | {w*60/(2*np.pi):11.2f} | {w*p.R/v:5.2f} | {P_e:12.3f} | {P_id:17.3f}")