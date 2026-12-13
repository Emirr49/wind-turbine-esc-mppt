import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.cp_models import build_cp_suite
from src.plant import TurbineParams, k_opt_hss
from src.wind import NOISE_LEVELS, generate_step_wind, generate_ramp_wind, generate_kaimal_wind
from src.controllers import ESCConfig, ESCController, OTCController, simulate_closed_loop

p = TurbineParams()
suite, _ = build_cp_suite()
K_nom = k_opt_hss(suite["nominal"], p)

dt = 0.05
t = np.arange(0.0, 1200.0, dt)
winds = {
    "step": generate_step_wind(t),
    "ramp": generate_ramp_wind(t),
    "turb": generate_kaimal_wind(t, u_hub=8.0, ti=0.12, z_hub=90.0, seed=42),
}

print("wind | mismatch |  K_true | K_esc_end | E_otc [MWh] | E_esc [MWh] | Gain [%]")
for wname, wind in winds.items():
    for mname in ["none", "moderate", "large"]:
        m = suite[mname]
        otc = simulate_closed_loop(OTCController(K_nom, p), m, t, wind, p, NOISE_LEVELS["low"])
        esc = simulate_closed_loop(ESCController(ESCConfig(K_init=K_nom), p), m, t, wind, p, NOISE_LEVELS["low"])
        E_otc = float(np.sum(otc["P_elec"]) * dt / 3.6e9)
        E_esc = float(np.sum(esc["P_elec"]) * dt / 3.6e9)
        gain = 100.0 * (E_esc - E_otc) / E_otc
        K_end = float(np.mean(esc["K_hat"][-4000:]))
        print(f"{wname:4s} | {mname:8s} | {k_opt_hss(m, p):7.3f} | {K_end:9.3f} | {E_otc:11.4f} | {E_esc:11.4f} | {gain:+8.2f}")

print("ALL CONTROLLER CHECKS COMPLETED")
