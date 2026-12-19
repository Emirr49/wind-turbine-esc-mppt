"""Closed-loop sanity check for Baseline OTC vs. Adaptive ESC across winds and mismatches."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.cp_models import build_cp_suite
from src.plant import TurbineParams, k_opt_hss
from src.wind import NOISE_LEVELS, generate_step_wind, generate_ramp_wind, generate_kaimal_wind
from src.controllers import ESCConfig, ESCController, OTCController, simulate_closed_loop
from src.metrics import compute_metrics

p = TurbineParams()
suite, _, _, _ = build_cp_suite()
K_nom = k_opt_hss(suite["nominal"], p)

dt = 0.05
t = np.arange(0.0, 1200.0, dt)
winds = {
    "step": generate_step_wind(t),
    "ramp": generate_ramp_wind(t),
    "turb": generate_kaimal_wind(t, seed=42),
}

print("wind | mismatch |  K_true | K_esc_end | OTC_loss% | ESC_loss% | Gain_vs_OTC% | Viol%")
for wname, wind in winds.items():
    for mname in ["none", "moderate", "large"]:
        m = suite[mname]
        otc = simulate_closed_loop(OTCController(K_nom, p), m, t, wind, p, NOISE_LEVELS["low"])
        esc = simulate_closed_loop(ESCController(ESCConfig(K_init=K_nom), p), m, t, wind, p, NOISE_LEVELS["low"])
        om = compute_metrics(otc, m, p)
        em = compute_metrics(esc, m, p)
        gain = 100.0 * (em["energy_mwh"] - om["energy_mwh"]) / om["energy_mwh"]
        print(
            f"{wname:4s} | {mname:8s} | {k_opt_hss(m, p):7.3f} | {em['K_hat_final']:9.3f} | "
            f"{om['energy_loss_pct']:8.2f}% | {em['energy_loss_pct']:8.2f}% | {gain:+11.2f}% | {em['total_viol_pct']:4.1f}%"
        )

print("ALL CONTROLLER CHECKS COMPLETED")
