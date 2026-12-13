"""Reproduce all simulations, CSV tables, and figures with fixed seeds."""
import csv
from pathlib import Path
import numpy as np

from src.cp_models import build_cp_suite
from src.plant import TurbineParams, k_opt_hss
from src.wind import NOISE_LEVELS, generate_step_wind, generate_ramp_wind, generate_kaimal_wind
from src.controllers import ESCConfig, ESCController, OTCController, simulate_closed_loop
from src.metrics import compute_metrics
from src.plots import (
    plot_cp_curves,
    plot_wind_and_psd,
    plot_scenario_comparison,
    plot_noise_robustness,
    plot_sensitivity,
)
from src.animate import build_animation


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    fig_dir = Path("results/figures")
    tab_dir = Path("results/tables")
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    params = TurbineParams()
    suite, fit_stats = build_cp_suite()
    K_nom = k_opt_hss(suite["nominal"], params)

    # Save Cp model summary
    cp_rows = []
    for name in ["none", "moderate", "large"]:
        m = suite[name]
        cp_rows.append({
            "model": name,
            "lam_opt": round(m.lam_opt, 4),
            "cp_max": round(m.cp_max, 5),
            "K_opt_hss": round(k_opt_hss(m, params), 6),
        })
    write_csv(tab_dir / "cp_fit_summary.csv", cp_rows)

    dt = 0.05
    t = np.arange(0.0, 1200.0, dt)
    winds = {
        "step": generate_step_wind(t, v_init=7.0, v_final=9.0, t_step=200.0),
        "ramp": generate_ramp_wind(t, v_start=6.5, v_end=9.5, t_start=100.0, t_end=1000.0),
        "turb": generate_kaimal_wind(t, u_hub=8.0, ti=0.12, z_hub=params.z_hub, seed=42),
    }

    # Main scenario matrix: 3 winds x 3 mismatches x 3 noise levels x 2 controllers
    sims = {}
    rows = []
    print("Running main scenario matrix (54 simulations)...")
    for wname, wind in winds.items():
        for mname in ["none", "moderate", "large"]:
            cp_true = suite[mname]
            for nname in ["none", "low", "high"]:
                ncfg = NOISE_LEVELS[nname]
                otc_sim = simulate_closed_loop(
                    OTCController(K_nom, params), cp_true, t, wind, params, ncfg, noise_seed=100
                )
                esc_sim = simulate_closed_loop(
                    ESCController(ESCConfig(K_init=K_nom), params), cp_true, t, wind, params, ncfg, noise_seed=100
                )
                otc_m = compute_metrics(otc_sim, cp_true)
                esc_m = compute_metrics(esc_sim, cp_true)

                gain_vs_otc = 100.0 * (esc_m["energy_mwh"] - otc_m["energy_mwh"]) / otc_m["energy_mwh"]
                rows.append({"wind": wname, "mismatch": mname, "noise": nname, "controller": "OTC", **otc_m, "gain_vs_otc_pct": 0.0})
                rows.append({"wind": wname, "mismatch": mname, "noise": nname, "controller": "ESC", **esc_m, "gain_vs_otc_pct": gain_vs_otc})

                if nname == "low":
                    sims[(wname, mname, "low", "OTC")] = otc_sim
                    sims[(wname, mname, "low", "ESC")] = esc_sim

    write_csv(tab_dir / "metrics_summary.csv", rows)

    # ESC sensitivity study: adaptation gain k x dither amplitude a (step, moderate, low noise)
    print("Running ESC sensitivity sweep (16 simulations)...")
    k_vals = [0.15, 0.30, 0.45, 0.70]
    a_vals = [0.10, 0.16, 0.22, 0.30]
    otc_ref_energy = compute_metrics(sims[("step", "moderate", "low", "OTC")], suite["moderate"])["energy_mwh"]
    sens_rows = []
    for k_gain in k_vals:
        for a in a_vals:
            cfg = ESCConfig(K_init=K_nom, k_gain=k_gain, a=a)
            sim = simulate_closed_loop(
                ESCController(cfg, params), suite["moderate"], t, winds["step"], params, NOISE_LEVELS["low"], noise_seed=100
            )
            met = compute_metrics(sim, suite["moderate"])
            gain_pct = 100.0 * (met["energy_mwh"] - otc_ref_energy) / otc_ref_energy
            sens_rows.append({"k_gain": k_gain, "a": a, "gain_vs_otc_pct": gain_pct, **met})
    write_csv(tab_dir / "sensitivity_summary.csv", sens_rows)

    # Generate all figures
    print("Generating figures...")
    plot_cp_curves(suite, fig_dir / "fig01_cp_curves.png")
    plot_wind_and_psd(t, winds, fig_dir / "fig02_wind_kaimal_psd.png")
    plot_scenario_comparison(sims, suite, params, "step", ["moderate", "large"], fig_dir / "fig03_step_response.png")
    plot_scenario_comparison(sims, suite, params, "ramp", ["moderate", "large"], fig_dir / "fig04_ramp_response.png")
    plot_scenario_comparison(sims, suite, params, "turb", ["none", "moderate", "large"], fig_dir / "fig05_turbulent_response.png")
    plot_noise_robustness(rows, fig_dir / "fig06_noise_robustness.png")
    plot_sensitivity(sens_rows, k_vals, a_vals, fig_dir / "fig07_esc_sensitivity.png")

    # Generate mandatory side-by-side physical animation (MP4 + GIF + still)
    print("Rendering physical animation (MP4 + GIF + still)...")
    anim_dir = Path("results/animations")
    anim_dir.mkdir(parents=True, exist_ok=True)
    cp_lrg = suite["large"]
    build_animation(
        sims[("turb", "large", "low", "OTC")],
        sims[("turb", "large", "low", "ESC")],
        k_opt_hss(cp_lrg, params),
        cp_lrg.lam_opt,
        anim_dir / "turbine_esc_vs_otc_turb.mp4",
        anim_dir / "turbine_esc_vs_otc_turb.gif",
        fig_dir / "fig08_animation_frame.png",
    )

    print(f"Done! Tables in {tab_dir}/, figures in {fig_dir}/, animations in {anim_dir}/.")


if __name__ == "__main__":
    main()
