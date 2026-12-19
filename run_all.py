"""Master reproduction script: runs all modeling, validation, closed-loop
simulations, sensitivity sweeps, figures, and MP4/GIF physical animations.
"""
import csv
from pathlib import Path
import numpy as np

from src.cp_models import build_cp_suite
from src.plant import TurbineParams, evaluate_dynamical_rollout, k_opt_hss
from src.wind import NOISE_LEVELS, generate_step_wind, generate_ramp_wind, generate_kaimal_wind
from src.controllers import ESCConfig, ESCController, OTCController, simulate_closed_loop
from src.metrics import compute_metrics
from src.plots import (
    plot_cp_regression_and_suite,
    plot_dynamical_validation,
    plot_wind_and_psd,
    plot_block_diagram,
    plot_scenario_comparison,
    plot_noise_robustness,
    plot_sensitivity,
)
from src.animate import build_animation

ROOT = Path(__file__).resolve().parent


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    fig_dir = ROOT / "results" / "figures"
    tab_dir = ROOT / "results" / "tables"
    anim_dir = ROOT / "results" / "animations"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    anim_dir.mkdir(parents=True, exist_ok=True)

    # Remove old figure files so only current numbered figures remain
    for old_png in fig_dir.glob("*.png"):
        old_png.unlink()

    params = TurbineParams()
    suite, fit_stats, sweep_rows, dataset = build_cp_suite()
    K_nom = k_opt_hss(suite["nominal"], params)

    # 1. Save polynomial regression degree-selection table & Cp model summary
    write_csv(tab_dir / "cp_degree_selection.csv", sweep_rows)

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

    # 2. Dynamical one-step vs. 600-s free-run validation on unseen test trajectory
    dt = 0.05
    t_dyn = np.arange(0.0, 600.0, dt)
    v_dyn = generate_kaimal_wind(t_dyn, u_hub=8.0, ti=0.10, z_hub=params.z_hub, seed=99)
    Tg_dyn = 14500.0 + 3500.0 * np.sin(0.04 * t_dyn) + 1800.0 * np.cos(0.11 * t_dyn)
    rollout = evaluate_dynamical_rollout(
        suite["nominal"], dataset["spline_ref"], t_dyn, v_dyn, Tg_dyn, params, omega_init=0.92
    )
    write_csv(tab_dir / "dynamical_validation_summary.csv", [{
        "best_degree": fit_stats["best_degree"],
        "train_rmse": fit_stats["train_rmse"],
        "val_rmse": fit_stats["val_rmse"],
        "test_rmse": fit_stats["test_rmse"],
        "test_r2": fit_stats["test_r2"],
        "onestep_rmse_rpm": round(rollout["onestep_rmse_rpm"], 6),
        "freerun_rmse_rpm": round(rollout["freerun_rmse_rpm"], 5),
        "freerun_r2": round(rollout["freerun_r2"], 5),
    }])

    # 3. Main closed-loop scenario matrix: 3 winds x 3 mismatches x 3 noise levels x 2 controllers
    t = np.arange(0.0, 1200.0, dt)
    winds = {
        "step": generate_step_wind(t),
        "ramp": generate_ramp_wind(t),
        "turb": generate_kaimal_wind(t, u_hub=8.2, ti=0.10, z_hub=params.z_hub, seed=42),
    }

    sims = {}
    rows = []
    print("Running main closed-loop scenario matrix (54 simulations)...")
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
                otc_m = compute_metrics(otc_sim, cp_true, params)
                esc_m = compute_metrics(esc_sim, cp_true, params)

                gain_vs_otc = 100.0 * (esc_m["energy_mwh"] - otc_m["energy_mwh"]) / otc_m["energy_mwh"]
                rows.append({"wind": wname, "mismatch": mname, "noise": nname, "controller": "OTC", **otc_m, "gain_vs_otc_pct": 0.0})
                rows.append({"wind": wname, "mismatch": mname, "noise": nname, "controller": "ESC", **esc_m, "gain_vs_otc_pct": gain_vs_otc})

                if nname == "low":
                    sims[(wname, mname, "low", "OTC")] = otc_sim
                    sims[(wname, mname, "low", "ESC")] = esc_sim

    write_csv(tab_dir / "metrics_summary.csv", rows)

    # 4. Speed-sensor LPF ablation under high measurement noise (step, moderate, high noise)
    print("Running speed-sensor LPF ablation check...")
    otc_nofilt = simulate_closed_loop(
        OTCController(K_nom, params, tau_omega=0.0), suite["moderate"], t, winds["step"], params, NOISE_LEVELS["high"], noise_seed=100
    )
    esc_nofilt = simulate_closed_loop(
        ESCController(ESCConfig(K_init=K_nom, tau_omega=0.0), params), suite["moderate"], t, winds["step"], params, NOISE_LEVELS["high"], noise_seed=100
    )
    otc_nf_m = compute_metrics(otc_nofilt, suite["moderate"], params)
    esc_nf_m = compute_metrics(esc_nofilt, suite["moderate"], params)
    otc_hi_m = next(r for r in rows if r["wind"] == "step" and r["mismatch"] == "moderate" and r["noise"] == "high" and r["controller"] == "OTC")
    esc_hi_m = next(r for r in rows if r["wind"] == "step" and r["mismatch"] == "moderate" and r["noise"] == "high" and r["controller"] == "ESC")

    lpf_ablation = {
        "otc_unfiltered_std": otc_nf_m["dTg_std_nms"],
        "otc_filtered_std": otc_hi_m["dTg_std_nms"],
        "esc_unfiltered_std": esc_nf_m["dTg_std_nms"],
        "esc_filtered_std": esc_hi_m["dTg_std_nms"],
        "otc_unfiltered_viol": 100.0 * otc_nf_m["rate_viol_count"] / len(t),
        "otc_filtered_viol": 100.0 * otc_hi_m["rate_viol_count"] / len(t),
        "esc_unfiltered_viol": 100.0 * esc_nf_m["rate_viol_count"] / len(t),
        "esc_filtered_viol": 100.0 * esc_hi_m["rate_viol_count"] / len(t),
    }
    write_csv(tab_dir / "lpf_ablation_summary.csv", [lpf_ablation])

    # 5. ESC sensitivity study: adaptation gain k x dither amplitude a (step, moderate, low noise)
    print("Running ESC sensitivity sweep (16 simulations)...")
    k_vals = [0.04, 0.07, 0.09, 0.12]
    a_vals = [0.05, 0.08, 0.11, 0.14]
    otc_ref_energy = compute_metrics(sims[("step", "moderate", "low", "OTC")], suite["moderate"], params)["energy_mwh"]
    sens_rows = []
    for k_gain in k_vals:
        for a in a_vals:
            cfg = ESCConfig(K_init=K_nom, k_gain=k_gain, a=a)
            sim = simulate_closed_loop(
                ESCController(cfg, params), suite["moderate"], t, winds["step"], params, NOISE_LEVELS["low"], noise_seed=100
            )
            met = compute_metrics(sim, suite["moderate"], params)
            gain_pct = 100.0 * (met["energy_mwh"] - otc_ref_energy) / otc_ref_energy
            sens_rows.append({"k_gain": k_gain, "a": a, "gain_vs_otc_pct": gain_pct, **met})
    write_csv(tab_dir / "sensitivity_summary.csv", sens_rows)

    # 6. Generate all 9 analytical figures + Figure 10 animation still
    print("Generating figures (fig01 - fig09)...")
    plot_cp_regression_and_suite(suite, sweep_rows, dataset, fit_stats["best_degree"], fig_dir / "fig01_cp_regression_selection.png")
    plot_dynamical_validation(rollout, fig_dir / "fig02_dynamical_validation.png")
    plot_wind_and_psd(t, winds, fig_dir / "fig03_wind_kaimal_psd.png")
    plot_block_diagram(fig_dir / "fig04_block_diagram.png")
    plot_scenario_comparison(sims, suite, params, "step", ["moderate", "large"], fig_dir / "fig05_step_response.png")
    plot_scenario_comparison(sims, suite, params, "ramp", ["moderate", "large"], fig_dir / "fig06_ramp_response.png")
    plot_scenario_comparison(sims, suite, params, "turb", ["none", "moderate", "large"], fig_dir / "fig07_turbulent_response.png")
    plot_noise_robustness(rows, lpf_ablation, fig_dir / "fig08_noise_robustness.png")
    plot_sensitivity(sens_rows, k_vals, a_vals, fig_dir / "fig09_esc_sensitivity.png")

    # 7. Render mandatory side-by-side physical animation (MP4 + GIF + fig10 still)
    print("Rendering physical animation (MP4 + GIF + fig10 still)...")
    cp_anim = suite["moderate"]
    build_animation(
        sims[("turb", "moderate", "low", "OTC")],
        sims[("turb", "moderate", "low", "ESC")],
        k_opt_hss(cp_anim, params),
        cp_anim.lam_opt,
        anim_dir / "turbine_esc_vs_otc_turb.mp4",
        anim_dir / "turbine_esc_vs_otc_turb.gif",
        fig_dir / "fig10_animation_frame.png",
        scenario_label="Kaimal Wind (Moderate Mismatch, Low Noise)",
    )

    print(f"Done! Tables in {tab_dir}, figures in {fig_dir}, animations in {anim_dir}.")


if __name__ == "__main__":
    main()
