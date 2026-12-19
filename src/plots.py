"""Matplotlib figure suite for KON 447 Data-Driven Control Term Project."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.signal import welch

from src.plant import TurbineParams, k_opt_hss
from src.wind import kaimal_psd

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
    "figure.dpi": 160,
    "axes.grid": True,
    "grid.alpha": 0.30,
})


def plot_cp_regression_and_suite(
    suite: dict,
    sweep_rows: list[dict],
    dataset: dict,
    best_degree: int,
    out_path: Path,
):
    """Fig 1: Polynomial degree selection (Train/Val/Test RMSE) and Cp(lambda) curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel A: Bias-variance model selection curve
    ax = axes[0]
    degs = [r["degree"] for r in sweep_rows]
    tr_rmse = [r["train_rmse"] for r in sweep_rows]
    va_rmse = [r["val_rmse"] for r in sweep_rows]
    te_rmse = [r["test_rmse"] for r in sweep_rows]

    ax.plot(degs, tr_rmse, "o--", color="#555555", lw=1.6, label="Training RMSE (60%)")
    ax.plot(degs, va_rmse, "s-", color="#1f77b4", lw=2.2, label="Validation RMSE (20%)")
    ax.plot(degs, te_rmse, "^:", color="#2ca02c", lw=1.8, label="Test RMSE (20%)")
    ax.axvline(best_degree, color="#d62728", ls="--", lw=1.6, label=f"Selected degree $d^*={best_degree}$")
    ax.set_xlabel("Polynomial Degree $d$ [-]")
    ax.set_ylabel("$C_p$ Prediction RMSE [-]")
    ax.set_title("(a) Polynomial Regression Model Selection")
    ax.set_xticks(degs)
    ax.legend(loc="upper right")

    # Panel B: Data splits, learned nominal curve, and perturbed true curves
    ax = axes[1]
    ax.scatter(dataset["lam_train"], dataset["cp_train"], s=22, c="#888888", alpha=0.65, label="Train data")
    ax.scatter(dataset["lam_val"], dataset["cp_val"], s=30, c="#1f77b4", marker="s", alpha=0.80, label="Val data")
    ax.scatter(dataset["lam_test"], dataset["cp_test"], s=34, c="#2ca02c", marker="^", alpha=0.85, label="Test data")

    lam = np.linspace(2.0, 14.5, 600)
    styles = [
        ("none", f"Learned Nominal ($d^*={best_degree}$, $\\lambda^*={suite['none'].lam_opt:.2f}$)", "#1f77b4", "-"),
        ("moderate", f"Moderate Mismatch ($\\lambda^*={suite['moderate'].lam_opt:.2f}$, $C_p \\times 0.92$)", "#ff7f0e", "--"),
        ("large", f"Large Mismatch / Icing ($\\lambda^*={suite['large'].lam_opt:.2f}$, $C_p \\times 0.82$)", "#d62728", "-."),
    ]
    for key, label, color, ls in styles:
        m = suite[key]
        ax.plot(lam, m(lam), color=color, ls=ls, lw=2.2, label=label)
        ax.plot(m.lam_opt, m.cp_max, "o", color=color, ms=7, mec="white", mew=1.0, zorder=6)

    ax.set_xlabel("Tip-Speed Ratio $\\lambda = \\omega R / v$ [-]")
    ax.set_ylabel("Power Coefficient $C_p(\\lambda, 0^\\circ)$ [-]")
    ax.set_title("(b) Learned Nominal vs. Perturbed Plant $C_p(\\lambda)$")
    ax.set_xlim(2.0, 14.5)
    ax.set_ylim(-0.04, 0.53)
    ax.legend(loc="lower center", fontsize=8.2, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_dynamical_validation(rollout: dict, out_path: Path):
    """Fig 2: One-step vs. 600-s long-term free-run dynamical rotor speed prediction."""
    t = rollout["t"]
    w_true = rollout["omega_true"] * 60.0 / (2.0 * np.pi)
    w_one = rollout["omega_onestep"] * 60.0 / (2.0 * np.pi)
    w_free = rollout["omega_freerun"] * 60.0 / (2.0 * np.pi)

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.0]})

    ax = axes[0]
    ax.plot(t, w_true, "k-", lw=1.8, label="True Plant Trajectory $\\omega(t)$")
    ax.plot(t, w_one, "--", color="#2ca02c", lw=1.4, alpha=0.85,
            label=f"One-Step Prediction (RMSE = {rollout['onestep_rmse_rpm']:.4f} rpm)")
    ax.plot(t, w_free, "-.", color="#d62728", lw=1.7,
            label=f"600-s Free-Run Rollout (RMSE = {rollout['freerun_rmse_rpm']:.3f} rpm, $R^2={rollout['freerun_r2']:.4f}$)")
    ax.set_ylabel("Rotor Speed $\\omega$ [rpm]")
    ax.set_title("Dynamical Model Validation on Unseen Turbulent Excitation (One-Step vs. Free-Run Rollout)")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(t, w_free - w_true, color="#d62728", lw=1.3, label="Free-run error $\\hat{\\omega}_{\\mathrm{free}} - \\omega$")
    ax.plot(t, w_one - w_true, color="#2ca02c", lw=1.0, alpha=0.8, label="One-step error $\\hat{\\omega}_{\\mathrm{1step}} - \\omega$")
    ax.axhline(0.0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Prediction Error [rpm]")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_wind_and_psd(t: np.ndarray, winds: dict, out_path: Path):
    """Fig 3: Step, ramp, and Kaimal turbulent wind + empirical vs. theoretical PSD."""
    dt = float(t[1] - t[0])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    ax = axes[0]
    ax.plot(t, winds["step"], label="Step ($7.4 \\to 8.8$ m/s)", lw=2.0, color="#1f77b4")
    ax.plot(t, winds["ramp"], label="Ramp ($7.4 \\to 9.0$ m/s)", lw=2.0, color="#ff7f0e")
    ax.plot(t, winds["turb"], label="Kaimal ($\\bar{v}=8.2$ m/s, TI=10%)", lw=0.95, color="#2ca02c", alpha=0.85)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Hub-Height Wind Speed $v(t)$ [m/s]")
    ax.set_title("(a) Region II Wind Test Profiles")
    ax.set_ylim(5.0, 11.4)
    ax.legend(loc="upper left")

    ax = axes[1]
    u_fluct = winds["turb"] - np.mean(winds["turb"])
    f_emp, psd_emp = welch(u_fluct, fs=1.0 / dt, nperseg=4096)
    mask = f_emp > 1e-3
    f_th = np.logspace(-3, np.log10(f_emp[-1]), 400)
    psd_th = kaimal_psd(f_th, u_hub=8.2, ti=0.10, z_hub=90.0)
    ax.loglog(f_emp[mask], psd_emp[mask], color="#1f77b4", alpha=0.8, label="Synthesized Welch PSD")
    ax.loglog(f_th, psd_th, "r--", lw=2.1, label="IEC 61400-1 Kaimal PSD")
    ax.set_xlabel("Frequency $f$ [Hz]")
    ax.set_ylabel("PSD $S_u(f)$ [(m/s)$^2$/Hz]")
    ax.set_title("(b) Kaimal Turbulence Spectrum ($L_u = 340.2$ m)")
    ax.legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_block_diagram(out_path: Path):
    """Fig 4: Closed-loop Perturbation-Based ESC architecture diagram."""
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.set_title("Closed-Loop Adaptive Extremum-Seeking Control (ESC) Block Diagram", fontsize=13, fontweight="bold", pad=10)

    def box(x, y, w, h, text, fc="#eef4fa", ec="#1f4e79", fontsize=9.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec=ec, lw=1.6)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", color="#111111")

    def arrow(x1, y1, x2, y2, label="", lx=0.0, ly=0.15):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.25", lw=1.6, color="#222222"))
        if label:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", va="center", fontsize=8.8)

    # Top forward path: Torque law -> Actuator limits -> Nonlinear Wind Turbine -> Sensors
    box(1.1, 3.6, 2.2, 1.0, "Quadratic Torque Law\n$T_{g,\\mathrm{cmd}} = K_{\\mathrm{cmd}}(N\\hat{\\omega}_f)^2$", fc="#e8f1fb")
    box(4.1, 3.6, 2.2, 1.0, "Actuator Constraints\n$0 \\leq T_g \\leq 47.4$ kN·m\n$|\\dot{T}_g| \\leq 15$ kN·m/s", fc="#fff4e6", ec="#c55a11")
    box(7.1, 3.5, 2.7, 1.2, "Nonlinear 5-MW Turbine\n$J\\dot{\\omega} = T_{\\mathrm{aero}}(\\omega,v) - N T_g$\nUnknown True $C_p(\\lambda)$", fc="#eaf7ea", ec="#2e7d32")
    box(10.3, 3.6, 1.5, 1.0, "SCADA Sensors\n$\\omega_m, P_m, v_{\\mathrm{nac}}$\n+ Speed LPF", fc="#f3eef8", ec="#5e35b1")

    arrow(0.2, 4.1, 1.1, 4.1, "$K_{\\mathrm{cmd}}$", ly=0.22)
    arrow(3.3, 4.1, 4.1, 4.1, "$T_{g,\\mathrm{cmd}}$", ly=0.22)
    arrow(6.3, 4.1, 7.1, 4.1, "$T_g$", ly=0.22)
    arrow(8.45, 5.2, 8.45, 4.7, "Wind $v(t)$", lx=0.55, ly=0.0)
    arrow(9.8, 4.1, 10.3, 4.1, "$\\omega, P_e$", ly=0.22)

    # Bottom ESC feedback path (right to left)
    box(8.8, 1.1, 2.8, 1.15, "Matched Estimator ($F(s)$)\n$\\hat{P}_{\\mathrm{aero}} = F(P_m/\\eta_g) + sF(\\frac{1}{2}J\\omega_m^2)$\n$y = \\ln \\hat{P}_{\\mathrm{aero}} - 3\\ln \\hat{v}_{\\mathrm{nac},f}$", fc="#eef4fa")
    box(6.4, 1.2, 1.9, 0.95, "High-Pass Filter\n$H_{\\mathrm{HP}}(s) = \\frac{s}{s + \\omega_h}$", fc="#eef4fa")
    box(4.2, 1.2, 1.7, 0.95, "Demodulator\n$\\times \\frac{2}{a}\\sin(\\omega_d t - \\phi)$", fc="#fff8e1", ec="#b28704")
    box(2.2, 1.2, 1.6, 0.95, "Low-Pass Filter\n$H_{\\mathrm{LP}}(s) = \\frac{\\omega_l}{s + \\omega_l}$", fc="#eef4fa")
    box(0.3, 1.2, 1.5, 0.95, "Integrator\n$\\dot{\\hat{K}} = k \\cdot \\xi_{\\mathrm{lp}}$", fc="#eef4fa")

    # Connections along ESC loop
    arrow(11.05, 3.6, 11.05, 2.25, "Measurements", lx=0.58, ly=0.0)
    arrow(8.8, 1.68, 8.3, 1.68, "$y(t)$", ly=0.22)
    arrow(6.4, 1.68, 5.9, 1.68, "$y_{\\mathrm{hp}}$", ly=0.22)
    arrow(4.2, 1.68, 3.8, 1.68, "$\\xi$", ly=0.22)
    arrow(2.2, 1.68, 1.8, 1.68, "$\\xi_{\\mathrm{lp}}$", ly=0.22)

    # Dither summer at left
    box(0.35, 2.65, 1.4, 0.55, "$+ a\\sin(\\omega_d t)$", fc="#fff8e1", ec="#b28704", fontsize=9.0)
    arrow(1.05, 2.15, 1.05, 2.65, "$\\hat{K}(t)$", lx=0.32, ly=0.0)
    arrow(1.05, 3.20, 1.05, 3.60)
    ax.plot([0.2, 1.05], [4.1, 4.1], color="#222222", lw=1.6)
    ax.plot([0.2, 0.2], [2.92, 4.1], color="#222222", lw=1.6)
    ax.plot([0.2, 0.35], [2.92, 2.92], color="#222222", lw=1.6)

    # Filtered speed feedback line into Torque Law
    ax.plot([11.05, 11.05], [4.6, 5.0], color="#5e35b1", lw=1.3, ls="--")
    ax.plot([2.2, 11.05], [5.0, 5.0], color="#5e35b1", lw=1.3, ls="--")
    ax.annotate("", xy=(2.2, 4.6), xytext=(2.2, 5.0),
                arrowprops=dict(arrowstyle="->", lw=1.3, ls="--", color="#5e35b1"))
    ax.text(5.2, 5.14, "Filtered rotor speed $\\hat{\\omega}_f(t)$", fontsize=8.8, color="#5e35b1")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_scenario_comparison(
    sims: dict, suite: dict, params: TurbineParams, wind_name: str, mismatches: list[str], out_path: Path
):
    """Multi-panel ESC vs. OTC comparison for a given wind profile."""
    ncols = len(mismatches)
    fig, axes = plt.subplots(4, ncols, figsize=(5.5 * ncols, 9.2), sharex=True)
    if ncols == 1:
        axes = axes[:, None]

    title_map = {"step": "Step Wind", "ramp": "Ramp Wind", "turb": "Kaimal Turbulent Wind"}

    for col, mname in enumerate(mismatches):
        m = suite[mname]
        K_true = k_opt_hss(m, params)
        otc = sims[(wind_name, mname, "low", "OTC")]
        esc = sims[(wind_name, mname, "low", "ESC")]
        t = otc["t"]

        ax = axes[0, col]
        ax.plot(t, otc["K_hat"], "k--", lw=1.5, label="OTC $K_{\\mathrm{nom}}$")
        ax.plot(t, esc["K_hat"], "#1f77b4", lw=2.0, label="ESC $\\hat{K}(t)$")
        ax.axhline(K_true, color="#2ca02c", ls=":", lw=1.8, label=f"True $K^*={K_true:.2f}$")
        ax.set_title(f"{title_map.get(wind_name, wind_name)} — {mname.capitalize()} Mismatch")
        if col == 0:
            ax.set_ylabel("Gain $K$ [N·m/(rad/s)$^2$]")
        ax.legend(loc="best", fontsize=8.5)

        ax = axes[1, col]
        ax.plot(t, otc["lam"], "k--", lw=1.2, alpha=0.80, label="OTC")
        ax.plot(t, esc["lam"], "#1f77b4", lw=1.4, alpha=0.92, label="ESC")
        ax.axhline(m.lam_opt, color="#2ca02c", ls=":", lw=1.8, label=f"True $\\lambda^*={m.lam_opt:.2f}$")
        if col == 0:
            ax.set_ylabel("TSR $\\lambda$ [-]")
        ax.legend(loc="best", fontsize=8.5)

        ax = axes[2, col]
        ax.plot(t, otc["P_ideal_elec"] / 1e6, color="#2ca02c", ls=":", lw=1.2, alpha=0.70, label="Ideal MPPT")
        ax.plot(t, otc["P_elec"] / 1e6, "k--", lw=1.2, alpha=0.85, label="OTC")
        ax.plot(t, esc["P_elec"] / 1e6, "#1f77b4", lw=1.3, label="ESC")
        if col == 0:
            ax.set_ylabel("Power $P_e$ [MW]")
        ax.legend(loc="best", fontsize=8.5)

        ax = axes[3, col]
        ax.plot(t, otc["Tg"] / 1e3, "k--", lw=1.1, alpha=0.85, label="OTC")
        ax.plot(t, esc["Tg"] / 1e3, "#1f77b4", lw=1.2, label="ESC")
        ax.set_xlabel("Time [s]")
        if col == 0:
            ax.set_ylabel("Gen. Torque $T_g$ [kN·m]")
        ax.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_noise_robustness(rows: list[dict], lpf_ablation: dict, out_path: Path):
    """Fig 8: Energy loss across noise levels + speed-LPF torque-rate ablation."""
    noises = ["none", "low", "high"]
    winds = ["step", "ramp", "turb"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    x = np.arange(len(noises))
    width = 0.13

    ax = axes[0]
    for wi, w in enumerate(winds):
        for ci, ctrl in enumerate(["OTC", "ESC"]):
            vals = [
                next(r["energy_loss_pct"] for r in rows
                     if r["wind"] == w and r["mismatch"] == "moderate"
                     and r["noise"] == ns and r["controller"] == ctrl)
                for ns in noises
            ]
            offset = (wi * 2 + ci - 2.5) * width
            hatch = "" if ctrl == "ESC" else "//"
            ax.bar(x + offset, vals, width, label=f"{w}-{ctrl}", alpha=0.88, hatch=hatch)
    ax.set_xticks(x)
    ax.set_xticklabels(["No Noise", "Low Noise", "High Noise"])
    ax.set_ylabel("Energy Loss vs. Ideal MPPT [%]")
    ax.set_title("(a) MPPT Energy Loss Across Sensor Noise (Moderate)")
    ax.legend(ncol=3, fontsize=8.2)

    ax = axes[1]
    labels = ["Unfiltered\nOTC", "LPF ($\\tau_\\omega=0.3$s)\nOTC", "Unfiltered\nESC", "LPF ($\\tau_\\omega=0.3$s)\nESC"]
    std_vals = [
        lpf_ablation["otc_unfiltered_std"],
        lpf_ablation["otc_filtered_std"],
        lpf_ablation["esc_unfiltered_std"],
        lpf_ablation["esc_filtered_std"],
    ]
    viol_vals = [
        lpf_ablation["otc_unfiltered_viol"],
        lpf_ablation["otc_filtered_viol"],
        lpf_ablation["esc_unfiltered_viol"],
        lpf_ablation["esc_filtered_viol"],
    ]
    colors = ["#c0392b", "#27ae60", "#e67e22", "#1f77b4"]
    bars = ax.bar(np.arange(4), std_vals, width=0.52, color=colors, alpha=0.88)
    for b, vv in zip(bars, viol_vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 180,
                f"Rate Viol:\n{vv:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(std_vals) * 1.24)
    ax.set_ylabel("Torque Rate Std $\\mathrm{std}(\\dot{T}_g)$ [N·m/s]")
    ax.set_title("(b) Effect of Speed Sensor LPF Under High Noise")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity(sens_rows: list[dict], k_vals: list[float], a_vals: list[float], out_path: Path):
    """Fig 9: 2D heatmaps of ESC adaptation gain k vs. dither amplitude a."""
    gain_mat = np.zeros((len(k_vals), len(a_vals)))
    tv_mat = np.zeros((len(k_vals), len(a_vals)))
    conv_mat = np.zeros((len(k_vals), len(a_vals)))

    for r in sens_rows:
        ik = k_vals.index(r["k_gain"])
        ia = a_vals.index(r["a"])
        gain_mat[ik, ia] = r["gain_vs_otc_pct"]
        tv_mat[ik, ia] = r["Tg_tv_mnm"]
        conv_mat[ik, ia] = r["conv_time_s"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    panels = [
        (gain_mat, "Energy Gain vs. OTC [%]", "YlGn", "{:+.2f}"),
        (conv_mat, "1% Band Convergence Time [s]", "YlOrRd", "{:.0f}"),
        (tv_mat, "Torque Total Variation [MN·m]", "PuBu", "{:.2f}"),
    ]
    for ax, (mat, title, cmap, fmt) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(a_vals)))
        ax.set_xticklabels([f"{a:.2f}" for a in a_vals])
        ax.set_yticks(range(len(k_vals)))
        ax.set_yticklabels([f"{k:.2f}" for k in k_vals])
        ax.set_xlabel("Dither Amplitude $a$ [N·m/(rad/s)$^2$]")
        ax.set_ylabel("Adaptation Gain $k$ [-]")
        ax.set_title(title)
        for i in range(len(k_vals)):
            for j in range(len(a_vals)):
                val = mat[i, j]
                txt = "N/A" if np.isnan(val) else fmt.format(val)
                ax.text(j, i, txt, ha="center", va="center", color="black", fontsize=9.2, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("ESC Hyperparameter Sensitivity Study (Step Wind, Moderate Mismatch, Low Noise)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
