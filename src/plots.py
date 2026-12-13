"""Publication-ready matplotlib figures for report and slides."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch

from src.cp_models import load_nrel_cp_table
from src.plant import TurbineParams, k_opt_hss
from src.wind import kaimal_psd

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def plot_cp_curves(suite: dict, out_path: Path):
    """Fig 1: NREL 5-MW table (beta=0), fitted nominal Cp, and perturbed true curves."""
    tsr_tab, cp_tab = load_nrel_cp_table()
    lam = np.linspace(2.0, 14.5, 600)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(tsr_tab, cp_tab, s=24, color="black", zorder=5, label="NREL 5-MW table ($\\beta=0^\\circ$)")
    styles = [
        ("none", "Nominal / 0% mismatch (Slootweg fit)", "#1f77b4", "-"),
        ("moderate", "Moderate mismatch ($\\lambda_{\\mathrm{opt}}$ +12%, $C_p$ $\\times$0.92)", "#ff7f0e", "--"),
        ("large", "Large mismatch ($\\lambda_{\\mathrm{opt}}$ -18%, $C_p$ $\\times$0.85, shape)", "#d62728", "-."),
    ]
    for key, label, color, ls in styles:
        m = suite[key]
        ax.plot(lam, m(lam), color=color, linestyle=ls, lw=2.0, label=label)
        ax.plot(m.lam_opt, m.cp_max, "o", color=color, ms=7, mec="white", mew=1.0)

    ax.set_xlabel("Tip-Speed Ratio $\\lambda$ [-]")
    ax.set_ylabel("Power Coefficient $C_p(\\lambda, 0^\\circ)$ [-]")
    ax.set_title("NREL 5-MW Aerodynamic $C_p(\\lambda)$ Curves (Nominal vs. Perturbed Plant)")
    ax.set_xlim(2.0, 14.5)
    ax.set_ylim(-0.05, 0.54)
    ax.legend(loc="lower center")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_wind_and_psd(t: np.ndarray, winds: dict, out_path: Path):
    """Fig 2: Step, ramp, and Kaimal turbulent wind + empirical vs. theoretical PSD."""
    dt = float(t[1] - t[0])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    ax = axes[0]
    ax.plot(t, winds["step"], label="Step ($7\\to 9$ m/s)", lw=1.8)
    ax.plot(t, winds["ramp"], label="Ramp ($6.5\\to 9.5$ m/s)", lw=1.8)
    ax.plot(t, winds["turb"], label="Kaimal ($\\bar{v}=8$ m/s, TI=12%)", lw=0.9, alpha=0.85)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Hub-Height Wind Speed $v(t)$ [m/s]")
    ax.set_title("Region II Wind Scenarios")
    ax.set_ylim(4.0, 12.0)
    ax.legend(loc="upper left")

    ax = axes[1]
    u_fluct = winds["turb"] - np.mean(winds["turb"])
    f_emp, psd_emp = welch(u_fluct, fs=1.0 / dt, nperseg=4096)
    mask = f_emp > 1e-3
    f_th = np.logspace(-3, np.log10(f_emp[-1]), 400)
    psd_th = kaimal_psd(f_th, u_hub=8.0, ti=0.12, z_hub=90.0)
    ax.loglog(f_emp[mask], psd_emp[mask], color="#1f77b4", alpha=0.75, label="Synthesized (Welch PSD)")
    ax.loglog(f_th, psd_th, "r--", lw=2.0, label="IEC 61400-1 Kaimal (Eq. 21)")
    ax.set_xlabel("Frequency $f$ [Hz]")
    ax.set_ylabel("PSD $S_u(f)$ [(m/s)$^2$/Hz]")
    ax.set_title("Kaimal Turbulence Spectrum Verification ($L_u=340.2$ m)")
    ax.legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_scenario_comparison(
    sims: dict, suite: dict, params: TurbineParams, wind_name: str, mismatches: list[str], out_path: Path
):
    """Multi-panel ESC vs. OTC comparison for a given wind profile."""
    ncols = len(mismatches)
    fig, axes = plt.subplots(4, ncols, figsize=(5.4 * ncols, 9.5), sharex=True)
    if ncols == 1:
        axes = axes[:, None]

    for col, mname in enumerate(mismatches):
        m = suite[mname]
        K_true = k_opt_hss(m, params)
        otc = sims[(wind_name, mname, "low", "OTC")]
        esc = sims[(wind_name, mname, "low", "ESC")]
        t = otc["t"]

        # Row 0: Torque gain K
        ax = axes[0, col]
        ax.plot(t, otc["K_hat"], "k--", lw=1.4, label="OTC $K_{\\mathrm{nom}}$")
        ax.plot(t, esc["K_hat"], "#1f77b4", lw=1.8, label="ESC $\\hat{K}(t)$")
        ax.axhline(K_true, color="#2ca02c", ls=":", lw=1.6, label=f"True $K^*={K_true:.2f}$")
        ax.set_title(f"{wind_name.capitalize()} wind — {mname} mismatch (low noise)")
        if col == 0:
            ax.set_ylabel("Gain $K$ [N·m/(rad/s)$^2$]")
        ax.legend(loc="best", fontsize=8)

        # Row 1: Tip-speed ratio lambda
        ax = axes[1, col]
        ax.plot(t, otc["lam"], "k--", lw=1.2, alpha=0.8, label="OTC")
        ax.plot(t, esc["lam"], "#1f77b4", lw=1.4, label="ESC")
        ax.axhline(m.lam_opt, color="#2ca02c", ls=":", lw=1.6, label=f"True $\\lambda^*={m.lam_opt:.2f}$")
        if col == 0:
            ax.set_ylabel("TSR $\\lambda$ [-]")
        ax.legend(loc="best", fontsize=8)

        # Row 2: Electrical power
        ax = axes[2, col]
        ax.plot(t, otc["P_ideal_elec"] / 1e6, color="#2ca02c", ls=":", lw=1.2, alpha=0.7, label="Ideal MPPT")
        ax.plot(t, otc["P_elec"] / 1e6, "k--", lw=1.2, alpha=0.85, label="OTC")
        ax.plot(t, esc["P_elec"] / 1e6, "#1f77b4", lw=1.3, label="ESC")
        if col == 0:
            ax.set_ylabel("Power $P_e$ [MW]")
        ax.legend(loc="best", fontsize=8)

        # Row 3: Generator torque
        ax = axes[3, col]
        ax.plot(t, otc["Tg"] / 1e3, "k--", lw=1.1, alpha=0.85, label="OTC")
        ax.plot(t, esc["Tg"] / 1e3, "#1f77b4", lw=1.1, label="ESC")
        ax.set_xlabel("Time [s]")
        if col == 0:
            ax.set_ylabel("Gen. Torque $T_g$ [kN·m]")
        ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_noise_robustness(rows: list[dict], out_path: Path):
    """Fig 6: Energy loss vs. ideal MPPT and torque rate std across noise levels."""
    noises = ["none", "low", "high"]
    winds = ["step", "ramp", "turb"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))

    x = np.arange(len(noises))
    width = 0.13
    colors = {"OTC": "#555555", "ESC": "#1f77b4"}

    # Panel A: Energy loss vs ideal MPPT (moderate mismatch)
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
            ax.bar(x + offset, vals, width, label=f"{w}-{ctrl}", alpha=0.85, hatch=hatch)
    ax.set_xticks(x)
    ax.set_xticklabels(["No noise", "Low noise", "High noise"])
    ax.set_ylabel("Energy Loss vs. Ideal MPPT [%]")
    ax.set_title("Energy Loss Under Noise (Moderate Mismatch)")
    ax.legend(ncol=3, fontsize=8)

    # Panel B: Torque rate std (moderate mismatch)
    ax = axes[1]
    for wi, w in enumerate(winds):
        for ci, ctrl in enumerate(["OTC", "ESC"]):
            vals = [
                next(r["dTg_std_nms"] for r in rows
                     if r["wind"] == w and r["mismatch"] == "moderate"
                     and r["noise"] == ns and r["controller"] == ctrl)
                for ns in noises
            ]
            offset = (wi * 2 + ci - 2.5) * width
            hatch = "" if ctrl == "ESC" else "//"
            ax.bar(x + offset, vals, width, label=f"{w}-{ctrl}", alpha=0.85, hatch=hatch)
    ax.set_xticks(x)
    ax.set_xticklabels(["No noise", "Low noise", "High noise"])
    ax.set_ylabel("Torque Rate Std $\\mathrm{std}(\\dot{T}_g)$ [N·m/s]")
    ax.set_title("Control Effort Variation Under Noise (Moderate Mismatch)")
    ax.legend(ncol=3, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity(sens_rows: list[dict], k_vals: list[float], a_vals: list[float], out_path: Path):
    """Fig 7: 2D heatmaps of ESC adaptation gain k vs. dither amplitude a."""
    gain_mat = np.zeros((len(k_vals), len(a_vals)))
    tv_mat = np.zeros((len(k_vals), len(a_vals)))
    conv_mat = np.zeros((len(k_vals), len(a_vals)))

    for r in sens_rows:
        ik = k_vals.index(r["k_gain"])
        ia = a_vals.index(r["a"])
        gain_mat[ik, ia] = r["gain_vs_otc_pct"]
        tv_mat[ik, ia] = r["Tg_tv_mnm"]
        conv_mat[ik, ia] = r["conv_time_s"]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0))
    panels = [
        (gain_mat, "Energy Gain vs. OTC [%]", "YlGn", "{:+.2f}"),
        (conv_mat, "Convergence Time [s]", "YlOrRd", "{:.0f}"),
        (tv_mat, "Torque Total Variation [MN·m]", "PuBu", "{:.2f}"),
    ]
    for ax, (mat, title, cmap, fmt) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(a_vals)))
        ax.set_xticklabels([f"{a:.2f}" for a in a_vals])
        ax.set_yticks(range(len(k_vals)))
        ax.set_yticklabels([f"{k:.2f}" for k in k_vals])
        ax.set_xlabel("Dither Amplitude $a$ [N·m/(rad/s)$^2$]")
        ax.set_ylabel("Adaptation Gain $k$")
        ax.set_title(title)
        for i in range(len(k_vals)):
            for j in range(len(a_vals)):
                val = mat[i, j]
                txt = "N/A" if np.isnan(val) else fmt.format(val)
                ax.text(j, i, txt, ha="center", va="center", color="black", fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("ESC Sensitivity Study (Step Wind, Moderate Mismatch, Low Noise)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
