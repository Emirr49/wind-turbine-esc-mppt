"""Mandatory side-by-side physical animation: Baseline OTC vs. Adaptive ESC
under IEC Kaimal turbulent wind (moderate aerodynamic mismatch, low noise).

Automatically configures bundled ffmpeg via imageio-ffmpeg when system ffmpeg
is unavailable, generating MP4, PowerPoint-ready GIF, and a report still frame.
"""
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
if shutil.which("ffmpeg") is None:
    try:
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Rectangle
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

from src.cp_models import build_cp_suite
from src.plant import TurbineParams, k_opt_hss
from src.wind import NOISE_LEVELS, generate_kaimal_wind
from src.controllers import ESCConfig, ESCController, OTCController, simulate_closed_loop


def _draw_turbine_static(ax, title: str, accent: str):
    """Draw static ground, tapered tower, nacelle, and dynamic rotor artists."""
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.68, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", color=accent, pad=6)

    ax.plot([-1.4, 1.4], [-1.50, -1.50], color="#444444", lw=2.0)
    tower = Polygon([[-0.11, -1.50], [0.11, -1.50], [0.055, 0.0], [-0.055, 0.0]],
                    closed=True, fc="#b0b8c0", ec="#444444", lw=1.2, zorder=2)
    ax.add_patch(tower)
    nacelle = Rectangle((-0.11, -0.06), 0.22, 0.12, fc="#7a8490", ec="#333333", lw=1.0, zorder=3)
    ax.add_patch(nacelle)

    blades = []
    for _ in range(3):
        poly = Polygon([[0, 0], [0, 0], [0, 0], [0, 0]], closed=True,
                       fc=accent, ec="#222222", lw=0.8, alpha=0.92, zorder=4)
        ax.add_patch(poly)
        blades.append(poly)

    hub = Circle((0.0, 0.0), 0.075, fc="#222222", ec="white", lw=1.0, zorder=5)
    ax.add_patch(hub)

    arrows = []
    for y_pos in [0.75, 0.0, -0.65]:
        arr = ax.annotate(
            "", xy=(-1.05, y_pos), xytext=(-1.50, y_pos),
            arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.25", color="#0077cc", lw=2.0),
            zorder=1,
        )
        arrows.append((arr, y_pos))

    info_txt = ax.text(
        0.0, -1.62, "", ha="center", va="top", fontsize=8.7, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f7f9fb", ec=accent, lw=1.0),
    )
    return blades, arrows, info_txt


def _blade_vertices(angle_rad: float, length: float = 1.05):
    """Return 4 vertices of a tapered wind turbine blade at `angle_rad`."""
    ca, sa = np.cos(angle_rad), np.sin(angle_rad)
    nx, ny = -sa, ca
    p0 = (0.06 * ca + 0.045 * nx, 0.06 * sa + 0.045 * ny)
    p1 = (length * ca + 0.012 * nx, length * sa + 0.012 * ny)
    p2 = (length * ca - 0.012 * nx, length * sa - 0.012 * ny)
    p3 = (0.06 * ca - 0.045 * nx, 0.06 * sa - 0.045 * ny)
    return [p0, p1, p2, p3]


def build_animation(
    otc: dict,
    esc: dict,
    K_true: float,
    lam_true: float,
    mp4_path: Path,
    gif_path: Path,
    still_path: Path,
    scenario_label: str = "Kaimal Wind (Moderate Mismatch, Low Noise)",
    n_frames: int = 300,
    fps_mp4: int = 20,
):
    """Render synchronized side-by-side physical animation to MP4, GIF, and PNG."""
    t = otc["t"]
    dt = float(t[1] - t[0])
    idx_frames = np.linspace(0, len(t) - 1, n_frames, dtype=int)
    sim_duration = float(t[-1] - t[0])
    vid_duration = n_frames / fps_mp4
    time_scale = sim_duration / vid_duration

    dt_vis = 1.0 / fps_mp4
    theta_otc = np.cumsum(otc["omega"][idx_frames] * dt_vis)
    theta_esc = np.cumsum(esc["omega"][idx_frames] * dt_vis)

    E_otc = np.cumsum(otc["P_elec"]) * dt / 3.6e9
    E_esc = np.cumsum(esc["P_elec"]) * dt / 3.6e9

    fig = plt.figure(figsize=(12.8, 7.3), dpi=115)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.45, 0.85, 0.85], hspace=0.44, wspace=0.32)

    ax_otc = fig.add_subplot(gs[0, 0:2])
    ax_esc = fig.add_subplot(gs[0, 2:4])
    ax_wind = fig.add_subplot(gs[1, 0:2])
    ax_K = fig.add_subplot(gs[1, 2:4])
    ax_lam = fig.add_subplot(gs[2, 0:2])
    ax_P = fig.add_subplot(gs[2, 2:4])

    blades_otc, arrows_otc, txt_otc = _draw_turbine_static(ax_otc, "Baseline OTC (Fixed Nominal Gain K)", "#555555")
    blades_esc, arrows_esc, txt_esc = _draw_turbine_static(ax_esc, "Adaptive Perturbation ESC (Model-Free)", "#1f77b4")

    s = slice(None, None, 20)
    ax_wind.plot(t[s], otc["wind"][s], color="#0077cc", lw=1.0)
    ax_wind.set_ylabel("Wind $v$ [m/s]")
    ax_wind.set_title("Hub-Height Kaimal Wind ($\\bar{v}=8.2$ m/s, TI = 10%)", fontsize=9.5)
    ax_wind.set_xlim(0, t[-1])
    ax_wind.set_ylim(5.0, 11.2)
    ax_wind.grid(True, alpha=0.3)

    ax_K.plot(t[s], otc["K_hat"][s], "k--", lw=1.3, label="OTC $K_{\\mathrm{nom}}$")
    ax_K.plot(t[s], esc["K_hat"][s], "#1f77b4", lw=1.8, label="ESC $\\hat{K}(t)$")
    ax_K.axhline(K_true, color="#2ca02c", ls=":", lw=1.7, label=f"True $K^*={K_true:.2f}$")
    ax_K.set_ylabel("Gain $K$ [N·m/(rad/s)$^2$]")
    ax_K.set_title("Control Variable Adaptation $\\hat{K}(t)$", fontsize=9.5)
    ax_K.set_xlim(0, t[-1])
    k_lo = min(float(np.min(esc["K_hat"])), K_true, float(otc["K_hat"][0])) - 0.25
    k_hi = max(float(np.max(esc["K_hat"])), K_true, float(otc["K_hat"][0])) + 0.30
    ax_K.set_ylim(k_lo, k_hi)
    ax_K.legend(loc="best", fontsize=8, ncol=3)
    ax_K.grid(True, alpha=0.3)

    ax_lam.plot(t[s], otc["lam"][s], "k--", lw=1.1, alpha=0.80, label="OTC $\\lambda(t)$")
    ax_lam.plot(t[s], esc["lam"][s], "#1f77b4", lw=1.2, alpha=0.90, label="ESC $\\lambda(t)$")
    ax_lam.axhline(lam_true, color="#2ca02c", ls=":", lw=1.7, label=f"Target $\\lambda^*={lam_true:.2f}$")
    ax_lam.set_xlabel("Time [s]")
    ax_lam.set_ylabel("TSR $\\lambda$ [-]")
    ax_lam.set_title("Tip-Speed Ratio Tracking vs. True Optimum", fontsize=9.5)
    ax_lam.set_xlim(0, t[-1])
    ax_lam.legend(loc="best", fontsize=8, ncol=3)
    ax_lam.grid(True, alpha=0.3)

    ax_P.plot(t[s], otc["P_ideal_elec"][s] / 1e6, color="#2ca02c", ls=":", lw=1.0, alpha=0.65, label="Ideal MPPT")
    ax_P.plot(t[s], otc["P_elec"][s] / 1e6, "k--", lw=1.1, alpha=0.85, label="OTC")
    ax_P.plot(t[s], esc["P_elec"][s] / 1e6, "#1f77b4", lw=1.2, label="ESC")
    ax_P.set_xlabel("Time [s]")
    ax_P.set_ylabel("Power $P_e$ [MW]")
    ax_P.set_title("Generated Electrical Power Output", fontsize=9.5)
    ax_P.set_xlim(0, t[-1])
    ax_P.set_ylim(0.2, 3.8)
    ax_P.legend(loc="upper right", fontsize=8, ncol=3)
    ax_P.grid(True, alpha=0.3)

    cursors = [ax.axvline(0.0, color="#d62728", lw=1.5, zorder=10) for ax in (ax_wind, ax_K, ax_lam, ax_P)]
    suptitle = fig.suptitle("", fontsize=11.2, fontweight="bold", y=0.985)

    def update(frame_idx: int):
        k = int(idx_frames[frame_idx])
        ti = float(t[k])
        v = float(otc["wind"][k])

        suptitle.set_text(
            f"NREL 5-MW Region II MPPT — {scenario_label}  |  t = {ti:6.1f} s  |  v = {v:4.2f} m/s\n"
            f"[Time playback: {time_scale:.1f}x real-time | Visual rotor spin: 1.0x real-time omega(t) (no exaggeration)]"
        )

        for b_idx, poly in enumerate(blades_otc):
            poly.set_xy(_blade_vertices(theta_otc[frame_idx] + b_idx * 2.0 * np.pi / 3.0))
        for b_idx, poly in enumerate(blades_esc):
            poly.set_xy(_blade_vertices(theta_esc[frame_idx] + b_idx * 2.0 * np.pi / 3.0))

        arr_len = 0.25 + 0.40 * np.clip((v - 5.5) / 5.2, 0.0, 1.0)
        for arrows in (arrows_otc, arrows_esc):
            for arr, y_pos in arrows:
                arr.xy = (-1.50 + arr_len, y_pos)

        txt_otc.set_text(
            f"omega={otc['omega_rpm'][k]:5.2f} rpm | lam={otc['lam'][k]:4.2f} (opt {lam_true:.2f})\n"
            f"K={otc['K_hat'][k]:4.2f} | Tg={otc['Tg'][k]/1e3:5.1f} kNm | Pe={otc['P_elec'][k]/1e6:4.2f} MW | E={E_otc[k]:.3f} MWh"
        )
        txt_esc.set_text(
            f"omega={esc['omega_rpm'][k]:5.2f} rpm | lam={esc['lam'][k]:4.2f} (opt {lam_true:.2f})\n"
            f"K={esc['K_hat'][k]:4.2f} | Tg={esc['Tg'][k]/1e3:5.1f} kNm | Pe={esc['P_elec'][k]/1e6:4.2f} MW | E={E_esc[k]:.3f} MWh"
        )

        for c in cursors:
            c.set_xdata([ti, ti])
        return []

    still_path.parent.mkdir(parents=True, exist_ok=True)
    update(int(0.80 * (n_frames - 1)))
    fig.savefig(still_path, dpi=160, bbox_inches="tight")

    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    anim_mp4 = FuncAnimation(fig, update, frames=n_frames, blit=False)
    anim_mp4.save(mp4_path, writer=FFMpegWriter(fps=fps_mp4, bitrate=1800))

    gif_frames = list(range(0, n_frames, 2))
    anim_gif = FuncAnimation(fig, update, frames=gif_frames, blit=False)
    anim_gif.save(gif_path, writer=PillowWriter(fps=12))
    plt.close(fig)


def run_animation():
    params = TurbineParams()
    suite, _, _, _ = build_cp_suite()
    K_nom = k_opt_hss(suite["nominal"], params)
    cp_true = suite["moderate"]

    dt = 0.05
    t = np.arange(0.0, 1200.0, dt)
    wind = generate_kaimal_wind(t, seed=42)

    otc = simulate_closed_loop(OTCController(K_nom, params), cp_true, t, wind, params, NOISE_LEVELS["low"], noise_seed=100)
    esc = simulate_closed_loop(ESCController(ESCConfig(K_init=K_nom), params), cp_true, t, wind, params, NOISE_LEVELS["low"], noise_seed=100)

    root = Path(__file__).resolve().parents[1]
    mp4_path = root / "results/animations/turbine_esc_vs_otc_turb.mp4"
    gif_path = root / "results/animations/turbine_esc_vs_otc_turb.gif"
    still_path = root / "results/figures/fig10_animation_frame.png"

    build_animation(otc, esc, k_opt_hss(cp_true, params), cp_true.lam_opt, mp4_path, gif_path, still_path)


if __name__ == "__main__":
    run_animation()
