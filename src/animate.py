"""Mandatory side-by-side physical animation: Baseline OTC vs. Adaptive ESC
under Kaimal turbulent wind (large aerodynamic mismatch, low noise).

Outputs:
- results/animations/turbine_esc_vs_otc_turb.mp4  (20 fps, 60x time playback)
- results/animations/turbine_esc_vs_otc_turb.gif  (12 fps, PowerPoint-ready)
- results/figures/fig08_animation_frame.png       (representative report still)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Rectangle
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

from src.cp_models import build_cp_suite
from src.plant import TurbineParams, k_opt_hss
from src.wind import NOISE_LEVELS, generate_kaimal_wind
from src.controllers import ESCConfig, ESCController, OTCController, simulate_closed_loop


def _draw_turbine_static(ax, title: str, accent: str):
    """Draw static tower, ground, nacelle, and initialize dynamic rotor artists."""
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.65, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", color=accent, pad=6)

    # Ground line & tapered tower
    ax.plot([-1.4, 1.4], [-1.50, -1.50], color="#444444", lw=2.0)
    tower = Polygon([[-0.11, -1.50], [0.11, -1.50], [0.055, 0.0], [-0.055, 0.0]],
                    closed=True, fc="#b0b8c0", ec="#444444", lw=1.2, zorder=2)
    ax.add_patch(tower)
    nacelle = Rectangle((-0.11, -0.06), 0.22, 0.12, fc="#7a8490", ec="#333333", lw=1.0, zorder=3)
    ax.add_patch(nacelle)

    # 3 tapered blades (updated each frame)
    blades = []
    for _ in range(3):
        poly = Polygon([[0, 0], [0, 0], [0, 0], [0, 0]], closed=True,
                       fc=accent, ec="#222222", lw=0.8, alpha=0.92, zorder=4)
        ax.add_patch(poly)
        blades.append(poly)

    hub = Circle((0.0, 0.0), 0.075, fc="#222222", ec="white", lw=1.0, zorder=5)
    ax.add_patch(hub)

    # Wind arrows (3 horizontal arrows on the left)
    arrows = []
    for y_pos in [0.75, 0.0, -0.65]:
        arr = ax.annotate(
            "", xy=(-1.05, y_pos), xytext=(-1.50, y_pos),
            arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.25", color="#0077cc", lw=2.0),
            zorder=1,
        )
        arrows.append((arr, y_pos))

    info_txt = ax.text(
        0.0, -1.62, "", ha="center", va="top", fontsize=8.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f7f9fb", ec=accent, lw=1.0),
    )
    return blades, arrows, info_txt


def _blade_vertices(angle_rad: float, length: float = 1.05):
    """Return 4 vertices of a tapered wind turbine blade at `angle_rad`."""
    ca, sa = np.cos(angle_rad), np.sin(angle_rad)
    # Normal vector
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
    n_frames: int = 360,
    fps_mp4: int = 20,
):
    """Render synchronized side-by-side animation to MP4, GIF, and a still frame."""
    t = otc["t"]
    dt = float(t[1] - t[0])
    idx_frames = np.linspace(0, len(t) - 1, n_frames, dtype=int)
    sim_duration = float(t[-1] - t[0])
    vid_duration = n_frames / fps_mp4
    time_scale = sim_duration / vid_duration  # e.g., 1200 / 18 = 66.7x

    # Integrate visual rotor angle at 1x real-time omega(t) per video frame
    dt_vis = 1.0 / fps_mp4
    theta_otc = np.cumsum(otc["omega"][idx_frames] * dt_vis)
    theta_esc = np.cumsum(esc["omega"][idx_frames] * dt_vis)

    # Cumulative electrical energy [MWh]
    E_otc = np.cumsum(otc["P_elec"]) * dt / 3.6e9
    E_esc = np.cumsum(esc["P_elec"]) * dt / 3.6e9

    fig = plt.figure(figsize=(12.8, 7.2), dpi=120)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.45, 0.85, 0.85], hspace=0.42, wspace=0.32)

    ax_otc = fig.add_subplot(gs[0, 0:2])
    ax_esc = fig.add_subplot(gs[0, 2:4])
    ax_wind = fig.add_subplot(gs[1, 0:2])
    ax_K = fig.add_subplot(gs[1, 2:4])
    ax_P = fig.add_subplot(gs[2, 0:2])
    ax_Tg = fig.add_subplot(gs[2, 2:4])

    blades_otc, arrows_otc, txt_otc = _draw_turbine_static(ax_otc, "Baseline OTC (Fixed Nominal K)", "#555555")
    blades_esc, arrows_esc, txt_esc = _draw_turbine_static(ax_esc, "Adaptive ESC (Model-Free)", "#1f77b4")

    # Background time-series plots (downsampled for fast drawing)
    s = slice(None, None, 20)
    ax_wind.plot(t[s], otc["wind"][s], color="#0077cc", lw=1.0)
    ax_wind.set_ylabel("Wind $v$ [m/s]")
    ax_wind.set_title("Hub-Height Kaimal Wind (TI = 12%, $L_u$ = 340.2 m)", fontsize=9.5)
    ax_wind.set_xlim(0, t[-1])
    ax_wind.set_ylim(4.0, 12.0)
    ax_wind.grid(True, alpha=0.3)

    ax_K.plot(t[s], otc["K_hat"][s], "k--", lw=1.2, label="OTC $K_{\\mathrm{nom}}$")
    ax_K.plot(t[s], esc["K_hat"][s], "#1f77b4", lw=1.6, label="ESC $\\hat{K}(t)$")
    ax_K.axhline(K_true, color="#2ca02c", ls=":", lw=1.5, label=f"True $K^*={K_true:.2f}$")
    ax_K.set_ylabel("Gain $K$ [N·m/(rad/s)$^2$]")
    ax_K.set_title("Torque Gain Adaptation", fontsize=9.5)
    ax_K.set_xlim(0, t[-1])
    ax_K.set_ylim(1.2, 3.6)
    ax_K.legend(loc="upper left", fontsize=8, ncol=3)
    ax_K.grid(True, alpha=0.3)

    ax_P.plot(t[s], otc["P_ideal_elec"][s] / 1e6, color="#2ca02c", ls=":", lw=1.0, alpha=0.65, label="Ideal MPPT")
    ax_P.plot(t[s], otc["P_elec"][s] / 1e6, "k--", lw=1.1, alpha=0.85, label="OTC")
    ax_P.plot(t[s], esc["P_elec"][s] / 1e6, "#1f77b4", lw=1.2, label="ESC")
    ax_P.set_xlabel("Time [s]")
    ax_P.set_ylabel("Power $P_e$ [MW]")
    ax_P.set_title("Electrical Power Output", fontsize=9.5)
    ax_P.set_xlim(0, t[-1])
    ax_P.set_ylim(0.0, 4.2)
    ax_P.legend(loc="upper right", fontsize=8, ncol=3)
    ax_P.grid(True, alpha=0.3)

    ax_Tg.plot(t[s], otc["Tg"][s] / 1e3, "k--", lw=1.0, alpha=0.8, label="OTC")
    ax_Tg.plot(t[s], esc["Tg"][s] / 1e3, "#1f77b4", lw=1.0, label="ESC")
    ax_Tg.set_xlabel("Time [s]")
    ax_Tg.set_ylabel("Torque $T_g$ [kN·m]")
    ax_Tg.set_title("Generator Torque (Max 47.4 kN·m)", fontsize=9.5)
    ax_Tg.set_xlim(0, t[-1])
    ax_Tg.set_ylim(0.0, 50.0)
    ax_Tg.legend(loc="upper right", fontsize=8, ncol=2)
    ax_Tg.grid(True, alpha=0.3)

    # Moving vertical time cursors
    cursors = [ax.axvline(0.0, color="#d62728", lw=1.5, zorder=10) for ax in (ax_wind, ax_K, ax_P, ax_Tg)]

    suptitle = fig.suptitle("", fontsize=11.5, fontweight="bold", y=0.985)

    def update(frame_idx: int):
        k = int(idx_frames[frame_idx])
        ti = float(t[k])
        v = float(otc["wind"][k])

        suptitle.set_text(
            f"NREL 5-MW Region II MPPT — Kaimal Wind (Large Mismatch, Low Noise)  |  "
            f"t = {ti:6.1f} s  |  v = {v:4.2f} m/s\n"
            f"[Time playback: {time_scale:.1f}x real-time | Rotor visual spin: 1x real-time omega(t)]"
        )

        # Update rotors
        for b_idx, poly in enumerate(blades_otc):
            poly.set_xy(_blade_vertices(theta_otc[frame_idx] + b_idx * 2.0 * np.pi / 3.0))
        for b_idx, poly in enumerate(blades_esc):
            poly.set_xy(_blade_vertices(theta_esc[frame_idx] + b_idx * 2.0 * np.pi / 3.0))

        # Scale wind arrow lengths with wind speed v in [4.5, 11.2] m/s
        arr_len = 0.25 + 0.40 * np.clip((v - 4.5) / 6.7, 0.0, 1.0)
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

    # Save representative still frame near t = 900 s (after ESC adaptation)
    still_path.parent.mkdir(parents=True, exist_ok=True)
    update(int(0.75 * (n_frames - 1)))
    fig.savefig(still_path, dpi=150, bbox_inches="tight")

    # Save MP4 (full n_frames at fps_mp4)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    anim_mp4 = FuncAnimation(fig, update, frames=n_frames, blit=False)
    anim_mp4.save(mp4_path, writer=FFMpegWriter(fps=fps_mp4, bitrate=1800))

    # Save GIF (half the frames at 12 fps so PowerPoint embeds smoothly)
    gif_frames = list(range(0, n_frames, 2))
    anim_gif = FuncAnimation(fig, update, frames=gif_frames, blit=False)
    anim_gif.save(gif_path, writer=PillowWriter(fps=12))
    plt.close(fig)


def run_animation():
    params = TurbineParams()
    suite, _ = build_cp_suite()
    K_nom = k_opt_hss(suite["nominal"], params)
    cp_true = suite["large"]

    dt = 0.05
    t = np.arange(0.0, 1200.0, dt)
    wind = generate_kaimal_wind(t, u_hub=8.0, ti=0.12, z_hub=params.z_hub, seed=42)

    otc = simulate_closed_loop(OTCController(K_nom, params), cp_true, t, wind, params, NOISE_LEVELS["low"], noise_seed=100)
    esc = simulate_closed_loop(ESCController(ESCConfig(K_init=K_nom), params), cp_true, t, wind, params, NOISE_LEVELS["low"], noise_seed=100)

    mp4_path = Path("results/animations/turbine_esc_vs_otc_turb.mp4")
    gif_path = Path("results/animations/turbine_esc_vs_otc_turb.gif")
    still_path = Path("results/figures/fig08_animation_frame.png")

    print("Rendering MP4, GIF, and still frame (takes ~30-45 s)...")
    build_animation(otc, esc, k_opt_hss(cp_true, params), cp_true.lam_opt, mp4_path, gif_path, still_path)
    print(f"Saved: {mp4_path}, {gif_path}, {still_path}")


if __name__ == "__main__":
    run_animation()
