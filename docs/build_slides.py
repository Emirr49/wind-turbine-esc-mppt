"""Generate 16-slide KON 447 Term Project PowerPoint (.pptx) with embedded GIF."""
import csv
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parents[1]
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"
ANIM_GIF = ROOT / "results/animations/turbine_esc_vs_otc_turb.gif"
OUT_PATH = ROOT / "docs/KON447_Term_Project_Slides.pptx"

NAVY = RGBColor(0x1F, 0x4E, 0x79)
DARK = RGBColor(0x22, 0x22, 0x22)
GRAY = RGBColor(0x55, 0x55, 0x55)


def load_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def add_title_slide(prs, title: str, subtitle: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tb = slide.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(34)
    p.font.bold = True
    p.font.color.rgb = NAVY

    sb = slide.shapes.add_textbox(Inches(0.8), Inches(4.1), Inches(11.7), Inches(2.2))
    stf = sb.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.size = Pt(18)
    sp.font.color.rgb = GRAY


def add_header(slide, title: str):
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.3), Inches(12.1), Inches(0.7))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = NAVY


def add_bullets(slide, items: list[str], left=0.6, top=1.2, width=12.0, height=5.6, font_size=17):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {text}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = DARK
        p.space_after = Pt(10)


def add_image_slide(prs, title: str, img_path: Path, caption: str, bullets: list[str] | None = None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, title)
    if bullets:
        slide.shapes.add_picture(str(img_path), Inches(0.5), Inches(1.15), width=Inches(7.7))
        add_bullets(slide, bullets, left=8.4, top=1.25, width=4.5, height=5.5, font_size=15)
    else:
        # Fit height cleanly inside slide frame
        slide.shapes.add_picture(str(img_path), Inches(0.8), Inches(1.05), height=Inches(5.75))
    cb = slide.shapes.add_textbox(Inches(0.6), Inches(6.95), Inches(12.1), Inches(0.4))
    cp = cb.text_frame.paragraphs[0]
    cp.text = caption
    cp.font.size = Pt(12)
    cp.font.italic = True
    cp.font.color.rgb = GRAY


def build_slides():
    metrics = load_csv(TAB_DIR / "metrics_summary.csv")
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Slide 1: Title
    add_title_slide(
        prs,
        "Extremum-Seeking Control of a Nonlinear Wind Turbine\nunder Turbulent Wind and Aerodynamic Uncertainty",
        "KON 447 — Data-Driven Control Systems Term Project\n"
        "Student(s): [PLACEHOLDER — INSERT NAME(S) & ID(S)]\n"
        "16 December 2026  |  All data are simulated",
    )

    # Slide 2: Problem & Motivation
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s, "1. Problem & Motivation")
    add_bullets(s, [
        "Below rated wind (Region II, v < 11.4 m/s), wind turbines maximize aerodynamic power capture.",
        "Standard Optimal Torque Control (OTC: T_g = K_opt * omega_g^2) relies on an offline Cp(lambda) model.",
        "Blade erosion, icing, and fouling shift the true Cp(lambda) peak — causing permanent energy loss under fixed OTC.",
        "Goal: Implement model-free Extremum-Seeking Control (ESC) on the NREL 5-MW turbine using only measured speed and power (no true lambda_opt, Cp_max, or K_opt).",
        "Evaluate across step, ramp, and IEC Kaimal turbulent winds, 3 mismatch levels, and 3 noise levels.",
    ])

    # Slide 3: Physical System (NREL 5-MW)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s, "2. Physical System: One-Mass NREL 5-MW Turbine")
    add_bullets(s, [
        "Drivetrain dynamics (Jonkman et al. 2009 Eq. 7-5):  J * d(omega)/dt = T_aero - N * T_g.",
        "Aerodynamic torque:  T_aero = 0.5 * rho * pi * R^3 * (Cp(lambda)/lambda) * v^2,   lambda = omega * R / v.",
        "Parameters: R = 63 m, z_hub = 90 m, N = 97:1, eta_g = 94.4%, J = 4.047e7 kg*m^2, beta = 0 deg.",
        "Enforced constraints: 0 <= T_g <= 47,402.91 N*m, |dT_g/dt| <= 15,000 N*m/s, 6.9 <= omega <= 12.1 rpm.",
        "Open-loop Region II verification matches ideal steady-state power (0.73–4.51 MW) to 3 decimals.",
    ])

    # Slide 4: Cp Models & Uncertainty
    add_image_slide(
        prs, "3. Nominal vs. Perturbed Aerodynamic Cp(lambda) Models",
        FIG_DIR / "fig01_cp_curves.png",
        "Slootweg et al. (2003) Eqs. (4)-(5) fitted to ROSCO NREL 5-MW beta=0 table (R^2 = 0.9955).",
        bullets=[
            "Nominal ('none'): lam_opt = 8.07, Cp_max = 0.470, K* = 1.872.",
            "Moderate mismatch: lam_opt +12% (9.04), Cp x0.92 (0.433), K* = 1.226.",
            "Large mismatch: lam_opt -18% (6.62), Cp x0.85 + sharper peak (0.357), K* = 2.577.",
            "OTC stays locked at K_nom = 1.872; ESC must discover K* online.",
        ],
    )

    # Slide 5: Theory — ESC & Inertial Feedthrough Insight
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s, "4. Theory: Perturbation-Based ESC & Inertial Power Compensation")
    add_bullets(s, [
        "Adapting torque gain K (T_g = (K_hat + a*sin(omega_d*t)) * omega_g^2) naturally tracks wind changes.",
        "Critical physical trap: Raw electrical power P_e = eta_g * N^3 * K * omega^3 has a positive direct feedthrough (dP_e/dK > 0) due to rotor kinetic energy exchange, biasing naive ESC above K*.",
        "Solution (model-free): Matched LPF (tau_f = 0.8 s) on P_meas and KE = 0.5*J*omega_meas^2 reconstructs filtered aerodynamic power P_aero_hat = F(s)(P_meas/eta_g) + s*F(s)(KE).",
        "Objective y = ln(P_aero_hat) turns v^3*Cp into additive 3*ln(v) + ln(Cp), followed by HPF -> smooth tanh gust limiter -> demodulation sin(omega_d*t - phi) -> LPF -> integrator.",
    ])

    # Slide 6: Wind & Noise Modeling
    add_image_slide(
        prs, "5. Wind Profiles & IEC 61400-1 Kaimal PSD Verification",
        FIG_DIR / "fig02_wind_kaimal_psd.png",
        "Kaimal PSD verified against TurbSim v1.50 (Jonkman 2009, Eqs. 6, 21–23): L_u = 340.2 m, sigma_1 = TI * u_hub.",
    )

    # Slide 7: Implementation
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s, "6. Implementation & Reproducibility")
    add_bullets(s, [
        "100% own Python code (numpy, scipy, matplotlib, Pillow) — no control toolboxes or Simulink.",
        "4th-order Runge-Kutta (RK4) integration at dt = 0.05 s over T = 1200 s (24,000 steps/run).",
        "ESC tuning: omega_d = 0.18 rad/s (T_d = 34.9 s), a = 0.22, k = 0.45, omega_h = 0.10, omega_l = 0.012, phi = 1.18 rad, tau_f = 0.8 s.",
        "Fixed seeds (wind=42, noise=100); `python3 run_all.py` reproduces all 70 runs, CSVs, plots, and MP4/GIF in ~75 s.",
        "Modular repo: src/{cp_models, plant, wind, controllers, metrics, plots, animate}.py + tests/.",
    ])

    # Slide 8: Step Wind Results
    add_image_slide(
        prs, "7. Results: Step Wind (7 -> 9 m/s, Low Noise)",
        FIG_DIR / "fig03_step_response.png",
        "ESC adapts K_hat downward on moderate (+1.94% energy) and upward on large (+0.55% energy).",
    )

    # Slide 9: Ramp Wind Results
    add_image_slide(
        prs, "8. Results: Ramp Wind (6.5 -> 9.5 m/s, Low Noise)",
        FIG_DIR / "fig04_ramp_response.png",
        "ESC tracks K* smoothly during continuous wind ramp (+1.80% on moderate, +0.72% on large).",
    )

    # Slide 10: Turbulent Wind Results
    add_image_slide(
        prs, "9. Results: Kaimal Turbulent Wind (TI = 12%, Low Noise)",
        FIG_DIR / "fig05_turbulent_response.png",
        "ESC gains +1.38% on large mismatch; finite-horizon turbulence at omega_d introduces ~+0.7 bias on moderate.",
    )

    # Slide 11: Noise Robustness
    add_image_slide(
        prs, "10. Robustness to Measurement Noise",
        FIG_DIR / "fig06_noise_robustness.png",
        "High speed noise (0.01 rad/s) increases torque-rate clipping (~12–15%) for both OTC and ESC.",
    )

    # Slide 12: ESC Sensitivity Study
    add_image_slide(
        prs, "11. ESC Sensitivity Study (Adaptation Gain k vs. Dither a)",
        FIG_DIR / "fig07_esc_sensitivity.png",
        "Higher k and a accelerate convergence (889 s -> 330 s) and lift energy gain (+0.59% -> +2.40%).",
    )

    # Slide 13: Quantitative Summary Table
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s, "12. Quantitative Summary (Low Noise)")
    low_rows = [r for r in metrics if r["noise"] == "low" and r["controller"] == "ESC"]
    headers = ["Wind", "Mismatch", "ESC E [MWh]", "Loss vs Ideal", "Gain vs OTC", "RMS lam Err", "K_hat Final", "Viol %"]
    tbl_shape = s.shapes.add_table(1 + len(low_rows), len(headers), Inches(0.6), Inches(1.2), Inches(12.1), Inches(5.3))
    tbl = tbl_shape.table
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.text = h
        cell.text_frame.paragraphs[0].font.bold = True
        cell.text_frame.paragraphs[0].font.size = Pt(12)
    for i, r in enumerate(low_rows):
        vals = [
            r["wind"], r["mismatch"], f"{float(r['energy_mwh']):.4f}",
            f"{float(r['energy_loss_pct']):.2f}%", f"{float(r['gain_vs_otc_pct']):+.2f}%",
            f"{float(r['lam_rms_err']):.3f}", f"{float(r['K_hat_final']):.3f}",
            f"{float(r['total_viol_pct']):.1f}%",
        ]
        for j, v in enumerate(vals):
            cell = tbl.cell(i + 1, j)
            cell.text = v
            cell.text_frame.paragraphs[0].font.size = Pt(12)

    # Slide 14: Mandatory Physical Animation (Embedded GIF!)
    add_image_slide(
        prs, "13. Mandatory Physical Animation (Turbulent Wind, Large Mismatch)",
        ANIM_GIF,
        "Embedded GIF (also provided as MP4): 66.7x plot playback | 1x real-time visual rotor spin.",
    )

    # Slide 15: Conclusions & Limitations
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s, "14. Conclusions & Limitations")
    add_bullets(s, [
        "Inertial-compensated log-power ESC reliably recovers energy under Cp mismatch without aerodynamic knowledge (+1.8–2.6% on step/ramp; +1.38% on turbulent large mismatch; <0.02% zero-mismatch penalty).",
        "Limitation 1: High turbulence (TI=12%) injects v^3 noise at omega_d, creating realization-dependent bias.",
        "Limitation 2: One-mass fixed-pitch Region II model (no Region 3 pitch or structural modes).",
        "Limitation 3: High speed-sensor noise causes torque-rate clipping in T_g = K*omega_g^2 without a speed LPF.",
        "Disclaimer: All results are simulated; no formal stability guarantee is claimed from simulations alone.",
    ])

    # Slide 16: Individual Contributions (Placeholder)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s, "15. Individual Contributions [PLACEHOLDER]")
    add_bullets(s, [
        "Theoretical derivations & equation cross-check: [Student Name(s)]",
        "Plant, Cp fitting & wind/noise modules: [Student Name(s)]",
        "OTC & ESC controller design, tuning & sensitivity: [Student Name(s)]",
        "Metrics, figures & mandatory physical animation: [Student Name(s)]",
        "Report writing, slides & verification: [Student Name(s)]",
        "Note: All group members understand the full theory, code, and results for oral Q&A.",
    ])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PATH)
    print(f"Saved presentation: {OUT_PATH}")


if __name__ == "__main__":
    build_slides()
