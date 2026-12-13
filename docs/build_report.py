"""Generate KON 447 Term Project Report (.docx) directly from CSVs and figures."""
import csv
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

ROOT = Path(__file__).resolve().parents[1]
TAB_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"
OUT_PATH = ROOT / "docs/KON447_Term_Project_Report.docx"


def load_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def add_heading(doc: Document, text: str, level: int = 1):
    return doc.add_heading(text, level=level)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], caption: str = ""):
    if caption:
        p = doc.add_paragraph(caption)
        p.runs[0].bold = True
        p.runs[0].font.size = Pt(9.5)
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.text = h
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.size = Pt(8.5)
    for i, r in enumerate(rows):
        for j, val in enumerate(r):
            cell = tbl.rows[i + 1].cells[j]
            cell.text = str(val)
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(8.5)
    doc.add_paragraph()


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].italic = True
    cap.runs[0].font.size = Pt(9)


def build_report():
    metrics = load_csv(TAB_DIR / "metrics_summary.csv")
    sens = load_csv(TAB_DIR / "sensitivity_summary.csv")
    cp_rows = load_csv(TAB_DIR / "cp_fit_summary.csv")

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    # 1. Cover Page
    for _ in range(4):
        doc.add_paragraph()
    t1 = doc.add_paragraph("KON 447 — Data-Driven Control Systems")
    t1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t1.runs[0].font.size = Pt(16)
    t1.runs[0].bold = True

    t2 = doc.add_paragraph(
        "Extremum-Seeking Control of a Nonlinear Wind Turbine\n"
        "under Turbulent Wind and Aerodynamic Uncertainty"
    )
    t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t2.runs[0].font.size = Pt(20)
    t2.runs[0].bold = True
    t2.runs[0].font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    doc.add_paragraph()
    meta = doc.add_paragraph(
        "Term Project Report\n\n"
        "Student Name(s): [PLACEHOLDER — INSERT STUDENT NAME(S)]\n"
        "Student ID(s): [PLACEHOLDER — INSERT STUDENT ID(S)]\n"
        "Instructor: Assoc. Prof. Kemal Uçak\n"
        "Submission Date: 16 December 2026\n\n"
        "Note: All data and results presented in this report are obtained from numerical simulations."
    )
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # 2. Table of Contents, List of Figures, List of Tables
    add_heading(doc, "Table of Contents", 1)
    toc_items = [
        "1. Preface",
        "2. Introduction and Problem Definition",
        "3. Theoretical Background",
        "4. Data Preparation and Model Development",
        "5. Implementation",
        "6. Simulation Studies",
        "7. Animation and Physical Interpretation",
        "8. Results and Discussion",
        "9. Conclusions",
        "10. Individual Contributions",
        "11. References and Appendices",
    ]
    for item in toc_items:
        doc.add_paragraph(item)

    add_heading(doc, "List of Figures", 2)
    figs_list = [
        "Figure 1: NREL 5-MW Cp(lambda) curves — ROSCO table, nominal Slootweg fit, and perturbed true curves.",
        "Figure 2: Region II wind speed scenarios and Kaimal turbulence PSD verification.",
        "Figure 3: Step wind closed-loop response (moderate and large mismatch, low noise).",
        "Figure 4: Ramp wind closed-loop response (moderate and large mismatch, low noise).",
        "Figure 5: Kaimal turbulent wind closed-loop response (none, moderate, and large mismatch, low noise).",
        "Figure 6: Measurement noise robustness (energy loss vs. ideal MPPT and torque rate std).",
        "Figure 7: ESC hyperparameter sensitivity heatmaps (adaptation gain k vs. dither amplitude a).",
        "Figure 8: Representative frame from the mandatory side-by-side ESC vs. OTC physical animation.",
    ]
    for fl in figs_list:
        doc.add_paragraph(fl)

    add_heading(doc, "List of Tables", 2)
    tabs_list = [
        "Table 1: NREL 5-MW reference turbine parameters and constraints (Jonkman et al., 2009).",
        "Table 2: Nominal and perturbed Cp(lambda) model optima.",
        "Table 3: Closed-loop performance metrics under low measurement noise (all winds and mismatches).",
        "Table 4: Measurement noise robustness summary (moderate mismatch).",
        "Table 5: ESC sensitivity sweep results (step wind, moderate mismatch, low noise).",
        "Table 6: Individual contributions (placeholder).",
    ]
    for tl in tabs_list:
        doc.add_paragraph(tl)
    doc.add_page_break()

    # 3. Preface
    add_heading(doc, "1. Preface", 1)
    doc.add_paragraph(
        "Utility-scale wind turbines spend a large fraction of their operating hours in below-rated "
        "(Region II) winds, where maximizing aerodynamic energy capture directly determines annual energy "
        "production. Conventional Optimal Torque Control (OTC) relies on an offline aerodynamic power "
        "coefficient model Cp(lambda) that degrades over time due to blade leading-edge erosion, icing, "
        "or fouling. This project investigates model-free adaptive Extremum-Seeking Control (ESC) on the "
        "NREL 5-MW reference wind turbine, developed from scratch in Python with verified literature "
        "equations, reproducible fixed-seed simulations, and a synchronized physical animation."
    )

    # 4. Introduction and Problem Definition
    add_heading(doc, "2. Introduction and Problem Definition", 1)
    doc.add_paragraph(
        "Physical System: A horizontal-axis, three-blade, variable-speed NREL 5-MW upwind wind turbine "
        "(rotor radius R = 63 m, hub height 90 m, 97:1 gearbox) operating in Region II (wind speeds "
        "below rated 11.4 m/s, blade pitch fixed at beta = 0 deg). All data in this study are simulated."
    )
    doc.add_paragraph(
        "Control Objective: Maximize electrical energy capture under unknown aerodynamic uncertainty "
        "(mismatch between the nominal Cp(lambda) curve used at commissioning and the true plant Cp(lambda)) "
        "across step, ramp, and Kaimal turbulent wind profiles with additive sensor noise."
    )
    doc.add_paragraph(
        "Measured Variables, Manipulated Input, and Constraints: Measured outputs are rotor speed "
        "omega_meas [rad/s] and electrical power P_meas [W]. The manipulated input is generator torque "
        "T_g [N*m] (parameterized via Region II torque gain K in T_g = K * omega_g^2). Practical "
        "constraints from Jonkman et al. (2009) are enforced: 0 <= T_g <= 47,402.91 N*m, "
        "|dT_g/dt| <= 15,000 N*m/s, and Region II rotor speed 6.9 <= omega <= 12.1 rpm. Crucially, "
        "the ESC controller never accesses true lambda_opt, Cp_max, or K_opt."
    )

    # 5. Theoretical Background
    add_heading(doc, "3. Theoretical Background", 1)
    doc.add_paragraph(
        "One-Mass Drivetrain Dynamics (Jonkman et al., 2009, Eq. 7-5; Johnson et al., 2006, Eq. 7):\n"
        "  J * d(omega)/dt = T_aero - N * T_g,   with J = I_Rotor + N^2 * I_Gen = 4.047e7 kg*m^2.\n"
        "Aerodynamic Torque & Power (Slootweg et al., 2003, Eq. 3; Johnson et al., 2006, Eqs. 1-3):\n"
        "  lambda = omega * R / v,   P_aero = 0.5 * rho * pi * R^2 * Cp(lambda) * v^3,\n"
        "  T_aero = P_aero / omega = 0.5 * rho * pi * R^3 * (Cp(lambda) / lambda) * v^2,\n"
        "  P_elec = eta_g * N * T_g * omega,   with eta_g = 0.944."
    )
    doc.add_paragraph(
        "Baseline OTC (Johnson et al., 2006, Eqs. 5-6; Jonkman et al., 2009, Sec. 7.2):\n"
        "  T_g = K_opt,nom * omega_g^2,   K_opt,nom = (0.5 * rho * pi * R^5 * Cp_max,nom) / (N^3 * lam_opt,nom^3).\n"
        "When the true Cp curve matches nominal, OTC maintains lambda = lam_opt automatically as wind varies. "
        "Under aerodynamic mismatch, K_opt,nom drives the rotor to a suboptimal tip-speed ratio."
    )
    doc.add_paragraph(
        "Perturbation-Based ESC (Brunton & Kutz, 2019, Sec. 10.3, Eqs. 10.23-10.26):\n"
        "  K_cmd(t) = K_hat(t) + a * sin(omega_d * t).\n"
        "Key Physical Insight (Inertial Feedthrough Elimination): Using raw electrical power "
        "P_e = eta_g * N^3 * K * omega^3 as the ESC objective introduces a positive direct feedthrough "
        "(dP_e/dK|_omega > 0) because increasing K momentarily extracts rotor kinetic energy. This biases "
        "naive P_e-ESC above K_opt. We eliminate this bias without any aerodynamic model by applying a "
        "matched first-order low-pass filter F(s) = 1 / (tau_f*s + 1) to both P_meas and rotor kinetic "
        "energy KE = 0.5 * J * omega_meas^2 to estimate filtered aerodynamic power:\n"
        "  P_aero_hat(s) = F(s) * (P_meas(s) / eta_g) + s * F(s) * (0.5 * J * omega_meas^2).\n"
        "Taking y = ln(P_aero_hat) converts multiplicative wind power v^3 * Cp(lambda) into additive "
        "3*ln(v) + ln(Cp). The signal y passes through a high-pass filter s/(s + omega_h), a smooth "
        "tanh gust limiter, demodulation by sin(omega_d*t - phi), a low-pass filter omega_l/(s + omega_l), "
        "and an integrator d(K_hat)/dt = k * xi_lp."
    )
    doc.add_paragraph(
        "IEC 61400-1 Kaimal Turbulence Model (Jonkman, 2009, TurbSim v1.50, Eqs. 6, 20-23):\n"
        "  S_u(f) = (4 * sigma_1^2 * L_u / u_hub) / (1 + 6 * f * L_u / u_hub)^(5/3),\n"
        "  L_u = 8.10 * 0.7 * min(60, z_hub) = 340.2 m (at z_hub = 90 m),   sigma_1 = TI * u_hub.\n"
        "Time series are synthesized from S_u(f) via random-phase inverse FFT (Shinozuka-Jan method)."
    )

    # 6. Data Preparation and Model Development
    add_heading(doc, "4. Data Preparation and Model Development", 1)
    doc.add_paragraph(
        "All simulation data are synthetically generated at sampling step dt = 0.05 s over T = 1200 s "
        "(24,000 samples per run) with fixed random seeds (wind seed = 42, sensor noise seed = 100). "
        "To construct the nominal aerodynamic model, the beta = 0 deg slice of the ROSCO NREL 5-MW table "
        "(refs/Cp_Ct_Cq.NREL5MW.txt; table peak Cp = 0.4659 at lambda = 7.50, compared to Jonkman 2009 "
        "AeroDyn 0.482 at 7.55) is fitted via bounded nonlinear least squares to Slootweg et al. (2003) "
        "Eqs. (4)-(5), achieving R^2 = 0.9955 and RMSE = 0.00866 (fit peak Cp = 0.4701 at lambda = 8.07)."
    )
    add_table(
        doc,
        ["Parameter", "Symbol", "Value", "Source"],
        [
            ["Rotor radius / Hub height", "R / z_hub", "63.0 m / 90.0 m", "Jonkman et al. (2009), Table 1-1"],
            ["Air density", "rho", "1.225 kg/m^3", "Jonkman et al. (2009), p. 44"],
            ["Gearbox ratio / Gen. efficiency", "N / eta_g", "97:1 / 94.4%", "Jonkman et al. (2009), Table 5-1"],
            ["Rotor-side total inertia", "J", "4.047e7 kg*m^2", "Jonkman et al. (2009), Tables 2-2, 4-1, 5-1, Eq. 7-5"],
            ["Region II rotor speed range", "omega", "6.9–12.1 rpm", "Jonkman et al. (2009), Table 1-1"],
            ["Max gen. torque / rate limit", "Tg_max / dTg_max", "47,402.91 N*m / 15,000 N*m/s", "Jonkman et al. (2009), p. 20, 27"],
        ],
        caption="Table 1: NREL 5-MW reference turbine parameters and constraints.",
    )
    add_table(
        doc,
        ["Cp Model (Mismatch Level)", "lambda_opt [-]", "Cp_max [-]", "True K_opt,HSS [N*m/(rad/s)^2]"],
        [[r["model"], r["lam_opt"], r["cp_max"], r["K_opt_hss"]] for r in cp_rows],
        caption="Table 2: Nominal ('none') and perturbed ('moderate', 'large') aerodynamic Cp models.",
    )
    add_figure(doc, FIG_DIR / "fig01_cp_curves.png",
               "Figure 1: NREL 5-MW ROSCO table (beta = 0 deg), nominal Slootweg fit, and perturbed true Cp(lambda) curves.")
    add_figure(doc, FIG_DIR / "fig02_wind_kaimal_psd.png",
               "Figure 2: Region II wind profiles (step, ramp, Kaimal turbulence) and Welch PSD verification against IEC 61400-1 Eq. (21).")

    # 7. Implementation
    add_heading(doc, "5. Implementation", 1)
    doc.add_paragraph(
        "All plant dynamics, wind spectral synthesis, filters, RK4 integrator, and controllers were "
        "implemented from scratch in Python 3.12 using only numpy, scipy (curve_fit & welch), "
        "matplotlib, and Pillow (plus ffmpeg for MP4). No control toolboxes or Simulink were used."
    )
    doc.add_paragraph(
        "ESC Pseudocode (per time step dt = 0.05 s):\n"
        "  1. Measure omega_meas = omega + noise_w, P_meas = P_elec + noise_p.\n"
        "  2. Update matched LPF (tau_f = 0.8 s): Pe_f += (dt/tau_f)*(P_meas - Pe_f); "
        "dKE_f = (0.5*J*omega_meas^2 - KE_f)/tau_f; KE_f += dt*dKE_f.\n"
        "  3. Compute log aerodynamic power y = ln(max(Pe_f/eta_g + dKE_f, 1e4)).\n"
        "  4. High-pass filter (omega_h = 0.10 rad/s): y_hp = (y_hp + y - y_prev)/(1 + omega_h*dt).\n"
        "  5. Smooth gust limiter: y_sat = 0.03 * tanh(y_hp / 0.03).\n"
        "  6. Demodulate & LPF (omega_d = 0.18 rad/s, phi = 1.18 rad, omega_l = 0.012 rad/s): "
        "xi_lp += dt*omega_l*(y_sat*sin(omega_d*t - phi) - xi_lp).\n"
        "  7. Integrate gain (k = 0.45): K_hat = clip(K_hat + dt*k*xi_lp, 0.5, 4.5).\n"
        "  8. Apply dither (a = 0.22): K_cmd = K_hat + a*sin(omega_d*t); Tg_cmd = K_cmd*(N*omega_meas)^2.\n"
        "  9. Enforce actuator rate/torque limits and advance plant omega via 4th-order Runge-Kutta."
    )
    doc.add_paragraph(
        "Reproducibility: Run `python3 run_all.py` from the repository root to regenerate all 70 "
        "simulations, CSV tables, figures (fig01-fig08), and MP4/GIF animations with fixed seeds."
    )

    # 8. Simulation Studies
    add_heading(doc, "6. Simulation Studies", 1)
    doc.add_paragraph(
        "The test matrix evaluates 3 wind profiles (Step 7->9 m/s at t=200 s; Ramp 6.5->9.5 m/s; "
        "Kaimal turbulence u_hub=8.0 m/s, TI=12%, seed=42) x 3 mismatch levels (none, moderate, large) "
        "x 3 measurement noise levels (none; low: sigma_w=0.002 rad/s, sigma_P=5 kW; high: "
        "sigma_w=0.010 rad/s, sigma_P=25 kW) x 2 controllers (OTC, ESC) = 54 runs, plus a 4x4 ESC "
        "sensitivity sweep over k in {0.15, 0.30, 0.45, 0.70} and a in {0.10, 0.16, 0.22, 0.30} (16 runs). "
        "Convergence time is defined as the first time the 10-s moving-average Cp remains within 2% "
        "of true Cp_max for at least 60 s continuously."
    )

    low_rows = [r for r in metrics if r["noise"] == "low"]
    t3_rows = []
    for r in low_rows:
        ct = "N/A" if r["conv_time_s"] == "nan" else f"{float(r['conv_time_s']):.1f}"
        t3_rows.append([
            r["wind"], r["mismatch"], r["controller"],
            f"{float(r['energy_mwh']):.4f}",
            f"{float(r['energy_loss_pct']):.2f}%",
            f"{float(r['gain_vs_otc_pct']):+.2f}%",
            ct,
            f"{float(r['lam_rms_err']):.3f}",
            f"{float(r['dTg_std_nms']):.0f}",
            f"{float(r['total_viol_pct']):.1f}%",
        ])
    add_table(
        doc,
        ["Wind", "Mismatch", "Ctrl", "E [MWh]", "Loss vs Ideal", "Gain vs OTC", "t_conv [s]", "RMS lam Err", "std(dTg/dt)", "Viol %"],
        t3_rows,
        caption="Table 3: Closed-loop performance metrics under low measurement noise (all scenarios).",
    )

    add_figure(doc, FIG_DIR / "fig03_step_response.png",
               "Figure 3: Step wind (7->9 m/s) closed-loop response under moderate and large mismatch (low noise).")
    add_figure(doc, FIG_DIR / "fig04_ramp_response.png",
               "Figure 4: Ramp wind (6.5->9.5 m/s) closed-loop response under moderate and large mismatch (low noise).")
    add_figure(doc, FIG_DIR / "fig05_turbulent_response.png",
               "Figure 5: Kaimal turbulent wind closed-loop response across all three mismatch levels (low noise).")

    mod_rows = [r for r in metrics if r["mismatch"] == "moderate"]
    t4_rows = [[
        r["wind"], r["noise"], r["controller"],
        f"{float(r['energy_loss_pct']):.2f}%",
        f"{float(r['gain_vs_otc_pct']):+.2f}%",
        f"{float(r['dTg_std_nms']):.0f}",
        f"{float(r['Tg_tv_mnm']):.2f}",
        f"{float(r['total_viol_pct']):.1f}%",
    ] for r in mod_rows]
    add_table(
        doc,
        ["Wind", "Noise", "Ctrl", "Loss vs Ideal", "Gain vs OTC", "std(dTg/dt) [N*m/s]", "Torque TV [MN*m]", "Viol %"],
        t4_rows,
        caption="Table 4: Measurement noise robustness summary (moderate mismatch).",
    )
    add_figure(doc, FIG_DIR / "fig06_noise_robustness.png",
               "Figure 6: Energy loss vs. ideal MPPT and torque-rate standard deviation across noise levels (moderate mismatch).")

    t5_rows = []
    for r in sens:
        ct = "N/A" if r["conv_time_s"] == "nan" else f"{float(r['conv_time_s']):.1f}"
        t5_rows.append([
            r["k_gain"], r["a"],
            f"{float(r['gain_vs_otc_pct']):+.2f}%",
            f"{float(r['energy_loss_pct']):.2f}%",
            ct,
            f"{float(r['Tg_tv_mnm']):.2f}",
            f"{float(r['lam_rms_err']):.3f}",
            f"{float(r['total_viol_pct']):.1f}%",
        ])
    add_table(
        doc,
        ["k_gain", "Dither a", "Gain vs OTC", "Loss vs Ideal", "t_conv [s]", "Torque TV [MN*m]", "RMS lam Err", "Viol %"],
        t5_rows,
        caption="Table 5: ESC sensitivity study over adaptation gain k and dither amplitude a (step, moderate, low noise).",
    )
    add_figure(doc, FIG_DIR / "fig07_esc_sensitivity.png",
               "Figure 7: ESC sensitivity heatmaps showing adaptation speed vs. energy gain and torque variation.")

    # 9. Animation and Physical Interpretation
    add_heading(doc, "7. Animation and Physical Interpretation", 1)
    doc.add_paragraph(
        "The mandatory physical animation (results/animations/turbine_esc_vs_otc_turb.mp4 and .gif) "
        "visualizes Baseline OTC (left) and Adaptive ESC (right) side by side under Kaimal turbulent "
        "wind (large mismatch, low noise). Each panel draws a three-blade rotor whose blade angles "
        "integrate the actual simulated rotor speed omega(t), animated wind arrows whose lengths scale "
        "with hub-height wind speed v(t), live numeric readouts (omega, lambda vs. true lambda_opt, "
        "K_hat, T_g, P_e, cumulative energy E), and four synchronized time-series plots with moving "
        "red cursors and timestamp. Visual speed scaling is stated explicitly on-screen: time-series "
        "playback runs at 66.7x real time (18 s video = 1200 s simulation), while rotor blade rotation "
        "is displayed at 1x real-time omega(t) to prevent visual aliasing while accurately reflecting "
        "speed differences between OTC and ESC."
    )
    add_figure(doc, FIG_DIR / "fig08_animation_frame.png",
               "Figure 8: Representative frame at t = 899.1 s from the side-by-side ESC vs. OTC turbulent-wind animation.")

    # 10. Results and Discussion
    add_heading(doc, "8. Results and Discussion", 1)
    doc.add_paragraph(
        "1. Adaptation Under Step and Ramp Winds: With zero mismatch, ESC incurs negligible dither loss "
        "(-0.02% on step, +0.01% on ramp). Under moderate mismatch (true K* = 1.226 vs. nominal 1.872), "
        "ESC adapts K_hat downward and improves total energy by +1.94% (step) and +1.80% (ramp) under "
        "low noise (+2.56% noiseless), cutting RMS lambda error from 1.29 to 0.85. Under large mismatch "
        "(true K* = 2.577), ESC adapts upward and gains +0.55% (step) and +0.72% (ramp)."
    )
    doc.add_paragraph(
        "2. Turbulent Wind Discrepancy & Limitations: Under Kaimal turbulence (TI = 12%, seed = 42), "
        "ESC achieves +1.38% energy gain on large mismatch (K_hat -> 2.72 vs. K* = 2.58), but exhibits "
        "a ~+0.7 realization-dependent upward bias across all three mismatch cases, causing -0.78% (none) "
        "and -3.02% (moderate) relative to OTC. This occurs because v^3 wind fluctuations at omega_d = "
        "0.18 rad/s are an order of magnitude larger than the ~0.5-1% Cp dither modulation, so a finite "
        "1200 s turbulent realization injects non-zero correlation into the demodulator. Longer averaging "
        "horizons, multi-seed ensemble tuning, or nacelle-wind-assisted normalization would mitigate this."
    )
    doc.add_paragraph(
        "3. Noise & Constraint Violations: Under high speed-sensor noise (sigma_w = 0.010 rad/s), both "
        "OTC and ESC experience ~12-15% torque-rate limit activations because omega_meas^2 directly feeds "
        "T_g = K * omega_g^2; adding a dedicated generator-speed LPF (as in Jonkman et al., 2009, Sec. 7.1) "
        "would reduce torque chatter. Under moderate mismatch at 9 m/s, tracking the higher true lambda_opt "
        "= 9.04 pushes rotor speed slightly above 12.1 rpm (7.0% speed-limit violations), showing where "
        "Region 2.5/3 pitch transition would engage on a full-envelope turbine."
    )
    doc.add_paragraph(
        "4. Computational Cost & Stability Disclaimer: All 70 full 1200 s simulations (dt = 0.05 s) "
        "complete in ~35 s on a standard laptop CPU, and each ESC control step requires O(1) scalar "
        "operations (< 5 us), suitable for real-time 20 Hz turbine PLCs. Importantly, no formal closed-loop "
        "stability guarantees are claimed from these simulation results alone."
    )

    # 11. Conclusions
    add_heading(doc, "9. Conclusions", 1)
    doc.add_paragraph(
        "We developed and verified a complete Python simulation framework for Region II MPPT on the "
        "NREL 5-MW wind turbine comparing OTC and model-free ESC. Compensating rotor inertial power "
        "via a matched first-order filter eliminates the direct-feedthrough bias of electrical-power ESC. "
        "Across step and ramp winds, ESC consistently recovers lost energy under aerodynamic mismatch "
        "(up to +2.56% noiseless, +1.94% under low noise) with <0.02% penalty at zero mismatch. Main "
        "limitations are single-realization turbulence bias in high TI, simplified one-mass/fixed-pitch "
        "dynamics (no Region 3 pitch or tower/shaft flexibility), and sensitivity of T_g = K*omega_g^2 "
        "to unfiltered high speed noise. Future work should integrate Region 2.5/3 pitch control, "
        "generator-speed low-pass filtering, and multi-seed turbulent ensemble evaluation."
    )

    # 12. Individual Contributions
    add_heading(doc, "10. Individual Contributions", 1)
    doc.add_paragraph("[PLACEHOLDER — COMPLETE BEFORE SUBMISSION WITH SPECIFIC, VERIFIABLE ASSIGNMENTS]")
    add_table(
        doc,
        ["Task / Deliverable", "Responsible Student(s)", "Notes / Verification"],
        [
            ["Theoretical derivations & EQUATION_CHECK.md", "[Student Name(s)]", "[Joint / Individual]"],
            ["Plant & Cp modeling (src/cp_models.py, src/plant.py)", "[Student Name(s)]", "[Joint / Individual]"],
            ["Wind & noise generation (src/wind.py)", "[Student Name(s)]", "[Joint / Individual]"],
            ["OTC & ESC design and tuning (src/controllers.py)", "[Student Name(s)]", "[Joint / Individual]"],
            ["Metrics, sensitivity & plots (src/metrics.py, src/plots.py)", "[Student Name(s)]", "[Joint / Individual]"],
            ["Mandatory physical animation (src/animate.py)", "[Student Name(s)]", "[Joint / Individual]"],
            ["Report sections & editing", "[Student Name(s)]", "[Specify sections]"],
            ["PowerPoint slides & oral rehearsal", "[Student Name(s)]", "[All members prepare all slides]"],
        ],
        caption="Table 6: Individual contributions record (placeholder).",
    )

    # 13. References & Appendices
    add_heading(doc, "11. References and Appendices", 1)
    refs = [
        "[1] J. Jonkman, S. Butterfield, W. Musial, and G. Scott, 'Definition of a 5-MW Reference Wind Turbine for Offshore System Development,' NREL/TP-500-38060, Feb. 2009 (refs/38060.pdf).",
        "[2] B. J. Jonkman, 'TurbSim User's Guide: Version 1.50,' NREL/TP-500-46198, Sept. 2009 (refs/46198.pdf).",
        "[3] J. G. Slootweg, S. W. H. de Haan, H. Polinder, and W. L. Kling, 'General Model for Representing Variable Speed Wind Turbines in Power System Dynamics Simulations,' IEEE Trans. Power Systems, vol. 18, no. 1, pp. 144–151, Feb. 2003 (refs/ieee_slootweg_2003b.pdf).",
        "[4] K. E. Johnson, L. Y. Pao, M. J. Balas, and L. J. Fingersh, 'Control of Variable-Speed Wind Turbines: Standard and Adaptive Techniques for Maximizing Energy Capture,' IEEE Control Systems Magazine, vol. 26, no. 3, pp. 70–81, June 2006 (refs/STANDARD20AND20ADAPTIVE...pdf).",
        "[5] S. L. Brunton and J. N. Kutz, Data-Driven Science and Engineering: Machine Learning, Dynamical Systems, and Control, Cambridge University Press, 2019, Sec. 10.3 (refs/data-driven-science-and-engineering...pdf).",
        "[6] NREL ROSCO Toolbox, 'Rotor performance tables for the NREL-5MW wind turbine' (refs/Cp_Ct_Cq.NREL5MW.txt).",
    ]
    for r in refs:
        doc.add_paragraph(r)

    doc.add_paragraph(
        "\nAppendix A: Full equation-by-equation verification table is maintained in refs/EQUATION_CHECK.md, "
        "and complete numerical CSV datasets (54 main runs + 16 sensitivity runs) are archived in results/tables/."
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_PATH)
    print(f"Saved report: {OUT_PATH}")


if __name__ == "__main__":
    build_report()
