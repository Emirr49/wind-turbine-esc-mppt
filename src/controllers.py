"""Region II MPPT torque controllers (Baseline OTC and Perturbation-Based ESC)
and closed-loop simulation runner.

Key control-engineering features:
1. Single-pole generator-speed low-pass filter (Jonkman et al., 2009, Sec. 7.1)
   suppressing high-frequency encoder noise before quadratic torque computation.
2. Perturbation-based ESC (Brunton & Kutz, 2019, Sec. 10.3) with:
   - Exact backward-Euler matched kinetic-energy compensation removing rotor
     inertial feedthrough bias without aerodynamic model knowledge.
   - Wake-invariant logarithmic nacelle-anemometer normalization (insensitive
     to unknown multiplicative rotor-wake calibration bias and air density).
   - Bode-derived analytical demodulation phase compensation:
       phi = arctan(omega_d * tau_r) + arctan(omega_d * tau_f) - arctan(omega_h / omega_d).
"""
from dataclasses import dataclass
import numpy as np

from src.plant import TurbineParams, aero_torque, apply_actuator_limits, rk4_step
from src.wind import NoiseConfig, sample_measurement_noise


def compute_esc_phase(
    omega_d: float,
    tau_r: float = 6.7,
    tau_f: float = 0.8,
    omega_h: float = 0.12,
) -> float:
    """Analytical Bode phase lag [rad] from torque-gain dither to HPF output."""
    return float(
        np.arctan(omega_d * tau_r)
        + np.arctan(omega_d * tau_f)
        - np.arctan(omega_h / omega_d)
    )


@dataclass(frozen=True)
class ESCConfig:
    """Hyperparameters for perturbation-based ESC adapting torque gain K."""
    K_init: float            # Initial nominal torque gain [N*m/(rad/s)^2]
    omega_d: float = 0.24    # Dither frequency [rad/s] (period T_d = 26.2 s)
    a: float = 0.08          # Dither amplitude on K [N*m/(rad/s)^2]
    k_gain: float = 0.09     # Integrator adaptation gain (critically damped loop)
    omega_h: float = 0.12    # High-pass filter cutoff [rad/s]
    omega_l: float = 0.08    # Low-pass filter cutoff [rad/s]
    tau_f: float = 1.50      # Matched power/KE/wind LPF time constant [s]
    tau_v: float = 1.50      # Matched nacelle wind LPF time constant (= tau_f) [s]
    tau_r_nom: float = 6.70  # Linearized Region II rotor time constant [s]
    tau_omega: float = 0.30  # Generator-speed sensor LPF time constant [s]
    K_min: float = 0.60      # Safety lower bound on K_hat
    K_max: float = 4.50      # Safety upper bound on K_hat
    phi: float | None = None # Optional override; defaults to analytical Bode phase

    @property
    def phase_rad(self) -> float:
        if self.phi is not None:
            return float(self.phi)
        return compute_esc_phase(self.omega_d, self.tau_r_nom, self.tau_f, self.omega_h)


class OTCController:
    """Conventional Optimal Torque Control: T_g = K_opt,nom * omega_g,f^2."""

    def __init__(self, K_nom: float, params: TurbineParams, tau_omega: float = 0.30):
        self.K_nom = float(K_nom)
        self.params = params
        self.K_hat = self.K_nom
        self.tau_omega = float(tau_omega)
        self._omega_f: float | None = None

    def update_feedback(self, t: float, dt: float, omega_meas: float, p_interval: float, v_nac_meas: float):
        """No parameter adaptation for fixed-gain baseline OTC."""
        return

    def command(self, t: float, dt: float, omega_meas: float) -> tuple[float, float]:
        """Filter measured speed and return (Tg_cmd [N*m], K_cmd [N*m/(rad/s)^2])."""
        if self._omega_f is None or self.tau_omega <= 0.0:
            self._omega_f = float(omega_meas)
        else:
            alpha_w = dt / (self.tau_omega + dt)
            self._omega_f = (1.0 - alpha_w) * self._omega_f + alpha_w * float(omega_meas)
        omega_g = self.params.N * self._omega_f
        return self.K_nom * (omega_g ** 2), self.K_nom


class ESCController:
    """Perturbation-based Extremum-Seeking Controller adapting torque gain K.

    Does NOT access true lambda_opt, Cp_max, K_opt, air density rho, or unbiased
    free-stream wind speed.
    """

    def __init__(self, cfg: ESCConfig, params: TurbineParams):
        self.cfg = cfg
        self.params = params
        self.K_hat = float(cfg.K_init)
        self._phi = cfg.phase_rad
        self._omega_f: float | None = None
        self._initialized = False
        self._Pe_f = 0.0
        self._KE_f = 0.0
        self._vf = 0.0
        self._y_prev = 0.0
        self._y_hp = 0.0
        self._xi_lp = 0.0

    def seed_initial_state(self, omega0: float, power0: float, v_nac0: float):
        """Initialize matched filter states from initial sensor readings."""
        self._omega_f = float(omega0)
        self._Pe_f = max(float(power0), 1e3)
        self._KE_f = 0.5 * self.params.J * (float(omega0) ** 2)
        self._vf = max(float(v_nac0), 2.0)
        pa0 = max(self._Pe_f / self.params.eta_g, 1e4)
        self._y_prev = float(np.log(pa0) - 3.0 * np.log(self._vf))
        self._y_hp = 0.0
        self._xi_lp = 0.0
        self._initialized = True

    def command(self, t: float, dt: float, omega_meas: float) -> tuple[float, float]:
        """Filter measured speed, add sinusoidal dither to K_hat, and return (Tg_cmd, K_cmd)."""
        c = self.cfg
        if self._omega_f is None or c.tau_omega <= 0.0:
            self._omega_f = float(omega_meas)
        else:
            alpha_w = dt / (c.tau_omega + dt)
            self._omega_f = (1.0 - alpha_w) * self._omega_f + alpha_w * float(omega_meas)

        K_cmd = float(np.clip(self.K_hat + c.a * np.sin(c.omega_d * t), 0.4, 5.0))
        omega_g = self.params.N * self._omega_f
        return K_cmd * (omega_g ** 2), K_cmd

    def update_feedback(
        self,
        t_interval: float,
        dt: float,
        omega_meas_end: float,
        p_meas_interval: float,
        v_nac_interval: float,
    ):
        """Update matched power/KE filters, HPF, demodulator, LPF, and integrator."""
        c = self.cfg
        p = self.params
        if not self._initialized:
            self.seed_initial_state(omega_meas_end, p_meas_interval, v_nac_interval)
            return

        alpha = dt / (c.tau_f + dt)
        alpha_v = dt / (c.tau_v + dt)
        ke_now = 0.5 * p.J * (float(omega_meas_end) ** 2)

        # Exact backward-Euler matched filter canceling rotor kinetic-energy feedthrough
        self._Pe_f = (1.0 - alpha) * self._Pe_f + alpha * max(float(p_meas_interval), 1e3)
        self._KE_f = (1.0 - alpha) * self._KE_f + alpha * ke_now
        self._vf = (1.0 - alpha_v) * self._vf + alpha_v * max(float(v_nac_interval), 2.0)

        dke_f = (ke_now - self._KE_f) / c.tau_f
        p_aero_hat = max(self._Pe_f / p.eta_g + dke_f, 1e4)

        # Wake-bias-invariant logarithmic performance index
        y = float(np.log(p_aero_hat) - 3.0 * np.log(self._vf))

        # First-order high-pass filter H_HP(s) = s / (s + omega_h)
        self._y_hp = (self._y_hp + (y - self._y_prev)) / (1.0 + c.omega_h * dt)
        self._y_prev = y

        # Normalized sinusoidal demodulation and first-order low-pass filter
        xi = self._y_hp * (2.0 / max(c.a, 1e-4)) * np.sin(c.omega_d * t_interval - self._phi)
        self._xi_lp += dt * c.omega_l * (xi - self._xi_lp)

        # Parameter integrator with safety projection
        self.K_hat = float(np.clip(self.K_hat + dt * c.k_gain * self._xi_lp, c.K_min, c.K_max))


def simulate_closed_loop(
    controller,
    cp_true,
    t: np.ndarray,
    wind: np.ndarray,
    params: TurbineParams,
    noise: NoiseConfig,
    omega_init: float | None = None,
    noise_seed: int = 100,
    nacelle_wake_factor: float = 0.88,
    nacelle_sigma_v: float = 0.20,
) -> dict:
    """Run closed-loop simulation and return complete time-series dictionary.

    If `omega_init` is None, starts from nominal steady-state rotor speed at wind[0]
    (representing normal Region II operation prior to adaptation).
    """
    n = len(t)
    dt = float(t[1] - t[0])
    dw_arr, dp_arr = sample_measurement_noise(n, noise, seed=noise_seed)

    rng_v = np.random.default_rng(noise_seed + 777)
    dv_arr = rng_v.normal(0.0, nacelle_sigma_v, size=n) if nacelle_sigma_v > 0 else np.zeros(n)

    if omega_init is None:
        # Nominal steady-state speed from initial gain K_hat: K_nom * (N*w)^2 * N = T_aero -> w ~ 7.6 * v0 / R
        omega = float(np.clip(7.60 * float(wind[0]) / params.R, params.omega_min, params.omega_max))
    else:
        omega = float(omega_init)

    Tg_prev = float(np.clip(controller.K_hat * (params.N * omega) ** 2, 0.0, params.Tg_max))
    omega_meas = max(omega + float(dw_arr[0]), 0.1)
    v_nac_meas = max(nacelle_wake_factor * float(wind[0]) + float(dv_arr[0]), 2.0)
    p_init = max(params.eta_g * params.N * Tg_prev * omega + float(dp_arr[0]), 1e3)

    if hasattr(controller, "seed_initial_state"):
        controller.seed_initial_state(omega_meas, p_init, v_nac_meas)

    out = {
        "t": t,
        "wind": wind,
        "omega": np.zeros(n),
        "omega_rpm": np.zeros(n),
        "lam": np.zeros(n),
        "cp": np.zeros(n),
        "Tg_cmd": np.zeros(n),
        "Tg": np.zeros(n),
        "K_hat": np.zeros(n),
        "K_cmd": np.zeros(n),
        "P_elec": np.zeros(n),
        "P_aero": np.zeros(n),
        "P_ideal_elec": np.zeros(n),
        "sat_viol": np.zeros(n, dtype=bool),
        "rate_viol": np.zeros(n, dtype=bool),
        "speed_viol": np.zeros(n, dtype=bool),
    }

    for i in range(n):
        ti = float(t[i])
        v = float(wind[i])
        omega_meas_i = max(omega + float(dw_arr[i]), 0.1)
        v_nac_i = max(nacelle_wake_factor * v + float(dv_arr[i]), 2.0)

        Tg_cmd, K_cmd = controller.command(ti, dt, omega_meas_i)
        Tg, sat_v, rate_v = apply_actuator_limits(Tg_cmd, Tg_prev, dt, params)
        Tg_prev = Tg

        t_aero, lam, cp = aero_torque(omega, v, cp_true, params)
        P_aero = t_aero * omega
        P_elec = params.eta_g * params.N * Tg * omega
        P_ideal = params.eta_g * 0.5 * params.rho * params.area * cp_true.cp_max * (v ** 3)

        out["omega"][i] = omega
        out["omega_rpm"][i] = omega * 60.0 / (2.0 * np.pi)
        out["lam"][i] = lam
        out["cp"][i] = cp
        out["Tg_cmd"][i] = Tg_cmd
        out["Tg"][i] = Tg
        out["K_hat"][i] = controller.K_hat
        out["K_cmd"][i] = K_cmd
        out["P_elec"][i] = P_elec
        out["P_aero"][i] = P_aero
        out["P_ideal_elec"][i] = P_ideal
        out["sat_viol"][i] = sat_v
        out["rate_viol"][i] = rate_v
        out["speed_viol"][i] = (omega < params.omega_min) or (omega > params.omega_max)

        # Integrate plant over [t_i, t_{i+1}]
        omega_next = rk4_step(omega, Tg, v, dt, cp_true, params)

        # Sensor readings at end of interval [t_i, t_{i+1}]
        dw_next = float(dw_arr[i + 1]) if (i + 1) < n else float(dw_arr[i])
        dp_next = float(dp_arr[i + 1]) if (i + 1) < n else float(dp_arr[i])
        dv_next = float(dv_arr[i + 1]) if (i + 1) < n else float(dv_arr[i])
        v_next = float(wind[i + 1]) if (i + 1) < n else v

        omega_meas_next = max(omega_next + dw_next, 0.1)
        p_meas_start = params.eta_g * params.N * Tg * omega + float(dp_arr[i])
        p_meas_end = params.eta_g * params.N * Tg * omega_next + dp_next
        p_meas_mid = max(0.5 * (p_meas_start + p_meas_end), 1e3)
        v_nac_mid = 0.5 * (v_nac_i + max(nacelle_wake_factor * v_next + dv_next, 2.0))

        controller.update_feedback(ti, dt, omega_meas_next, p_meas_mid, v_nac_mid)
        omega = omega_next

    return out
