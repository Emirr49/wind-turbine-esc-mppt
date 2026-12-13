"""Region II torque controllers (Baseline OTC and Perturbation-Based ESC)
and closed-loop simulation runner.

References:
- OTC law: Johnson et al. (2006), Eq. (5)-(6); Jonkman et al. (2009), Sec. 7.2.
- ESC architecture: Brunton & Kutz (2019), Sec. 10.3, Eqs. (10.23)-(10.26).
"""
from dataclasses import dataclass
import numpy as np

from src.cp_models import CpModel
from src.plant import TurbineParams, aero_torque, apply_actuator_limits, rk4_step
from src.wind import NoiseConfig, sample_measurement_noise


@dataclass(frozen=True)
class ESCConfig:
    """Hyperparameters for perturbation-based ESC acting on torque gain K."""
    K_init: float          # Initial torque gain estimate [N*m/(rad/s)^2]
    omega_d: float = 0.18  # Dither frequency [rad/s] (T_d ~ 34.9 s)
    a: float = 0.22        # Dither amplitude on K [N*m/(rad/s)^2]
    k_gain: float = 0.45   # Integrator adaptation gain
    omega_h: float = 0.10  # High-pass filter cutoff [rad/s]
    omega_l: float = 0.012 # Low-pass filter cutoff [rad/s]
    phi: float = 1.18      # Demodulation phase compensation [rad]
    tau_f: float = 0.8     # Matched LPF time constant for inertial power comp. [s]
    y_clip: float = 0.03   # Smooth tanh gust-rejection scale on HPF output [-]
    K_min: float = 0.5     # Safety lower bound on K_hat
    K_max: float = 4.5     # Safety upper bound on K_hat


class OTCController:
    """Conventional Optimal Torque Control: T_g = K_opt_nom * omega_g^2."""

    def __init__(self, K_nom: float, params: TurbineParams):
        self.K_nom = float(K_nom)
        self.params = params
        self.K_hat = self.K_nom

    def step(self, t: float, dt: float, omega_meas: float, power_meas: float) -> tuple[float, float]:
        """Return (Tg_cmd [N*m], K_cmd [N*m/(rad/s)^2])."""
        omega_g = self.params.N * omega_meas
        return self.K_nom * (omega_g ** 2), self.K_nom


class ESCController:
    """Perturbation-based Extremum-Seeking Controller adapting torque gain K.

    Uses only measured rotor speed omega_meas and electrical power power_meas.
    Does NOT use true lambda_opt, Cp_max, or K_opt.
    """

    def __init__(self, cfg: ESCConfig, params: TurbineParams):
        self.cfg = cfg                  # ESC hyperparameter configuration
        self.params = params            # Physical turbine parameters
        self.K_hat = float(cfg.K_init)  # Adapted torque gain estimate [N*m/(rad/s)^2]
        self._initialized = False       # Whether filter states have been seeded from initial measurements
        self._Pe_f = 0.0                # Low-pass filtered electrical power [W]
        self._KE_f = 0.0                # Low-pass filtered rotor kinetic energy [J]
        self._y_prev = 0.0              # Previous log estimated aerodynamic power log(P_aero_hat) [-]
        self._y_hp = 0.0                # High-pass filtered objective output [-]
        self._xi_lp = 0.0               # Low-pass filtered demodulated gradient estimate [-]

    def step(self, t: float, dt: float, omega_meas: float, power_meas: float) -> tuple[float, float]:
        """Update ESC state from measurements and return (Tg_cmd, K_cmd)."""
        c = self.cfg
        p = self.params

        KE_meas = 0.5 * p.J * (omega_meas ** 2)
        if not self._initialized: ## starts with initial values measured
            self._Pe_f = max(power_meas, 1e3)
            self._KE_f = KE_meas
            P_aero_hat = max(self._Pe_f / p.eta_g, 1e4)
            self._y_prev = float(np.log(P_aero_hat))
            self._y_hp = 0.0
            self._xi_lp = 0.0
            self._initialized = True
        else:
            # Matched first-order LPF on P_meas and KE_meas removes inertial feedthrough bias
            self._Pe_f += (dt / c.tau_f) * (power_meas - self._Pe_f)
            dKE_f = (KE_meas - self._KE_f) / c.tau_f
            self._KE_f += dt * dKE_f
            P_aero_hat = max(self._Pe_f / p.eta_g + dKE_f, 1e4)

            y = float(np.log(P_aero_hat))
            # First-order high-pass filter: s / (s + omega_h)
            self._y_hp = (self._y_hp + (y - self._y_prev)) / (1.0 + c.omega_h * dt)
            self._y_prev = y

            # Smooth tanh saturation limits large wind-step/gust transients
            y_sat = c.y_clip * np.tanh(self._y_hp / c.y_clip)
            xi = y_sat * np.sin(c.omega_d * t - c.phi)
            # First-order low-pass filter: omega_l / (s + omega_l)
            self._xi_lp += dt * c.omega_l * (xi - self._xi_lp)
            # Integrator
            self.K_hat = float(np.clip(self.K_hat + dt * c.k_gain * self._xi_lp, c.K_min, c.K_max))

        K_cmd = float(np.clip(self.K_hat + c.a * np.sin(c.omega_d * t), 0.4, 5.0))
        omega_g = p.N * omega_meas
        Tg_cmd = K_cmd * (omega_g ** 2)
        return Tg_cmd, K_cmd


def simulate_closed_loop(
    controller,
    cp_true: CpModel,
    t: np.ndarray,
    wind: np.ndarray,
    params: TurbineParams,
    noise: NoiseConfig,
    omega_init: float = 0.9,
    noise_seed: int = 100,
) -> dict:
    """Run closed-loop simulation and return time-series dictionary."""
    n = len(t)
    dt = float(t[1] - t[0])
    dw_arr, dp_arr = sample_measurement_noise(n, noise, seed=noise_seed)

    omega = float(omega_init)
    Tg_prev = float(np.clip(controller.K_hat * (params.N * omega) ** 2, 0.0, params.Tg_max))
    P_meas_prev = max(params.eta_g * params.N * Tg_prev * omega + dp_arr[0], 1e3)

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
        omega_meas = max(omega + float(dw_arr[i]), 0.1)

        Tg_cmd, K_cmd = controller.step(ti, dt, omega_meas, P_meas_prev)
        Tg, sat_v, rate_v = apply_actuator_limits(Tg_cmd, Tg_prev, dt, params)
        Tg_prev = Tg

        t_aero, lam, cp = aero_torque(omega, v, cp_true, params)
        P_aero = t_aero * omega
        P_elec = params.eta_g * params.N * Tg * omega
        P_ideal = params.eta_g * 0.5 * params.rho * params.area * cp_true.cp_max * (v ** 3)
        P_meas_prev = max(P_elec + float(dp_arr[i]), 1e3)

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

        omega = rk4_step(omega, Tg, v, dt, cp_true, params)

    return out
