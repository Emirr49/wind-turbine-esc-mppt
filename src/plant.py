"""One-mass NREL 5-MW wind turbine plant (Region II, fixed pitch beta = 0 deg).

Physical parameters and actuator limits follow Jonkman et al. (2009),
NREL/TP-500-38060 (Tables 1-1, 5-1, Eq. 7-5, and Section 7.2).
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TurbineParams:
    R: float = 63.0                  # Rotor radius [m] (Table 1-1)
    z_hub: float = 90.0              # Hub height [m] (Table 1-1)
    rho: float = 1.225               # Air density [kg/m^3] (p. 44)
    N: float = 97.0                  # Gearbox ratio [-] (Table 5-1)
    eta_g: float = 0.944             # Generator electrical efficiency [-] (Table 5-1)
    J: float = 4.0469564e7           # Rotor-side total drivetrain inertia [kg*m^2] (Eq. 7-5)
    v_cut_in: float = 3.0            # Cut-in wind speed [m/s] (Table 1-1)
    v_rated: float = 11.4            # Rated wind speed [m/s] (Table 1-1)
    omega_min_rpm: float = 6.9       # Minimum Region II rotor speed [rpm] (Table 1-1)
    omega_max_rpm: float = 12.1      # Rated rotor speed [rpm] (Table 1-1)
    Tg_max: float = 47402.91         # Maximum generator torque [N*m] (Sec. 7.2)
    dTg_max: float = 15000.0         # Maximum generator torque rate [N*m/s] (Sec. 7.2)

    @property
    def omega_min(self) -> float:
        return self.omega_min_rpm * 2.0 * np.pi / 60.0

    @property
    def omega_max(self) -> float:
        return self.omega_max_rpm * 2.0 * np.pi / 60.0

    @property
    def area(self) -> float:
        return float(np.pi * self.R ** 2)


def k_opt_hss(cp_model, params: TurbineParams) -> float:
    """Optimal Region II torque gain K_opt on high-speed shaft [N*m/(rad/s)^2].

    Derived from steady-state MPPT condition T_g = K_opt * omega_g^2
    (Johnson et al., 2006, Eq. 6).
    """
    k_lss = 0.5 * params.rho * params.area * (params.R ** 3) * cp_model.cp_max / (cp_model.lam_opt ** 3)
    return float(k_lss / (params.N ** 3))


def aero_torque(omega: float, v: float, cp_model, params: TurbineParams) -> tuple[float, float, float]:
    """Return (T_aero [N*m], lam [-], cp [-]) at rotor speed omega [rad/s] and wind v [m/s]."""
    v_safe = max(float(v), 0.1)
    lam = max(float(omega), 1e-4) * params.R / v_safe
    cp = float(cp_model(lam))
    t_aero = 0.5 * params.rho * params.area * params.R * (cp / max(lam, 1e-4)) * (v_safe ** 2)
    return t_aero, lam, cp


def apply_actuator_limits(
    Tg_cmd: float, Tg_prev: float, dt: float, params: TurbineParams
) -> tuple[float, bool, bool]:
    """Enforce generator torque rate limit and magnitude saturation.

    Returns (Tg_applied [N*m], torque_sat_violated, rate_limit_violated).
    """
    max_step = params.dTg_max * dt
    rate_viol = abs(Tg_cmd - Tg_prev) > max_step + 1e-9
    Tg_rate = float(np.clip(Tg_cmd, Tg_prev - max_step, Tg_prev + max_step))

    sat_viol = (Tg_rate < 0.0) or (Tg_rate > params.Tg_max + 1e-9)
    Tg_applied = float(np.clip(Tg_rate, 0.0, params.Tg_max))
    return Tg_applied, sat_viol, rate_viol


def rk4_step(
    omega: float, Tg: float, v: float, dt: float, cp_model, params: TurbineParams
) -> float:
    """Advance rotor angular velocity omega [rad/s] one step via 4th-order Runge-Kutta."""
    def f(w: float) -> float:
        t_aero, _, _ = aero_torque(w, v, cp_model, params)
        return (t_aero - params.N * Tg) / params.J

    k1 = f(omega)
    k2 = f(omega + 0.5 * dt * k1)
    k3 = f(omega + 0.5 * dt * k2)
    k4 = f(omega + dt * k3)
    return max(omega + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 1e-3)


def evaluate_dynamical_rollout(
    cp_learned,
    cp_true,
    t: np.ndarray,
    wind: np.ndarray,
    Tg_traj: np.ndarray,
    params: TurbineParams,
    omega_init: float = 0.90,
) -> dict:
    """Evaluate both one-step prediction and long-term free-run prediction of omega(t).

    - True trajectory: integrated with cp_true.
    - One-step prediction: feeds measured true state omega_true[k] into learned model.
    - Free-run prediction: feeds model's own predicted state omega_free[k] back into
      the learned model over the entire horizon without state reset.
    """
    n = len(t)
    dt = float(t[1] - t[0])

    omega_true = np.zeros(n)
    omega_onestep = np.zeros(n)
    omega_freerun = np.zeros(n)

    omega_true[0] = omega_init
    omega_onestep[0] = omega_init
    omega_freerun[0] = omega_init

    for k in range(n - 1):
        vk = float(wind[k])
        tgk = float(Tg_traj[k])
        omega_true[k + 1] = rk4_step(float(omega_true[k]), tgk, vk, dt, cp_true, params)
        omega_onestep[k + 1] = rk4_step(float(omega_true[k]), tgk, vk, dt, cp_learned, params)
        omega_freerun[k + 1] = rk4_step(float(omega_freerun[k]), tgk, vk, dt, cp_learned, params)

    onestep_rmse = float(np.sqrt(np.mean((omega_true[1:] - omega_onestep[1:]) ** 2)))
    freerun_rmse = float(np.sqrt(np.mean((omega_true[1:] - omega_freerun[1:]) ** 2)))
    ss_tot = float(np.sum((omega_true[1:] - np.mean(omega_true[1:])) ** 2))
    freerun_r2 = float(1.0 - np.sum((omega_true[1:] - omega_freerun[1:]) ** 2) / max(ss_tot, 1e-12))

    return {
        "t": t,
        "wind": wind,
        "Tg": Tg_traj,
        "omega_true": omega_true,
        "omega_onestep": omega_onestep,
        "omega_freerun": omega_freerun,
        "onestep_rmse_rads": onestep_rmse,
        "freerun_rmse_rads": freerun_rmse,
        "onestep_rmse_rpm": onestep_rmse * 60.0 / (2.0 * np.pi),
        "freerun_rmse_rpm": freerun_rmse * 60.0 / (2.0 * np.pi),
        "freerun_r2": freerun_r2,
    }
