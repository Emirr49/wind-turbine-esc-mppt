"""One-mass NREL 5-MW wind turbine plant (Region II, fixed pitch beta=0).

Parameters traced to Jonkman et al. (2009), NREL/TP-500-38060 (refs/38060.pdf).
"""
from dataclasses import dataclass
import numpy as np
from src.cp_models import CpModel


@dataclass(frozen=True)
class TurbineParams:
    R: float = 63.0                  # Rotor radius [m] (Table 1-1)
    z_hub: float = 90.0              # Hub height [m] (Table 1-1)
    rho: float = 1.225               # Air density [kg/m^3] (p. 44)
    N: float = 97.0                  # Gearbox ratio [-] (Table 5-1)
    eta_g: float = 0.944             # Generator electrical efficiency [-] (Table 5-1)
    # J = 3*I_blade_root + I_hub + N^2*I_gen = 40,469,564 kg*m^2 (Eq. 7-5)
    J: float = 4.0469564e7           # Rotor-side drivetrain inertia [kg*m^2]
    v_cut_in: float = 3.0            # Cut-in wind speed [m/s] (Table 1-1) ## region 2 start
    v_rated: float = 11.4            # Rated wind speed [m/s] (Table 1-1) ## region 2 end
    omega_min_rpm: float = 6.9       # Min rotor speed [rpm] (Table 1-1)
    omega_max_rpm: float = 12.1      # Rated rotor speed [rpm] (Table 1-1)
    Tg_max: float = 47402.91         # Max generator torque [N*m] (p. 20, 27)
    dTg_max: float = 15000.0         # Max generator torque rate [N*m/s] (p. 20, 27)

    @property
    def omega_min(self) -> float:
        return self.omega_min_rpm * 2.0 * np.pi / 60.0

    @property
    def omega_max(self) -> float:
        return self.omega_max_rpm * 2.0 * np.pi / 60.0

    @property
    def area(self) -> float:
        return float(np.pi * self.R ** 2)


def k_opt_hss(cp_model: CpModel, params: TurbineParams) -> float:
    """Optimal Region II torque gain K_opt on high-speed shaft [N*m/(rad/s)^2].

    T_g = K_opt_hss * omega_g^2, from Johnson et al. (2006) Eq. (6).
    """
    k_lss = 0.5 * params.rho * params.area * (params.R ** 3) * cp_model.cp_max / (cp_model.lam_opt ** 3)
    return k_lss / (params.N ** 3)


def aero_torque(omega: float, v: float, cp_model: CpModel, params: TurbineParams) -> tuple[float, float, float]:
    """Return (T_aero [N*m], lam [-], cp [-]) at rotor speed omega [rad/s] and wind v [m/s]."""
    v_safe = max(float(v), 0.1)
    lam = max(float(omega), 1e-4) * params.R / v_safe
    cp = float(cp_model(lam))
    t_aero = 0.5 * params.rho * params.area * params.R * (cp / max(lam, 1e-4)) * (v_safe ** 2)
    return t_aero, lam, cp


def apply_actuator_limits(
    Tg_cmd: float, Tg_prev: float, dt: float, params: TurbineParams
) -> tuple[float, bool, bool]:
    """Enforce generator torque saturation and rate limit.

    Returns (Tg_applied, torque_sat_violated, rate_limit_violated).
    """
    max_step = params.dTg_max * dt
    rate_viol = abs(Tg_cmd - Tg_prev) > max_step + 1e-9
    Tg_rate = float(np.clip(Tg_cmd, Tg_prev - max_step, Tg_prev + max_step))

    sat_viol = (Tg_rate < 0.0) or (Tg_rate > params.Tg_max + 1e-9)
    Tg_applied = float(np.clip(Tg_rate, 0.0, params.Tg_max))
    return Tg_applied, sat_viol, rate_viol


def rk4_step(
    omega: float, Tg: float, v: float, dt: float, cp_model: CpModel, params: TurbineParams
) -> float:
    """Advance rotor speed omega [rad/s] one step using 4th-order Runge-Kutta."""
    def f(w):
        t_aero, _, _ = aero_torque(w, v, cp_model, params)
        return (t_aero - params.N * Tg) / params.J

    k1 = f(omega)
    k2 = f(omega + 0.5 * dt * k1)
    k3 = f(omega + 0.5 * dt * k2)
    k4 = f(omega + dt * k3)
    return max(omega + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 1e-3)
