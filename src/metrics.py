"""Quantitative closed-loop performance metrics for wind turbine MPPT."""
import numpy as np
from src.plant import TurbineParams, k_opt_hss


def convergence_time(
    t: np.ndarray,
    cp: np.ndarray,
    cp_max: float,
    tol: float = 0.01,
    window_s: float = 30.0,
    hold_s: float = 60.0,
) -> float:
    """First time [s] where the dither-averaged Cp stays within `tol` (1%) of
    true `cp_max` continuously for `hold_s` seconds. Returns np.nan if never met.
    """
    dt = float(t[1] - t[0])
    win = max(int(round(window_s / dt)), 1)
    hold = max(int(round(hold_s / dt)), 1)

    # Causal moving average over one dither window to avoid edge zero-padding bias
    csum = np.cumsum(np.insert(cp, 0, 0.0))
    cp_ma = np.empty_like(cp, dtype=float)
    for i in range(len(cp)):
        start = max(0, i - win + 1)
        cp_ma[i] = (csum[i + 1] - csum[start]) / (i + 1 - start)

    within = cp_ma >= (1.0 - tol) * cp_max

    run = 0
    for i, ok in enumerate(within):
        run = run + 1 if ok else 0
        if run >= hold:
            return float(t[i - hold + 1])
    return float("nan")


def compute_metrics(sim: dict, cp_true, params: TurbineParams | None = None) -> dict:
    """Compute all required tracking, energy, control-effort, and constraint metrics."""
    if params is None:
        params = TurbineParams()
    t = sim["t"]
    dt = float(t[1] - t[0])
    K_true = k_opt_hss(cp_true, params)

    energy_mwh = float(np.sum(sim["P_elec"]) * dt / 3.6e9)
    ideal_energy_mwh = float(np.sum(sim["P_ideal_elec"]) * dt / 3.6e9)
    energy_loss_pct = 100.0 * (ideal_energy_mwh - energy_mwh) / max(ideal_energy_mwh, 1e-12)

    dTg = np.diff(sim["Tg"])
    dTg_dt = dTg / dt
    dTg_std_nms = float(np.std(dTg_dt))
    Tg_tv_mnm = float(np.sum(np.abs(dTg)) / 1e6)

    lam_rms_err = float(np.sqrt(np.mean((sim["lam"] - cp_true.lam_opt) ** 2)))
    t_conv = convergence_time(t, sim["cp"], cp_true.cp_max)

    sat_cnt = int(np.sum(sim["sat_viol"]))
    rate_cnt = int(np.sum(sim["rate_viol"]))
    torque_cnt = int(np.sum(sim["sat_viol"] | sim["rate_viol"]))
    speed_cnt = int(np.sum(sim["speed_viol"]))
    n = len(t)

    k_final = float(np.mean(sim["K_hat"][-int(200.0 / dt):]))
    k_err_pct = 100.0 * abs(k_final - K_true) / max(K_true, 1e-9)

    return {
        "energy_mwh": energy_mwh,
        "ideal_energy_mwh": ideal_energy_mwh,
        "energy_loss_pct": energy_loss_pct,
        "conv_time_s": t_conv,
        "dTg_std_nms": dTg_std_nms,
        "Tg_tv_mnm": Tg_tv_mnm,
        "lam_rms_err": lam_rms_err,
        "sat_viol_count": sat_cnt,
        "rate_viol_count": rate_cnt,
        "speed_viol_count": speed_cnt,
        "speed_viol_pct": 100.0 * speed_cnt / n,
        "torque_viol_pct": 100.0 * torque_cnt / n,
        "total_viol_pct": 100.0 * (sat_cnt + rate_cnt + speed_cnt) / n,
        "K_hat_final": k_final,
        "K_err_pct": k_err_pct,
    }
