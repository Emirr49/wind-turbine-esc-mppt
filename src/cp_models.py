"""Aerodynamic Cp(lambda) models for the NREL 5-MW turbine (Region II, beta=0).

Nominal model: Slootweg et al. (2003) Eqs. (4)-(5) fitted to the beta=0 deg
slice of refs/Cp_Ct_Cq.NREL5MW.txt. Perturbed ("true") models shift lambda_opt,
scale Cp_max, and alter roll-off to represent aerodynamic uncertainty/fouling.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit


def load_nrel_cp_table(path: str | Path = "refs/Cp_Ct_Cq.NREL5MW.txt"):
    """Return (tsr, cp_beta0) from the ROSCO NREL 5-MW performance table."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    pitch = np.fromstring(lines[3], sep=" ")
    tsr = np.fromstring(lines[5], sep=" ") ## tip speed ratio
    beta0_idx = int(np.where(np.isclose(pitch, 0.0))[0][0])
    cp_start = next(i for i, l in enumerate(lines) if l.startswith("# Power coefficient")) + 1
    cp_mat = np.array([np.fromstring(lines[cp_start + r], sep=" ") for r in range(len(tsr))])
    return tsr, cp_mat[:, beta0_idx]


def slootweg_cp(lam, c2: float, c6: float, c7: float, c9: float, c1: float = 0.73):
    """Slootweg et al. (2003) Eqs. (4)-(5) evaluated at pitch beta = 0 deg."""
    lam_safe = np.maximum(np.asarray(lam, dtype=float), 1e-3)
    inv_li = 1.0 / lam_safe - c9
    return c1 * (c2 * inv_li - c6) * np.exp(-c7 * inv_li)


@dataclass(frozen=True) ## global variblea yazan bir fonksiyon gibi düşün.
class CpModel:
    """Analytical Cp(lambda) curve with optional aerodynamic perturbation."""
    name: str
    c1: float
    c2: float
    c6: float
    c7: float
    c9: float
    ## lambda ile oynamak için parametreler
    lam_scale: float = 1.0   # >1 shifts lam_opt right; <1 shifts left
    cp_scale: float = 1.0    # scales peak Cp
    shape_exp: float = 1.0   # !=1 changes curve sharpness around peak
    lam_opt: float = 0.0
    cp_max: float = 0.0

    def __call__(self, lam):
        lam_arr = np.asarray(lam, dtype=float)
        lam_eff = np.maximum(lam_arr / self.lam_scale, 1e-3)
        base = slootweg_cp(lam_eff, self.c2, self.c6, self.c7, self.c9, self.c1)
        if self.shape_exp != 1.0:
            # Preserve sign while altering curvature near peak
            cp = self.cp_scale * np.sign(base) * (np.abs(base) ** self.shape_exp)
        else:
            cp = self.cp_scale * base
        return float(cp) if np.ndim(lam) == 0 else cp


def _with_optimum(model: CpModel) -> CpModel:
    """Compute (lam_opt, cp_max) numerically on a fine grid for evaluation/OTC."""
    grid = np.linspace(2.0, 16.0, 20000)
    vals = model(grid)
    idx = int(np.argmax(vals))
    return CpModel(
        name=model.name,
        c1=model.c1, c2=model.c2, c6=model.c6, c7=model.c7, c9=model.c9,
        lam_scale=model.lam_scale, cp_scale=model.cp_scale, shape_exp=model.shape_exp,
        lam_opt=float(grid[idx]), cp_max=float(vals[idx]),
    )


def fit_nominal_cp(table_path: str | Path = "refs/Cp_Ct_Cq.NREL5MW.txt"):
    """Fit Slootweg form to the beta=0 slice; return (CpModel, fit_stats)."""
    tsr, cp_b0 = load_nrel_cp_table(table_path)
    popt, _ = curve_fit(
        lambda lam, c2, c6, c7, c9: slootweg_cp(lam, c2, c6, c7, c9, c1=0.73),
        tsr, cp_b0,
        p0=[116.0, 5.0, 21.0, 0.035],
        bounds=([1.0, 0.0, 1.0, 0.0], [500.0, 50.0, 60.0, 0.2]),
        maxfev=50000,
    )
    pred = slootweg_cp(tsr, *popt, c1=0.73)
    rmse = float(np.sqrt(np.mean((cp_b0 - pred) ** 2)))
    r2 = float(1.0 - np.sum((cp_b0 - pred) ** 2) / np.sum((cp_b0 - np.mean(cp_b0)) ** 2))
    model = _with_optimum(CpModel(
        name="nominal", c1=0.73,
        c2=float(popt[0]), c6=float(popt[1]), c7=float(popt[2]), c9=float(popt[3]),
    ))
    stats = {
        "rmse": rmse, "r2": r2,
        "table_cp_max": float(np.max(cp_b0)),
        "table_lam_opt": float(tsr[int(np.argmax(cp_b0))]),
        "fit_cp_max": model.cp_max, "fit_lam_opt": model.lam_opt,
    }
    return model, stats


def build_cp_suite(table_path: str | Path = "refs/Cp_Ct_Cq.NREL5MW.txt"):
    """Return dict of nominal and 3 'true' Cp models (none, moderate, large)."""
    nom, stats = fit_nominal_cp(table_path)
    moderate = _with_optimum(CpModel(
        name="moderate", c1=nom.c1, c2=nom.c2, c6=nom.c6, c7=nom.c7, c9=nom.c9,
        lam_scale=1.12, cp_scale=0.92, shape_exp=1.0,
    ))
    large = _with_optimum(CpModel(
        name="large", c1=nom.c1, c2=nom.c2, c6=nom.c6, c7=nom.c7, c9=nom.c9,
        lam_scale=0.82, cp_scale=0.85, shape_exp=1.15,
    ))
    return {"nominal": nom, "none": nom, "moderate": moderate, "large": large}, stats
