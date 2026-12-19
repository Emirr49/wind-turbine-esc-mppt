"""Data-driven Cp(lambda) regression, model selection, and uncertainty models.

Implements polynomial Ridge regression from scratch (without sklearn or
curve_fit) using a strict 60/20/20 Train/Validation/Test split on simulated
noisy aerodynamic measurements from the NREL 5-MW beta = 0 deg BEM table.
Standardization parameters (mean, std) are fitted on the training set only.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

DEFAULT_TABLE_PATH = Path(__file__).resolve().parents[1] / "data" / "Cp_Ct_Cq.NREL5MW.txt"


def load_nrel_cp_table(path: str | Path = DEFAULT_TABLE_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Load (tsr_grid, cp_beta0) from the NREL 5-MW rotor performance table."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    pitch = np.fromstring(lines[3], sep=" ")
    tsr = np.fromstring(lines[5], sep=" ")
    beta0_idx = int(np.where(np.isclose(pitch, 0.0))[0][0])
    cp_start = next(i for i, l in enumerate(lines) if l.startswith("# Power coefficient")) + 1
    cp_mat = np.array([np.fromstring(lines[cp_start + r], sep=" ") for r in range(len(tsr))])
    return tsr, cp_mat[:, beta0_idx]


def generate_cp_dataset(
    tsr_tab: np.ndarray,
    cp_tab: np.ndarray,
    n_samples: int = 60,
    noise_std: float = 0.008,
    seed: int = 21,
) -> dict:
    """Generate synthetic noisy Cp measurements and split 60/20/20 Train/Val/Test.

    Random uniform excitation across the operating range [2.0, 14.5] simulates
    noisy steady-state aerodynamic identification runs without data leakage.
    """
    rng = np.random.default_rng(seed)
    spline = CubicSpline(tsr_tab, cp_tab, bc_type="natural")

    lam_all = np.sort(rng.uniform(float(tsr_tab[0]), float(tsr_tab[-1]), size=n_samples))
    cp_clean = spline(lam_all)
    cp_meas = cp_clean + rng.normal(0.0, noise_std, size=n_samples)

    # Shuffle indices once with fixed seed and partition 60% / 20% / 20%
    perm = rng.permutation(n_samples)
    n_tr = int(0.60 * n_samples)
    n_va = int(0.20 * n_samples)
    idx_tr = np.sort(perm[:n_tr])
    idx_va = np.sort(perm[n_tr:n_tr + n_va])
    idx_te = np.sort(perm[n_tr + n_va:])

    return {
        "lam_train": lam_all[idx_tr], "cp_train": cp_meas[idx_tr],
        "lam_val": lam_all[idx_va],   "cp_val": cp_meas[idx_va],
        "lam_test": lam_all[idx_te],  "cp_test": cp_meas[idx_te],
        "spline_ref": spline,
        "lam_bounds": (float(tsr_tab[0]), float(tsr_tab[-1])),
    }


def _vandermonde(z: np.ndarray, degree: int) -> np.ndarray:
    """Construct polynomial design matrix [1, z, z^2, ..., z^d]."""
    return np.column_stack([z ** k for k in range(degree + 1)])


def fit_polynomial_ridge(
    lam_train: np.ndarray,
    cp_train: np.ndarray,
    degree: int,
    alpha: float = 1e-4,
) -> tuple[np.ndarray, float, float]:
    """Fit regularized polynomial regression from scratch via normal equations.

    Preprocessing (z-score standardization) is computed strictly from lam_train.
    The intercept term w_0 is left unpenalized.
    """
    mu_tr = float(np.mean(lam_train))
    std_tr = float(np.std(lam_train))
    z_tr = (lam_train - mu_tr) / std_tr

    phi = _vandermonde(z_tr, degree)
    reg = alpha * np.eye(degree + 1)
    reg[0, 0] = 0.0  # Do not penalize bias term
    weights = np.linalg.solve(phi.T @ phi + reg, phi.T @ cp_train)
    return weights, mu_tr, std_tr


@dataclass(frozen=True)
class CpModel:
    """Learned or perturbed aerodynamic Cp(lambda) model for Region II."""
    name: str
    weights: tuple[float, ...]
    mu_lam: float
    std_lam: float
    lam_min: float = 2.0
    lam_max: float = 14.5
    lam_scale: float = 1.0   # >1 shifts lam_opt right; <1 shifts left
    cp_scale: float = 1.0    # scales peak power coefficient
    shape_exp: float = 1.0   # >1 sharpens peak roll-off
    lam_opt: float = 0.0
    cp_max: float = 0.0
    peak_base: float = 0.4703

    def __call__(self, lam):
        if np.ndim(lam) == 0:
            le = float(lam) / self.lam_scale
            if le < self.lam_min:
                le = self.lam_min
            elif le > self.lam_max:
                le = self.lam_max
            z = (le - self.mu_lam) / self.std_lam
            base = 0.0
            for w in reversed(self.weights):
                base = base * z + w
            if self.shape_exp != 1.0:
                norm = base / self.peak_base
                sign = 1.0 if norm >= 0.0 else -1.0
                return self.cp_scale * self.peak_base * sign * ((abs(norm)) ** self.shape_exp)
            return self.cp_scale * base

        lam_arr = np.asarray(lam, dtype=float)
        lam_eff = np.clip(lam_arr / self.lam_scale, self.lam_min, self.lam_max)
        z = (lam_eff - self.mu_lam) / self.std_lam
        base = np.zeros_like(z, dtype=float)
        for w in reversed(self.weights):
            base = base * z + w
        if self.shape_exp != 1.0:
            norm = base / self.peak_base
            cp = self.cp_scale * self.peak_base * np.sign(norm) * (np.abs(norm) ** self.shape_exp)
        else:
            cp = self.cp_scale * base
        return cp


def _with_optimum(model: CpModel) -> CpModel:
    """Evaluate numerical peak (lam_opt, cp_max) on a fine TSR grid."""
    grid = np.linspace(model.lam_min, model.lam_max, 25000)
    vals = model(grid)
    idx = int(np.argmax(vals))
    return CpModel(
        name=model.name,
        weights=model.weights,
        mu_lam=model.mu_lam,
        std_lam=model.std_lam,
        lam_min=model.lam_min,
        lam_max=model.lam_max,
        lam_scale=model.lam_scale,
        cp_scale=model.cp_scale,
        shape_exp=model.shape_exp,
        lam_opt=float(grid[idx]),
        cp_max=float(vals[idx]),
    )


def select_and_fit_nominal_cp(
    table_path: str | Path = DEFAULT_TABLE_PATH,
    degrees: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
    alpha: float = 0.0,
) -> tuple[CpModel, dict, list[dict], dict]:
    """Run polynomial degree selection on Train/Val/Test splits.

    Returns (best_nominal_model, fit_stats, degree_sweep_rows, dataset).
    """
    tsr_tab, cp_tab = load_nrel_cp_table(table_path)
    data = generate_cp_dataset(tsr_tab, cp_tab)
    lam_min, lam_max = data["lam_bounds"]

    sweep_rows = []
    best_deg = degrees[0]
    best_val_rmse = float("inf")
    best_candidate = None

    for deg in degrees:
        w, mu_tr, std_tr = fit_polynomial_ridge(data["lam_train"], data["cp_train"], deg, alpha=alpha)
        cand = CpModel(
            name=f"poly_d{deg}",
            weights=tuple(float(x) for x in w),
            mu_lam=mu_tr,
            std_lam=std_tr,
            lam_min=lam_min,
            lam_max=lam_max,
        )
        tr_err = data["cp_train"] - cand(data["lam_train"])
        va_err = data["cp_val"] - cand(data["lam_val"])
        te_err = data["cp_test"] - cand(data["lam_test"])

        tr_rmse = float(np.sqrt(np.mean(tr_err ** 2)))
        va_rmse = float(np.sqrt(np.mean(va_err ** 2)))
        te_rmse = float(np.sqrt(np.mean(te_err ** 2)))
        ss_tot = float(np.sum((data["cp_test"] - np.mean(data["cp_test"])) ** 2))
        te_r2 = float(1.0 - np.sum(te_err ** 2) / ss_tot)

        cand_opt = _with_optimum(cand)
        sweep_rows.append({
            "degree": deg,
            "alpha": alpha,
            "train_rmse": round(tr_rmse, 6),
            "val_rmse": round(va_rmse, 6),
            "test_rmse": round(te_rmse, 6),
            "test_r2": round(te_r2, 6),
            "lam_opt": round(cand_opt.lam_opt, 4),
            "cp_max": round(cand_opt.cp_max, 5),
        })
        if va_rmse < best_val_rmse:
            best_val_rmse = va_rmse
            best_deg = deg
            best_candidate = cand_opt

    assert best_candidate is not None
    nom = _with_optimum(CpModel(
        name="nominal",
        weights=best_candidate.weights,
        mu_lam=best_candidate.mu_lam,
        std_lam=best_candidate.std_lam,
        lam_min=lam_min,
        lam_max=lam_max,
    ))
    best_row = next(r for r in sweep_rows if r["degree"] == best_deg)
    stats = {
        "best_degree": best_deg,
        "alpha": alpha,
        "train_rmse": best_row["train_rmse"],
        "val_rmse": best_row["val_rmse"],
        "test_rmse": best_row["test_rmse"],
        "test_r2": best_row["test_r2"],
        "table_cp_max": float(np.max(cp_tab)),
        "table_lam_opt": float(tsr_tab[int(np.argmax(cp_tab))]),
        "fit_cp_max": nom.cp_max,
        "fit_lam_opt": nom.lam_opt,
    }
    return nom, stats, sweep_rows, data


def build_cp_suite(table_path: str | Path = DEFAULT_TABLE_PATH):
    """Build learned nominal Cp model and 3 true plant scenarios in Region II.

    - 'none':     0% mismatch (true plant matches nominal curve).
    - 'moderate': +10% lam_opt shift, -8% peak degradation (mild erosion/pitch bias).
    - 'large':    -16% lam_opt shift, -18% peak degradation, sharper roll-off (icing/fouling).
    """
    nom, stats, sweep_rows, data = select_and_fit_nominal_cp(table_path)
    moderate = _with_optimum(CpModel(
        name="moderate",
        weights=nom.weights, mu_lam=nom.mu_lam, std_lam=nom.std_lam,
        lam_min=nom.lam_min, lam_max=nom.lam_max,
        lam_scale=1.08, cp_scale=0.92, shape_exp=1.25,
        peak_base=nom.cp_max,
    ))
    large = _with_optimum(CpModel(
        name="large",
        weights=nom.weights, mu_lam=nom.mu_lam, std_lam=nom.std_lam,
        lam_min=nom.lam_min, lam_max=nom.lam_max,
        lam_scale=0.82, cp_scale=0.82, shape_exp=1.65,
        peak_base=nom.cp_max,
    ))
    suite = {"nominal": nom, "none": nom, "moderate": moderate, "large": large}
    return suite, stats, sweep_rows, data
