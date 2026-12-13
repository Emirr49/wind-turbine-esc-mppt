"""Wind speed profiles (step, ramp, IEC Kaimal turbulence) and sensor noise.

Kaimal PSD and length scale traced to Jonkman (2009), TurbSim v1.50
(refs/46198.pdf): Eq. (6) p. 13, Eq. (20)-(21) p. 29, Eqs. (22)-(23) p. 30.
Time-series synthesis uses random-phase spectral representation (Shinozuka-Jan).
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class NoiseConfig:
    name: str
    sigma_omega: float  # Std of additive Gaussian noise on rotor speed [rad/s]
    sigma_power: float  # Std of additive Gaussian noise on measured power [W]


NOISE_LEVELS = {
    "none": NoiseConfig("none", sigma_omega=0.0, sigma_power=0.0),
    "low":  NoiseConfig("low",  sigma_omega=0.002, sigma_power=5.0e3),
    "high": NoiseConfig("high", sigma_omega=0.010, sigma_power=25.0e3),
}


def kaimal_length_scale(z_hub: float = 90.0) -> float:
    """IEC 61400-1 Ed. 3 longitudinal integral length scale L_u [m].

    refs/46198.pdf Eqs. (22)-(23), p. 30:
        Lambda_U = 0.7 * min(60, z_hub),  L_u = 8.10 * Lambda_U.
    """
    lambda_u = 0.7 * min(60.0, float(z_hub))
    return 8.10 * lambda_u


def kaimal_psd(f: np.ndarray, u_hub: float, ti: float, z_hub: float = 90.0) -> np.ndarray:
    """One-sided IEC Kaimal longitudinal PSD S_u(f) [(m/s)^2 / Hz].

    refs/46198.pdf Eq. (6) p. 13 (sigma_1 = TI * u_hub) and Eq. (21) p. 29.
    """
    sigma_1 = ti * u_hub 
    ## u_hub: hub height wind speed, ti: turbulence intensity (gust, ani artış yüzdesi), sigma: standard deviation
    L_u = kaimal_length_scale(z_hub) ## bir akışın uzunluğu
    denom = (1.0 + 6.0 * f * L_u / u_hub) ** (5.0 / 3.0)
    return 4.0 * (sigma_1 ** 2) * (L_u / u_hub) / denom


def generate_step_wind(
    t: np.ndarray, v_init: float = 7.0, v_final: float = 9.0, t_step: float = 200.0
) -> np.ndarray:
    """Piecewise-constant step wind profile [m/s]."""
    return np.where(t < t_step, v_init, v_final).astype(float)


def generate_ramp_wind(
    t: np.ndarray,
    v_start: float = 6.5,
    v_end: float = 9.5,
    t_start: float = 100.0,
    t_end: float = 1000.0,
) -> np.ndarray:
    """Linear ramp wind profile within Region II [m/s]."""
    frac = np.clip((t - t_start) / (t_end - t_start), 0.0, 1.0)
    return (v_start + frac * (v_end - v_start)).astype(float)


def generate_kaimal_wind(
    t: np.ndarray,
    u_hub: float = 8.0,
    ti: float = 0.12,
    z_hub: float = 90.0,
    seed: int = 42,
    v_min: float = 4.5,
    v_max: float = 11.2,
) -> np.ndarray:
    """Synthesize Kaimal turbulent wind time series via inverse FFT.

    Constructs one-sided amplitudes sqrt(2 * S_u(f_k) * df) with uniform random
    phases in [0, 2*pi) and transforms via irfft so Var(u') matches integral S_u(f) df.
    Clips gently to [v_min, v_max] to keep the turbine strictly inside Region II.
    """
    n = len(t)
    dt = float(t[1] - t[0])
    freqs = np.fft.rfftfreq(n, d=dt)
    df = freqs[1] - freqs[0]

    rng = np.random.default_rng(seed)
    psd = kaimal_psd(freqs, u_hub=u_hub, ti=ti, z_hub=z_hub)
    psd[0] = 0.0  # zero-mean fluctuation

    # Match discrete Parseval scaling for np.fft.irfft
    amps = (n / 2.0) * np.sqrt(2.0 * psd * df)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(freqs))
    spectrum = amps * np.exp(1j * phases)
    spectrum[0] = 0.0
    if n % 2 == 0:
        spectrum[-1] = np.real(spectrum[-1])

    fluct = np.fft.irfft(spectrum, n=n)
    return np.clip(u_hub + fluct, v_min, v_max)


def sample_measurement_noise(
    n: int, noise: NoiseConfig, seed: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Return (omega_noise [rad/s], power_noise [W]) arrays of length n."""
    rng = np.random.default_rng(seed)
    dw = rng.normal(0.0, noise.sigma_omega, size=n) if noise.sigma_omega > 0 else np.zeros(n)
    dp = rng.normal(0.0, noise.sigma_power, size=n) if noise.sigma_power > 0 else np.zeros(n)
    return dw, dp
