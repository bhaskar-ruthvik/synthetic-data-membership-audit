from __future__ import annotations

import math

import numpy as np
from scipy import integrate
from scipy.fft import irfft, rfft
from scipy.stats import norm

# Numerical privacy accountant (Gopi, Lee and Wutschitz, 2021) for the Poisson-subsampled
# Gaussian mechanism with sampling rate q and noise multiplier sigma. One step's privacy loss
# random variable (PRV) is
#
#     Y = log(1 - q + q exp((2X - 1) / (2 sigma^2))),  X ~ (1 - q) N(0, sigma^2) + q N(1, sigma^2).
#
# Y is discretised on a grid of mesh h (cell-centred, shifted so its mean is exact), its k-fold
# composition is computed with the FFT, and epsilon is read off delta(eps) = E[(1 - e^(eps - Y))+].
# The mesh follows the paper's Theorem 5.5 for the requested eps_error, and the reported value is
# the paper's upper bound: the estimate at delta - delta_error, plus eps_error.


def epsilon(
    steps: int,
    rate: float,
    sigma: float,
    delta: float,
    eps_error: float = 0.1,
    delta_error: float | None = None,
) -> float:
    if steps == 0:
        return 0.0
    delta_error = delta_error if delta_error is not None else delta / 1000
    mean, var = _moments(rate, sigma)
    half = max(steps * mean + 20 * math.sqrt(steps * var), _loss(1 + 9 * sigma, rate, sigma)) + 3
    mesh = eps_error / math.sqrt(steps / 2 * math.log(12 / delta_error))
    size = 2 * math.ceil(half / mesh)
    if size > 2**26:
        raise ValueError(
            f"accounting grid of {size} points; epsilon is too large for these settings"
        )
    t = (np.arange(size) - size // 2) * mesh  # t = 0 at index size // 2
    pmf = np.diff(_cdf(np.append(t - mesh / 2, t[-1] + mesh / 2), rate, sigma))
    pmf /= pmf.sum()
    shift = mean - float(pmf @ t)  # the discrete mean matches the continuous one
    composed = irfft(rfft(np.fft.ifftshift(pmf)) ** steps, n=size)
    composed = np.fft.fftshift(composed)
    grid = t + steps * shift
    return _epsilon_at(composed, grid, delta - delta_error) + eps_error


# One step's privacy loss for a value x of X (used to size the grid).
def _loss(x: float, q: float, sigma: float) -> float:
    return math.log(1 - q + q * math.exp((2 * x - 1) / (2 * sigma**2)))


def _cdf(y: np.ndarray, q: float, sigma: float) -> np.ndarray:
    out = np.zeros_like(y)
    valid = y > math.log1p(-q) if q < 1 else np.ones_like(y, dtype=bool)
    z = np.log((np.exp(y[valid]) - (1 - q)) / q)  # back from Y to X: x = sigma^2 z + 1/2
    out[valid] = q * norm.cdf((sigma**2 * z - 0.5) / sigma) + (1 - q) * norm.cdf(
        (sigma**2 * z + 0.5) / sigma
    )
    return out


def _moments(q: float, sigma: float) -> tuple[float, float]:
    def density(x: float) -> float:
        return (1 - q) * norm.pdf(x, 0, sigma) + q * norm.pdf(x, 1, sigma)

    lo, hi = -12 * sigma, 1 + 12 * sigma
    mean = integrate.quad(lambda x: density(x) * _loss(x, q, sigma), lo, hi, limit=200)[0]
    second = integrate.quad(lambda x: density(x) * _loss(x, q, sigma) ** 2, lo, hi, limit=200)[0]
    return mean, max(second - mean**2, 0.0)


def _epsilon_at(pmf: np.ndarray, t: np.ndarray, delta: float) -> float:
    tail = np.flip(np.flip(pmf).cumsum())
    tail_weighted = np.flip(np.flip(pmf * np.exp(-t)).cumsum())
    gap = np.exp(t) * tail_weighted - tail  # -delta(t), increasing in t
    i = int(np.searchsorted(gap, -delta, side="left"))
    if i <= 0 or i >= len(t):
        raise ValueError("epsilon is outside the accounting grid")
    return float(np.log((tail[i] - delta) / tail_weighted[i]))
