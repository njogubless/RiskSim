"""
Closed-form results used to validate the Monte Carlo engines.

If a simulation can't reproduce a known answer, nothing else it says can be
trusted. Each engine is tested against one of these (see tests/).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr, ndtri

norm_cdf = ndtr
norm_ppf = ndtri


def black_scholes(S0: float, K: float, r: float, sigma: float, T: float, call: bool = True) -> dict:
    """European option price and Greeks (no dividends)."""
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    disc = math.exp(-r * T)
    pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
    if call:
        price = S0 * ndtr(d1) - K * disc * ndtr(d2)
        delta = ndtr(d1)
    else:
        price = K * disc * ndtr(-d2) - S0 * ndtr(-d1)
        delta = ndtr(d1) - 1.0
    return {"price": float(price), "delta": float(delta),
            "gamma": float(pdf_d1 / (S0 * sq)), "vega": float(S0 * pdf_d1 * math.sqrt(T))}


def geometric_asian(S0: float, K: float, r: float, sigma: float, T: float, steps: int,
                    call: bool = True) -> float:
    """
    Price of a discretely monitored geometric-average Asian option (monitoring at
    T/steps, 2T/steps, ..., T). ln(G) is normal, so the price is Black-Scholes-like:
        mu  = ln S0 + (r - sigma^2/2) T (n+1) / (2n)
        var = sigma^2 T (n+1)(2n+1) / (6 n^2)
    Used as the control variate for the arithmetic Asian (no closed form exists).
    """
    n = steps
    mu = math.log(S0) + (r - 0.5 * sigma * sigma) * T * (n + 1) / (2 * n)
    var = sigma * sigma * T * (n + 1) * (2 * n + 1) / (6 * n * n)
    sd = math.sqrt(var)
    d1 = (mu - math.log(K) + var) / sd
    d2 = d1 - sd
    disc = math.exp(-r * T)
    fwd = math.exp(mu + 0.5 * var)          # E[G]
    if call:
        return float(disc * (fwd * ndtr(d1) - K * ndtr(d2)))
    return float(disc * (K * ndtr(-d2) - fwd * ndtr(-d1)))


def vasicek_quantile(pd: float, rho: float, q: float) -> float:
    """
    Loss fraction at confidence q for an infinitely granular, homogeneous
    portfolio under the one-factor Gaussian copula (Vasicek 1987/2002). This is
    the formula inside the Basel II/III IRB capital requirement.
    """
    return float(ndtr((ndtri(pd) + math.sqrt(rho) * ndtri(q)) / math.sqrt(1 - rho)))


def monte_carlo_ci(mean: float, stderr: float, z: float = 1.96) -> tuple[float, float]:
    return mean - z * stderr, mean + z * stderr


def quantile_stderr(n: int, q: float, density_at_q: float) -> float:
    """Asymptotic standard error of an empirical q-quantile: sqrt(q(1-q)/n) / f(x_q)."""
    return math.sqrt(q * (1 - q) / n) / density_at_q if density_at_q > 0 else float("inf")


__all__ = ["norm_cdf", "norm_ppf", "black_scholes", "geometric_asian", "vasicek_quantile",
           "monte_carlo_ci", "quantile_stderr", "np"]
