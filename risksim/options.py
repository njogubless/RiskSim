"""
Monte Carlo option pricing under geometric Brownian motion, with variance reduction.

  european: payoff on S_T          -> validated against Black-Scholes
  asian:    payoff on the arithmetic average of S over `steps` monitoring dates.
            No closed form, so the geometric-average Asian (which has one) is
            used as a control variate.

Variance reduction (docs/lessons/04-variance-reduction.md):
  * antithetic variates: every path z is paired with -z
  * control variates:    Y_cv = Y - b (C - E[C]), b = Cov(Y, C) / Var(C)
  * common random numbers for Greeks: bumped prices reuse the same seed
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

from .analytic import black_scholes, geometric_asian
from .backend import Backend, get_backend
from .rng import STREAM_PATHS, normals4, seed_to_key


@dataclass(frozen=True)
class OptionSpec:
    style: str = "european"      # european | asian
    call: bool = True
    S0: float = 100.0
    K: float = 100.0
    r: float = 0.05
    sigma: float = 0.2
    T: float = 1.0
    steps: int = 1               # monitoring dates (asian) / time steps

    def validate(self) -> None:
        if self.style not in ("european", "asian"):
            raise ValueError("style must be 'european' or 'asian'")
        if min(self.S0, self.K, self.sigma, self.T) <= 0:
            raise ValueError("S0, K, sigma and T must be positive")
        if not 1 <= self.steps <= 4096:
            raise ValueError("steps must be in 1..4096")


def control_mean(spec: OptionSpec) -> float:
    """E[C] (undiscounted) for the control variate used by each style."""
    if spec.style == "european":
        return spec.S0 * math.exp(spec.r * spec.T)
    return geometric_asian(spec.S0, spec.K, spec.r, spec.sigma, spec.T, spec.steps, spec.call) \
        * math.exp(spec.r * spec.T)


def analytic_reference(spec: OptionSpec) -> dict | None:
    if spec.style == "european":
        return black_scholes(spec.S0, spec.K, spec.r, spec.sigma, spec.T, spec.call)
    return {"geometric_asian_price": geometric_asian(spec.S0, spec.K, spec.r, spec.sigma, spec.T,
                                                     spec.steps, spec.call)}


# ---------------------------------------------------------------------------
# Path simulation -> 6 sums: n, sum Y, sum Y^2, sum C, sum C^2, sum YC
# ---------------------------------------------------------------------------
def _payoff(xp, x, K, call):
    return xp.maximum(x - K, 0) if call else xp.maximum(K - x, 0)


def _sums_cpu(spec: OptionSpec, n_paths: int, seed: int, antithetic: bool,
              budget: int = 4_000_000) -> np.ndarray:
    f32 = np.float32
    steps = spec.steps
    dt = f32(spec.T) / f32(steps)
    drift = (f32(spec.r) - f32(0.5) * f32(spec.sigma) * f32(spec.sigma)) * dt
    vol = f32(spec.sigma) * np.sqrt(dt)
    log_s0 = np.log(f32(spec.S0))
    K = f32(spec.K)
    groups = np.arange((steps + 3) // 4, dtype=np.uint32)[None, :]
    sums = np.zeros(6)
    chunk = max(1, budget // (groups.size * 4))
    for p0 in range(0, n_paths, chunk):
        p = np.arange(p0, min(n_paths, p0 + chunk), dtype=np.uint32)[:, None]
        z = np.stack(normals4(p, groups, STREAM_PATHS, seed), axis=2).reshape(p.size, -1)[:, :steps]
        out = []
        for sign in ((1,) if not antithetic else (1, -1)):
            logs = log_s0 + np.cumsum(drift + vol * (z if sign > 0 else -z), axis=1, dtype=f32)
            if spec.style == "asian":
                arith = np.exp(logs).sum(axis=1, dtype=f32) / f32(steps)
                geo = np.exp(logs.sum(axis=1, dtype=f32) / f32(steps))
                out.append((_payoff(np, arith, K, spec.call), _payoff(np, geo, K, spec.call)))
            else:
                st = np.exp(logs[:, -1])
                out.append((_payoff(np, st, K, spec.call), st))
        y = out[0][0] if not antithetic else f32(0.5) * (out[0][0] + out[1][0])
        c = out[0][1] if not antithetic else f32(0.5) * (out[0][1] + out[1][1])
        y, c = y.astype(np.float64), c.astype(np.float64)
        sums += [y.size, y.sum(), (y * y).sum(), c.sum(), (c * c).sum(), (y * c).sum()]
    return sums


def _sums_gpu(spec: OptionSpec, n_paths: int, seed: int, antithetic: bool) -> np.ndarray:
    import cupy as cp
    from .kernels import option_module
    k0, k1 = seed_to_key(seed)
    sms = cp.cuda.Device().attributes["MultiProcessorCount"]
    blocks = max(1, min((n_paths + 255) // 256, sms * 16))
    partials = cp.zeros((blocks, 6), dtype=cp.float64)
    option_module().get_function("option_paths")(
        (blocks,), (256,),
        (cp.int32(spec.style == "asian"), cp.int32(spec.call), cp.float32(spec.S0), cp.float32(spec.K),
         cp.float32(spec.r), cp.float32(spec.sigma), cp.float32(spec.T), cp.int32(spec.steps),
         cp.int64(n_paths), cp.int32(antithetic), cp.uint32(k0), cp.uint32(k1), partials))
    return cp.asnumpy(partials.sum(axis=0))


def price(spec: OptionSpec, paths: int = 1_000_000, *, seed: int = 0, antithetic: bool = True,
          control_variate: bool = True, backend: Backend | None = None) -> dict:
    spec.validate()
    if paths < 2:
        raise ValueError("need at least 2 paths")
    bk = backend or get_backend()
    t0 = time.perf_counter()
    s = _sums_gpu(spec, paths, seed, antithetic) if bk.is_gpu else _sums_cpu(spec, paths, seed, antithetic)
    elapsed = (time.perf_counter() - t0) * 1000

    n, sy, syy, sc, scc, syc = s
    mean_y, mean_c = sy / n, sc / n
    var_y = max(syy / n - mean_y ** 2, 0.0) * n / (n - 1)
    var_c = max(scc / n - mean_c ** 2, 0.0) * n / (n - 1)
    cov = (syc / n - mean_y * mean_c) * n / (n - 1)
    disc = math.exp(-spec.r * spec.T)

    if control_variate and var_c > 0:
        b = cov / var_c
        est = mean_y - b * (mean_c - control_mean(spec))
        var_est = max(var_y - 2 * b * cov + b * b * var_c, 0.0)
    else:
        b, est, var_est = 0.0, mean_y, var_y
    stderr = disc * math.sqrt(var_est / n)
    p = disc * est
    return {
        "price": p, "stderr": stderr, "ci95": [p - 1.96 * stderr, p + 1.96 * stderr],
        "paths": int(n), "antithetic": antithetic, "control_variate": control_variate,
        "control_beta": b,
        "variance_reduction": (var_y / var_est) if var_est > 0 else float("inf"),
        "plain_stderr": disc * math.sqrt(var_y / n),
        "analytic": analytic_reference(spec), "backend": bk.name, "elapsed_ms": elapsed,
        "spec": asdict(spec), "seed": seed,
    }


def greeks(spec: OptionSpec, paths: int = 500_000, *, seed: int = 0, common_random_numbers: bool = True,
           backend: Backend | None = None, rel_bump: float = 0.01, vol_bump: float = 0.01) -> dict:
    """
    Delta, gamma and vega by central finite differences. With common random
    numbers, all bumped prices reuse one seed, so their noise largely cancels in
    the differences. Independent seeds make the Greeks far noisier for the same cost.
    """
    h = spec.S0 * rel_bump
    seeds = [seed] * 5 if common_random_numbers else [seed + i for i in range(5)]
    kw = dict(paths=paths, antithetic=True, control_variate=False, backend=backend)
    p0 = price(spec, seed=seeds[0], **kw)["price"]
    up = price(replace(spec, S0=spec.S0 + h), seed=seeds[1], **kw)["price"]
    dn = price(replace(spec, S0=spec.S0 - h), seed=seeds[2], **kw)["price"]
    vu = price(replace(spec, sigma=spec.sigma + vol_bump), seed=seeds[3], **kw)["price"]
    vd = price(replace(spec, sigma=spec.sigma - vol_bump), seed=seeds[4], **kw)["price"]
    return {"price": p0, "delta": (up - dn) / (2 * h), "gamma": (up - 2 * p0 + dn) / (h * h),
            "vega": (vu - vd) / (2 * vol_bump), "common_random_numbers": common_random_numbers}
