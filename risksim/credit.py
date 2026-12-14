"""
Credit portfolio Monte Carlo: loss distribution, VaR, expected shortfall and
per-loan risk contributions.

Pipeline for m scenarios and n loans:
  1. systematic factors Z = L @ W, W ~ N(0, I) of shape (K, m)   [Philox stream 0]
  2. per scenario: loss = sum_i EAD_i * LGD_i * 1{X_i < Phi^-1(PD_i)}  [stream 1]
     GPU: one block per 4 scenarios, reduced with warp shuffles (kernels.credit_loss)
  3. risk measures from the m losses
  4. tail contributions: E[loss_i | scenario in tail], regenerating shocks
     instead of storing n*m of them (kernels.credit_contrib)

Because the RNG is counter-based, results don't depend on how scenarios are
chunked or which streams process them: chunking is purely a memory/overlap choice.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .backend import Backend, get_backend
from .portfolio import Portfolio
from .rng import STREAM_FACTORS, STREAM_IDIO, normals4, seed_to_key


@dataclass
class CreditResult:
    losses: np.ndarray                    # (m,) loss per scenario, KES
    expected_loss_analytic: float
    expected_loss_mc: float
    unexpected_loss: float                # standard deviation of losses
    var: dict[float, float]
    es: dict[float, float]
    tail_index: dict[float, np.ndarray]
    scenarios: int
    seed: int
    backend: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    contributions: dict[float, np.ndarray] = field(default_factory=dict)

    def report(self, total_exposure: float | None = None) -> dict:
        out = {"scenarios": self.scenarios, "seed": self.seed, "backend": self.backend,
               "expected_loss_analytic": self.expected_loss_analytic,
               "expected_loss_mc": self.expected_loss_mc,
               "unexpected_loss": self.unexpected_loss,
               "var": {str(q): v for q, v in self.var.items()},
               "expected_shortfall": {str(q): v for q, v in self.es.items()},
               "economic_capital": {str(q): v - self.expected_loss_mc for q, v in self.var.items()},
               "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()}}
        if total_exposure:
            out["var_pct_exposure"] = {str(q): v / total_exposure for q, v in self.var.items()}
        return out


# ---------------------------------------------------------------------------
def simulate_factors(bk: Backend, port: Portfolio, m: int, seed: int):
    """Correlated sector factors Z (K, m), float32, on the backend's device."""
    xp = bk.xp
    groups = xp.arange((m + 3) // 4, dtype=xp.uint32)
    W = xp.empty((port.k, groups.size * 4), dtype=xp.float32)
    for k in range(port.k):
        z4 = normals4(k, groups, STREAM_FACTORS, seed, xp=xp)
        W[k] = xp.stack(z4, axis=1).ravel()          # scenario j -> group j//4, slot j%4
    L = bk.asarray(port.cholesky)
    return (L @ W[:, :m].astype(xp.float64)).astype(xp.float32)


def _device_arrays(bk: Backend, port: Portfolio) -> dict:
    xp = bk.xp
    return {
        "ead_lgd": bk.asarray(port.ead * port.lgd, dtype=xp.float32),
        "threshold": bk.asarray(port.threshold, dtype=xp.float32),
        "sqrt_rho": bk.asarray(np.sqrt(port.rho), dtype=xp.float32),
        "sqrt_1m_rho": bk.asarray(np.sqrt(1 - port.rho), dtype=xp.float32),
        "sector": bk.asarray(port.sector, dtype=xp.int32),
    }


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def _losses_cpu(d: dict, Z, m: int, seed: int, budget: int = 2_000_000) -> np.ndarray:
    n = d["ead_lgd"].size
    loan = np.arange(n, dtype=np.uint32)[None, :]
    G = (m + 3) // 4
    gpc = max(1, budget // max(n, 1))                 # scenario groups per chunk
    loss = np.zeros(m, dtype=np.float64)
    a, b, th, el, sec = d["sqrt_rho"], d["sqrt_1m_rho"], d["threshold"], d["ead_lgd"], d["sector"]
    for g0 in range(0, G, gpc):
        g = np.arange(g0, min(G, g0 + gpc), dtype=np.uint32)
        e4 = normals4(loan, g[:, None], STREAM_IDIO, seed)
        for j in range(4):
            scen = g.astype(np.int64) * 4 + j
            ok = scen < m
            if not ok.any():
                continue
            z = Z[sec[None, :], scen[ok][:, None]]
            x = a * z + b * e4[j][ok]                 # float32, same operations as the kernel
            loss[scen[ok]] = np.where(x < th, el, np.float32(0)).sum(axis=1, dtype=np.float64)
    return loss


def _losses_gpu(d: dict, Z, m: int, seed: int, chunk: int, n_streams: int):
    import cupy as cp
    from .kernels import credit_module
    fn = credit_module().get_function("credit_loss")
    k0, k1 = seed_to_key(seed)
    n = d["ead_lgd"].size
    loss = cp.empty(m, dtype=cp.float32)
    chunk = max(4, chunk - chunk % 4)                  # chunks start on 4-scenario boundaries
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(max(1, n_streams))]
    for c, off in enumerate(range(0, m, chunk)):
        cnt = min(chunk, m - off)
        with streams[c % len(streams)]:
            fn(((cnt + 3) // 4,), (256,),
               (d["ead_lgd"], d["threshold"], d["sqrt_rho"], d["sqrt_1m_rho"], d["sector"], Z,
                cp.int32(n), cp.int64(m), cp.int64(off), cp.uint32(k0), cp.uint32(k1),
                loss[off:off + cnt]))
    for s in streams:
        s.synchronize()
    return loss.astype(cp.float64)


# ---------------------------------------------------------------------------
# Tail contributions (Euler allocation of expected shortfall)
# ---------------------------------------------------------------------------
def _contrib_cpu(d: dict, Z, tail: np.ndarray, seed: int, budget: int = 2_000_000) -> np.ndarray:
    n = d["ead_lgd"].size
    loan = np.arange(n, dtype=np.uint32)[None, :]
    acc = np.zeros(n, dtype=np.float64)
    a, b, th, el, sec = d["sqrt_rho"], d["sqrt_1m_rho"], d["threshold"], d["ead_lgd"], d["sector"]
    step = max(1, budget // max(n, 1))
    for t0 in range(0, tail.size, step):
        t = tail[t0:t0 + step].astype(np.int64)
        e4 = np.stack(normals4(loan, (t >> 2).astype(np.uint32)[:, None], STREAM_IDIO, seed))
        e = np.take_along_axis(e4, (t & 3)[None, :, None], axis=0)[0]
        x = a * Z[sec[None, :], t[:, None]] + b * e
        acc += np.where(x < th, el, np.float32(0)).sum(axis=0, dtype=np.float64)
    return acc / tail.size


def _contrib_gpu(d: dict, Z, tail, m: int, seed: int):
    import cupy as cp
    from .kernels import credit_module
    k0, k1 = seed_to_key(seed)
    n = d["ead_lgd"].size
    out = cp.empty(n, dtype=cp.float64)
    tail = cp.ascontiguousarray(cp.sort(tail).astype(cp.int64))   # sorted: neighbouring groups
    sms = cp.cuda.Device().attributes["MultiProcessorCount"]
    credit_module().get_function("credit_contrib")(
        (min((n + 127) // 128, sms * 16),), (128,),
        (d["ead_lgd"], d["threshold"], d["sqrt_rho"], d["sqrt_1m_rho"], d["sector"], Z,
         cp.int32(n), cp.int64(m), tail, cp.int32(tail.size), cp.uint32(k0), cp.uint32(k1), out))
    return out


# ---------------------------------------------------------------------------
def tail_set(xp, losses, q: float):
    """
    Indices of the k = ceil(m * (1 - q)) worst scenarios.
    VaR_q is the smallest loss in that set; ES_q is their mean. (A consistent,
    discrete definition: ES >= VaR always, and the Euler contributions sum to ES.)
    """
    m = losses.size
    k = max(1, int(math.ceil(m * (1 - q) - 1e-9)))
    idx = xp.argpartition(-losses, k - 1)[:k]
    return idx, k


def simulate(port: Portfolio, scenarios: int = 100_000, *, seed: int = 0,
             confidence: tuple[float, ...] = (0.99, 0.999), contributions: bool = False,
             backend: Backend | None = None, chunk: int = 262_144, n_streams: int = 4) -> CreditResult:
    if scenarios < 4:
        raise ValueError("need at least 4 scenarios")
    for q in confidence:
        if not 0.5 <= q < 1:
            raise ValueError("confidence levels must be in [0.5, 1)")
    bk = backend or get_backend()
    xp = bk.xp
    timings: dict[str, float] = {}

    def tick(name, t0):
        bk.synchronize()
        timings[name] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    d = _device_arrays(bk, port)
    Z = simulate_factors(bk, port, scenarios, seed)
    tick("factors", t0)

    t0 = time.perf_counter()
    losses = _losses_gpu(d, Z, scenarios, seed, chunk, n_streams) if bk.is_gpu \
        else _losses_cpu(d, Z, scenarios, seed)
    tick("losses", t0)

    t0 = time.perf_counter()
    var, es, tails, contrib = {}, {}, {}, {}
    for q in confidence:
        idx, k = tail_set(xp, losses, q)
        tail_losses = losses[idx]
        var[q] = float(tail_losses.min())
        es[q] = float(tail_losses.mean())
        tails[q] = bk.to_numpy(idx)
    tick("risk_measures", t0)

    if contributions:
        t0 = time.perf_counter()
        for q in confidence:
            if bk.is_gpu:
                c = _contrib_gpu(d, Z, bk.asarray(tails[q]), scenarios, seed)
            else:
                c = _contrib_cpu(d, Z, tails[q], seed)
            contrib[q] = bk.to_numpy(c)
        tick("contributions", t0)

    losses_np = bk.to_numpy(losses)
    return CreditResult(
        losses=losses_np, expected_loss_analytic=port.expected_loss,
        expected_loss_mc=float(losses_np.mean()), unexpected_loss=float(losses_np.std()),
        var=var, es=es, tail_index=tails, scenarios=scenarios, seed=seed, backend=bk.name,
        timings_ms=timings, contributions=contrib)


def contributions_by_sector(port: Portfolio, contrib: np.ndarray) -> dict[str, float]:
    return {s: float(contrib[port.sector == i].sum()) for i, s in enumerate(port.sectors)}


def histogram(losses: np.ndarray, bins: int = 50) -> dict:
    counts, edges = np.histogram(losses, bins=bins)
    return {"counts": counts.tolist(), "edges": edges.tolist()}
