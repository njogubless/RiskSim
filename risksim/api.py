"""
FastAPI service.

  GET  /health
  POST /v1/credit/var       loss distribution, VaR, ES, top risk contributors
  POST /v1/credit/stress    base vs stressed (sector PD multipliers, LGD/correlation shifts)
  POST /v1/options/price    European / Asian option price, CI, analytic check, optional Greeks

Simulations are CPU/GPU-bound, so they run in a worker thread (run_in_threadpool)
to keep the event loop free. A lock serialises GPU work: one simulation at a time
uses the whole device, which beats several competing for it.
"""
from __future__ import annotations

import threading
import time
import uuid
from typing import Literal

import numpy as np
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from .backend import get_backend
from .credit import contributions_by_sector, histogram, simulate
from .options import OptionSpec, greeks, price
from .portfolio import SECTOR_RHO, SECTORS, Portfolio, default_sector_correlation, generate_portfolio

app = FastAPI(title="risksim", version="0.1.0",
              description="GPU Monte Carlo credit and market risk")
_gpu_lock = threading.Lock()

MAX_LOANS, MAX_SCENARIOS, MAX_PATHS = 200_000, 2_000_000, 20_000_000


@app.middleware("http")
async def request_id(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
    return response


@app.exception_handler(ValueError)
async def value_error(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class Loan(BaseModel):
    ead: float = Field(ge=0, description="Exposure at default (KES)")
    pd: float = Field(gt=0, lt=1, description="One-year probability of default")
    lgd: float = Field(ge=0, le=1, description="Loss given default")
    sector: str
    rho: float | None = Field(default=None, ge=0, lt=1, description="Asset correlation (default: sector value)")


class PortfolioIn(BaseModel):
    loans: list[Loan] = Field(min_length=1, max_length=MAX_LOANS)
    sectors: list[str] = Field(default_factory=lambda: list(SECTORS))
    factor_corr: list[list[float]] | None = None

    def build(self) -> Portfolio:
        idx = {s: i for i, s in enumerate(self.sectors)}
        unknown = {l.sector for l in self.loans} - idx.keys()
        if unknown:
            raise ValueError(f"unknown sectors: {sorted(unknown)}")
        corr = np.asarray(self.factor_corr) if self.factor_corr is not None \
            else default_sector_correlation(self.sectors)
        return Portfolio(
            ead=[l.ead for l in self.loans], pd=[l.pd for l in self.loans],
            lgd=[l.lgd for l in self.loans],
            rho=[l.rho if l.rho is not None else SECTOR_RHO.get(l.sector, 0.15) for l in self.loans],
            sector=[idx[l.sector] for l in self.loans], sectors=list(self.sectors), factor_corr=corr)


class Synthetic(BaseModel):
    n_loans: int = Field(default=10_000, ge=1, le=MAX_LOANS)
    seed: int = 0


class CreditRequest(BaseModel):
    portfolio: PortfolioIn | None = None
    synthetic: Synthetic | None = None
    scenarios: int = Field(default=100_000, ge=4, le=MAX_SCENARIOS)
    confidence: list[float] = Field(default=[0.99, 0.999], min_length=1, max_length=5)
    seed: int = 0
    contributions: bool = True
    top_k: int = Field(default=10, ge=0, le=1000)
    histogram_bins: int = Field(default=50, ge=5, le=500)

    @model_validator(mode="after")
    def one_source(self):
        if (self.portfolio is None) == (self.synthetic is None):
            raise ValueError("provide exactly one of 'portfolio' or 'synthetic'")
        if any(not 0.5 <= q < 1 for q in self.confidence):
            raise ValueError("confidence levels must be in [0.5, 1)")
        return self

    def build(self) -> Portfolio:
        return self.portfolio.build() if self.portfolio else \
            generate_portfolio(self.synthetic.n_loans, self.synthetic.seed)


class Shock(BaseModel):
    pd_multiplier: dict[str, float] = Field(default_factory=dict)
    lgd_add: float = Field(default=0.0, ge=-1, le=1)
    rho_add: float = Field(default=0.0, ge=-0.5, le=0.5)


class StressRequest(CreditRequest):
    shock: Shock
    contributions: bool = False


class OptionRequest(BaseModel):
    style: Literal["european", "asian"] = "european"
    type: Literal["call", "put"] = "call"
    S0: float = Field(gt=0)
    K: float = Field(gt=0)
    r: float = Field(ge=-0.5, le=1)
    sigma: float = Field(gt=0, le=5)
    T: float = Field(gt=0, le=50)
    steps: int = Field(default=1, ge=1, le=4096)
    paths: int = Field(default=1_000_000, ge=2, le=MAX_PATHS)
    seed: int = 0
    antithetic: bool = True
    control_variate: bool = True
    greeks: bool = False


# ---------------------------------------------------------------------------
def _run_credit(req: CreditRequest, port: Portfolio, contributions: bool) -> dict:
    with _gpu_lock:
        res = simulate(port, req.scenarios, seed=req.seed, confidence=tuple(req.confidence),
                       contributions=contributions, backend=get_backend())
    out = {"portfolio": port.summary(), "risk": res.report(port.total_exposure),
           "histogram": histogram(res.losses, req.histogram_bins)}
    if contributions:
        q = max(req.confidence)
        c = res.contributions[q]
        top = np.argsort(-c)[:req.top_k]
        out["contributions"] = {
            "confidence": q, "sum": float(c.sum()), "expected_shortfall": res.es[q],
            "by_sector": contributions_by_sector(port, c),
            "top_loans": [{"loan": int(i), "contribution": float(c[i]), "share": float(c[i] / res.es[q]),
                           "ead": float(port.ead[i]), "pd": float(port.pd[i]),
                           "sector": port.sectors[port.sector[i]]} for i in top],
        }
    return out


@app.get("/health")
async def health():
    bk = get_backend()
    return {"status": "ok", "backend": bk.name, "device": bk.device_name}


@app.post("/v1/credit/var")
async def credit_var(req: CreditRequest):
    port = req.build()
    return await run_in_threadpool(_run_credit, req, port, req.contributions)


@app.post("/v1/credit/stress")
async def credit_stress(req: StressRequest):
    base_port = req.build()
    stressed_port = base_port.stressed(req.shock.pd_multiplier, req.shock.lgd_add, req.shock.rho_add)
    base = await run_in_threadpool(_run_credit, req, base_port, False)
    stressed = await run_in_threadpool(_run_credit, req, stressed_port, False)
    delta = {k: {q: stressed["risk"][k][q] - base["risk"][k][q] for q in base["risk"][k]}
             for k in ("var", "expected_shortfall")}
    return {"base": base["risk"], "stressed": stressed["risk"], "delta": delta,
            "expected_loss_change": stressed["portfolio"]["expected_loss"] - base["portfolio"]["expected_loss"]}


@app.post("/v1/options/price")
async def option_price(req: OptionRequest):
    spec = OptionSpec(req.style, req.type == "call", req.S0, req.K, req.r, req.sigma, req.T, req.steps)
    spec.validate()

    def run():
        with _gpu_lock:
            out = price(spec, req.paths, seed=req.seed, antithetic=req.antithetic,
                        control_variate=req.control_variate, backend=get_backend())
            if req.greeks:
                if req.sigma <= 0.01:
                    raise ValueError("greeks need sigma > 0.01 (vega bump)")
                out["greeks"] = greeks(spec, min(req.paths, 2_000_000), seed=req.seed, backend=get_backend())
        return out

    return await run_in_threadpool(run)
