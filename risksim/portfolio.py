"""
Loan portfolio model: multi-factor Gaussian copula (the CreditMetrics / Basel IRB family).

Each loan i belongs to a sector s(i). Its creditworthiness in a scenario is

    X_i = sqrt(rho_i) * Z_s(i)  +  sqrt(1 - rho_i) * eps_i

  Z    : correlated sector factors (the economy), shared by every loan in a sector
  eps  : the loan's own idiosyncratic shock
  rho  : how strongly the loan follows its sector

The loan defaults when X_i < Phi^-1(PD_i), which happens with probability PD_i
by construction. Correlation enters only through the shared Z: in a bad year
for agriculture, many agricultural loans default together, which is exactly
what fattens the tail of the loss distribution.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .analytic import norm_ppf

SECTORS = ["agriculture", "retail", "transport", "manufacturing", "services", "construction"]
SECTOR_RHO = {"agriculture": 0.20, "retail": 0.14, "transport": 0.18,
              "manufacturing": 0.16, "services": 0.12, "construction": 0.22}
GRADE_PD = {"A": 0.005, "B": 0.012, "C": 0.03, "D": 0.07, "E": 0.15}
COLLATERAL_LGD = {"secured": 0.35, "group_guarantee": 0.45, "unsecured": 0.65}


def default_sector_correlation(sectors: list[str] = SECTORS) -> np.ndarray:
    """Base 0.35 between sectors, higher for closely linked pairs."""
    k = len(sectors)
    c = np.full((k, k), 0.35)
    linked = {("agriculture", "transport"): 0.55, ("retail", "services"): 0.50,
              ("manufacturing", "construction"): 0.50, ("retail", "transport"): 0.45}
    idx = {s: i for i, s in enumerate(sectors)}
    for (a, b), v in linked.items():
        if a in idx and b in idx:
            c[idx[a], idx[b]] = c[idx[b], idx[a]] = v
    np.fill_diagonal(c, 1.0)
    return c


@dataclass
class Portfolio:
    ead: np.ndarray          # exposure at default (KES), float32
    pd: np.ndarray           # one-year probability of default, float32
    lgd: np.ndarray          # loss given default (fraction), float32
    rho: np.ndarray          # factor loading (asset correlation), float32
    sector: np.ndarray       # sector index, int32
    sectors: list[str] = field(default_factory=lambda: list(SECTORS))
    factor_corr: np.ndarray = field(default_factory=default_sector_correlation)

    def __post_init__(self):
        self.ead = np.asarray(self.ead, dtype=np.float32)
        self.pd = np.asarray(self.pd, dtype=np.float32)
        self.lgd = np.asarray(self.lgd, dtype=np.float32)
        self.rho = np.asarray(self.rho, dtype=np.float32)
        self.sector = np.asarray(self.sector, dtype=np.int32)
        self.factor_corr = np.asarray(self.factor_corr, dtype=np.float64)
        self.validate()

    # ------------------------------------------------------------------ checks
    @property
    def n(self) -> int:
        return int(self.ead.size)

    @property
    def k(self) -> int:
        return len(self.sectors)

    def validate(self) -> None:
        n = self.ead.size
        for name in ("pd", "lgd", "rho", "sector"):
            if getattr(self, name).size != n:
                raise ValueError(f"{name} has {getattr(self, name).size} entries, expected {n}")
        if n == 0:
            raise ValueError("portfolio is empty")
        if np.any(self.ead < 0) or not np.all(np.isfinite(self.ead)):
            raise ValueError("ead must be finite and >= 0")
        if np.any((self.pd <= 0) | (self.pd >= 1)):
            raise ValueError("pd must be strictly between 0 and 1")
        if np.any((self.lgd < 0) | (self.lgd > 1)):
            raise ValueError("lgd must be in [0, 1]")
        if np.any((self.rho < 0) | (self.rho >= 1)):
            raise ValueError("rho must be in [0, 1)")
        if np.any((self.sector < 0) | (self.sector >= self.k)):
            raise ValueError(f"sector index out of range 0..{self.k - 1}")
        c = self.factor_corr
        if c.shape != (self.k, self.k) or not np.allclose(c, c.T) or not np.allclose(np.diag(c), 1):
            raise ValueError("factor_corr must be a symmetric KxK matrix with unit diagonal")
        try:
            np.linalg.cholesky(c)
        except np.linalg.LinAlgError as e:
            raise ValueError("factor_corr must be positive definite") from e

    # ------------------------------------------------------------------ derived
    @property
    def threshold(self) -> np.ndarray:
        """Default barrier Phi^-1(PD)."""
        return norm_ppf(self.pd.astype(np.float64)).astype(np.float32)

    @property
    def cholesky(self) -> np.ndarray:
        return np.linalg.cholesky(self.factor_corr)

    @property
    def expected_loss(self) -> float:
        return float(np.sum(self.ead.astype(np.float64) * self.lgd * self.pd))

    @property
    def total_exposure(self) -> float:
        return float(self.ead.astype(np.float64).sum())

    def stressed(self, pd_multiplier: dict[str, float] | None = None,
                 lgd_add: float = 0.0, rho_add: float = 0.0) -> "Portfolio":
        """A copy with sector PD multipliers and/or LGD and correlation shifts."""
        mult = np.ones(self.k)
        for name, m in (pd_multiplier or {}).items():
            if name not in self.sectors:
                raise ValueError(f"unknown sector {name!r}")
            if m <= 0:
                raise ValueError("PD multipliers must be positive")
            mult[self.sectors.index(name)] = m
        return replace(self,
                       pd=np.clip(self.pd * mult[self.sector], 1e-6, 0.999),
                       lgd=np.clip(self.lgd + lgd_add, 0, 1),
                       rho=np.clip(self.rho + rho_add, 0, 0.99))

    def summary(self) -> dict:
        by_sector = {}
        for i, s in enumerate(self.sectors):
            m = self.sector == i
            by_sector[s] = {"loans": int(m.sum()), "exposure": float(self.ead[m].sum()),
                            "mean_pd": float(self.pd[m].mean()) if m.any() else 0.0}
        return {"loans": self.n, "total_exposure": self.total_exposure,
                "expected_loss": self.expected_loss, "by_sector": by_sector}


def generate_portfolio(n: int = 10_000, seed: int = 0) -> Portfolio:
    """A synthetic SME / micro-loan book: sectors, rating grades, collateral types."""
    rng = np.random.default_rng(seed)
    sector = rng.choice(len(SECTORS), n, p=[0.25, 0.22, 0.15, 0.12, 0.16, 0.10])
    grade = rng.choice(list(GRADE_PD), n, p=[0.10, 0.25, 0.35, 0.20, 0.10])
    pd = np.array([GRADE_PD[g] for g in grade]) * rng.lognormal(0, 0.15, n)
    collateral = rng.choice(list(COLLATERAL_LGD), n, p=[0.35, 0.40, 0.25])
    lgd = np.clip(np.array([COLLATERAL_LGD[c] for c in collateral]) + rng.normal(0, 0.05, n), 0.05, 0.95)
    ead = np.round(rng.lognormal(np.log(150_000), 1.1, n), -2)
    rho = np.array([SECTOR_RHO[SECTORS[s]] for s in sector])
    return Portfolio(ead=ead, pd=np.clip(pd, 1e-4, 0.5), lgd=lgd, rho=rho, sector=sector)


def homogeneous_portfolio(n: int, pd: float, rho: float, ead: float = 1.0, lgd: float = 1.0) -> Portfolio:
    """Single-sector, identical loans: the case the Vasicek formula describes."""
    return Portfolio(ead=np.full(n, ead), pd=np.full(n, pd), lgd=np.full(n, lgd),
                     rho=np.full(n, rho), sector=np.zeros(n, dtype=np.int32),
                     sectors=["all"], factor_corr=np.ones((1, 1)))
