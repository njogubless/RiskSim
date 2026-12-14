"""
risksim command line.

    risksim credit --loans 10000 --scenarios 200000 --contributions
    risksim stress --loans 10000 --shock agriculture=2.5 --shock transport=1.5
    risksim option --style asian --steps 52 --S0 100 --K 100 --paths 2000000 --greeks
    risksim bench  --backend both
    risksim serve  --port 8000
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _bk(name):
    from .backend import get_backend
    bk = get_backend(name)
    print(f"backend: {bk.name} ({bk.device_name})", file=sys.stderr)
    return bk


def _money(x: float) -> str:
    return f"KES {x:,.0f}"


def cmd_credit(a):
    from .credit import contributions_by_sector, simulate
    from .portfolio import generate_portfolio
    port = generate_portfolio(a.loans, a.portfolio_seed)
    r = simulate(port, a.scenarios, seed=a.seed, contributions=a.contributions, backend=_bk(a.backend))
    print(f"\n{port.n:,} loans, exposure {_money(port.total_exposure)}, {a.scenarios:,} scenarios")
    print(f"expected loss   analytic {_money(r.expected_loss_analytic)}   simulated {_money(r.expected_loss_mc)}")
    print(f"unexpected loss (std)    {_money(r.unexpected_loss)}")
    for q in r.var:
        print(f"{q:.1%}  VaR {_money(r.var[q]):>18}   ES {_money(r.es[q]):>18}   "
              f"capital (VaR - EL) {_money(r.var[q] - r.expected_loss_mc)}")
    if a.contributions:
        q = max(r.var)
        print(f"\nES contributions at {q:.1%} by sector (sum = ES):")
        for s, v in sorted(contributions_by_sector(port, r.contributions[q]).items(), key=lambda kv: -kv[1]):
            print(f"  {s:14s} {_money(v):>18}  {v / r.es[q]:6.1%}")
    print("\ntimings (ms):", {k: round(v, 1) for k, v in r.timings_ms.items()})


def cmd_stress(a):
    from .credit import simulate
    from .portfolio import generate_portfolio
    shocks = {}
    for s in a.shock:
        name, _, mult = s.partition("=")
        shocks[name] = float(mult)
    bk = _bk(a.backend)
    base = generate_portfolio(a.loans, a.portfolio_seed)
    stressed = base.stressed(shocks, a.lgd_add, a.rho_add)
    rb = simulate(base, a.scenarios, seed=a.seed, backend=bk)
    rs = simulate(stressed, a.scenarios, seed=a.seed, backend=bk)   # same seed: common random numbers
    print(f"\nshock: {shocks} lgd+{a.lgd_add} rho+{a.rho_add}")
    print(f"{'':14s}{'base':>20s}{'stressed':>20s}{'change':>12s}")
    print(f"{'EL':14s}{_money(rb.expected_loss_mc):>20s}{_money(rs.expected_loss_mc):>20s}"
          f"{rs.expected_loss_mc / rb.expected_loss_mc - 1:>11.1%}")
    for q in rb.var:
        for label, b, s in (("VaR", rb.var[q], rs.var[q]), ("ES", rb.es[q], rs.es[q])):
            print(f"{label + f' {q:.1%}':14s}{_money(b):>20s}{_money(s):>20s}{s / b - 1:>11.1%}")


def cmd_option(a):
    from .options import OptionSpec, greeks, price
    spec = OptionSpec(a.style, not a.put, a.S0, a.K, a.r, a.sigma, a.T, a.steps)
    bk = _bk(a.backend)
    r = price(spec, a.paths, seed=a.seed, antithetic=not a.no_antithetic,
              control_variate=not a.no_control, backend=bk)
    print(json.dumps({k: v for k, v in r.items() if k != "spec"}, indent=2))
    if a.greeks:
        print(json.dumps(greeks(spec, min(a.paths, 2_000_000), seed=a.seed, backend=bk), indent=2))


def cmd_bench(a):
    from .bench import run
    run(a.backend, a.loans, tuple(int(s) for s in a.scenarios.split(",")), a.paths, a.json)


def cmd_serve(a):
    import uvicorn
    if a.backend:
        os.environ["RISKSIM_BACKEND"] = a.backend
    uvicorn.run("risksim.api:app", host=a.host, port=a.port)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="risksim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def credit_args(p):
        p.add_argument("--loans", type=int, default=10_000)
        p.add_argument("--portfolio-seed", type=int, default=0)
        p.add_argument("--scenarios", type=int, default=100_000)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--backend", default="auto", choices=["auto", "cpu", "gpu"])

    p = sub.add_parser("credit", help="portfolio loss distribution, VaR, ES")
    credit_args(p)
    p.add_argument("--contributions", action="store_true")
    p.set_defaults(fn=cmd_credit)

    p = sub.add_parser("stress", help="base vs stressed portfolio")
    credit_args(p)
    p.add_argument("--shock", action="append", default=[], help="sector=PD multiplier, repeatable")
    p.add_argument("--lgd-add", type=float, default=0.0)
    p.add_argument("--rho-add", type=float, default=0.0)
    p.set_defaults(fn=cmd_stress)

    p = sub.add_parser("option", help="price a European or Asian option")
    p.add_argument("--style", default="european", choices=["european", "asian"])
    p.add_argument("--put", action="store_true")
    for name, default in (("S0", 100.0), ("K", 100.0), ("r", 0.05), ("sigma", 0.2), ("T", 1.0)):
        p.add_argument(f"--{name}", type=float, default=default)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--paths", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-antithetic", action="store_true")
    p.add_argument("--no-control", action="store_true")
    p.add_argument("--greeks", action="store_true")
    p.add_argument("--backend", default="auto", choices=["auto", "cpu", "gpu"])
    p.set_defaults(fn=cmd_option)

    p = sub.add_parser("bench", help="CPU vs GPU benchmarks")
    p.add_argument("--backend", default="both", choices=["cpu", "gpu", "both"])
    p.add_argument("--loans", type=int, default=10_000)
    p.add_argument("--scenarios", default="20000,200000")
    p.add_argument("--paths", type=int, default=1_000_000)
    p.add_argument("--json")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("serve", help="run the API")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--backend", choices=["auto", "cpu", "gpu"])
    p.set_defaults(fn=cmd_serve)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
