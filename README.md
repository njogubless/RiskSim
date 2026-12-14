# risksim

**A GPU Monte Carlo engine for credit and market risk.**
risksim simulates loan-portfolio losses under a multi-factor Gaussian copula (the model
family behind Basel IRB capital), reports VaR, expected shortfall and per-loan risk
contributions, runs sector stress tests, and prices European and Asian options with
variance reduction. All of it is served over a FastAPI API.

Every random number comes from a **counter-based generator (Philox4x32-10)** written once in
NumPy and once in CUDA. The two produce bit-identical streams, so results are reproducible
across CPU and GPU, across chunk sizes and across CUDA streams. That also lets the engine
*regenerate* random numbers instead of storing billions of them.

```
risksim credit --loans 10000 --scenarios 200000 --contributions
risksim stress --loans 10000 --shock agriculture=2.5 --shock transport=1.5
risksim option --style asian --steps 52 --paths 2000000 --greeks
risksim serve
```

---

## What it answers

| Question | How |
|---|---|
| *How much could this loan book lose in a 1-in-1000 year?* | 99.9% VaR and expected shortfall from the simulated loss distribution |
| *Which loans and sectors drive that tail?* | Euler (expected-shortfall) contributions, which sum exactly to ES |
| *What if agricultural defaults double after a drought?* | Sector PD multipliers, LGD and correlation shifts, base vs stressed with the same random numbers |
| *What's this Asian option worth, and how sure are we?* | Price, standard error, 95% CI, control-variate Monte Carlo |
| *Delta, gamma, vega?* | Finite differences with common random numbers |

## Architecture

```mermaid
flowchart TB
    subgraph RNG["Philox4x32-10 (NumPy == CUDA, bit for bit)"]
      S0[stream 0: factors] ; S1[stream 1: per-loan shocks] ; S2[stream 2: price paths]
    end
    P[Portfolio<br/>EAD, PD, LGD, rho, sector] --> T["thresholds Phi^-1(PD)"]
    S0 --> Z[Z = L W<br/>correlated sector factors]
    T --> K1
    Z --> K1["credit_loss kernel<br/>block = 4 scenarios<br/>1 Philox call -> 4 shocks/loan<br/>warp-shuffle reduction"]
    S1 --> K1
    K1 --> L[losses per scenario]
    L --> R[VaR / ES / EL / UL]
    R --> TS[tail scenario set]
    TS --> K2["credit_contrib kernel<br/>regenerates shocks<br/>(nothing stored)"]
    S1 --> K2
    K2 --> C[per-loan ES contributions<br/>sum = ES exactly]
    S2 --> K3["option_paths kernel<br/>antithetic pairs<br/>double accumulators"]
    K3 --> O[price, stderr, CI<br/>control variate]
```

## Validation (every engine is checked against a closed form)

| Check | Result |
|---|---|
| Philox output vs Random123 known-answer vectors | 3/3 exact |
| Homogeneous portfolio VaR vs Vasicek / Basel IRB formula (20k loans, 20k scenarios) | 99%: 2,050 vs 2,112 (−2.9%) · 99.9%: 3,592 vs 3,527 (+1.9%) |
| Sum of ES contributions vs ES | equal to 1e-15 relative |
| European call vs Black-Scholes (8.0214) | 8.0197 ± 0.0032 (z = −0.5) |
| Results independent of chunk size and stream count | identical arrays (CPU test; GPU test on Colab) |
| CPU path vs brute-force loop | equal |

The Vasicek formula assumes infinitely many loans, so a finite portfolio and a finite number
of scenarios explain the few-percent differences.

## Variance reduction (same number of paths)

| Method | European call stderr | Asian call stderr |
|---|---:|---:|
| plain Monte Carlo | 0.0208 | — |
| antithetic variates | 0.0117 | 0.0089 |
| antithetic + control variate | **0.0032** (13.5× lower variance) | **0.00037** (576× lower variance) |

The Asian option uses the geometric-average Asian, which has a closed form, as its control.
576× lower variance means 576× fewer paths for the same precision.

**Greeks need common random numbers.** For the European call, gamma by finite differences:

| | gamma |
|---|---:|
| Black-Scholes | 0.01984 |
| common random numbers (same seed for every bump) | 0.01953 |
| independent seeds | **−0.03875** (wrong sign) |

## Performance

| task | CPU (NumPy) | GPU |
|---|---:|---:|
| credit: 10,000 loans × 20,000 scenarios (+ contributions) | 5.3 s | *run notebook* |
| credit: 10,000 loans × 200,000 scenarios | ~50 s (est.) | |
| Asian option: 1M paths × 52 steps | | |

Fill in the GPU column with `notebooks/colab_benchmark.ipynb` on a free T4 (`risksim bench
--backend both` prints the table). The credit kernel is pure compute (one Philox call per
loan per 4 scenarios, with no per-scenario memory traffic), the kind of workload where GPUs
lead CPUs by the widest margin.

## Quick start

```bash
pip install -e ".[dev]"          # CPU
pip install -e ".[gpu,dev]"      # + CuPy (CUDA 12.x)
pytest                           # 44 tests; GPU parity tests skip without a GPU
```

```bash
risksim serve &
curl -s localhost:8000/v1/credit/var -H 'content-type: application/json' \
  -d '{"synthetic": {"n_loans": 10000}, "scenarios": 100000, "top_k": 5}'

curl -s localhost:8000/v1/credit/stress -H 'content-type: application/json' \
  -d '{"synthetic": {"n_loans": 10000}, "scenarios": 100000,
       "shock": {"pd_multiplier": {"agriculture": 2.5}, "lgd_add": 0.05}}'

curl -s localhost:8000/v1/options/price -H 'content-type: application/json' \
  -d '{"style": "asian", "S0": 100, "K": 100, "r": 0.05, "sigma": 0.2, "T": 1,
       "steps": 52, "paths": 2000000, "greeks": true}'
```
You can also post your own loans: `{"portfolio": {"loans": [{"ead": 250000, "pd": 0.03,
"lgd": 0.45, "sector": "retail"}, ...]}}`.

## Design decisions → lessons

Each lesson in [`docs/lessons/`](docs/lessons) is written to stand alone as an article.

1. **Counter-based RNG.** Random numbers as a pure function of (index, seed): parallel,
   reproducible, regenerable. → [Lesson 1](docs/lessons/01-counter-based-rng.md)
2. **Kernel shape for a sum over loans per scenario.** A block per 4 scenarios, one Philox
   call feeding all 4, warp-shuffle reduction. → [Lesson 2](docs/lessons/02-reduction-kernel-design.md)
3. **Recompute, don't store.** Tail contributions regenerate n × |tail| shocks instead of
   keeping n × m. → [Lesson 3](docs/lessons/03-recompute-dont-store.md)
4. **Variance reduction.** Antithetic variates, control variates and common random numbers,
   with the numbers above. → [Lesson 4](docs/lessons/04-variance-reduction.md)
5. **Validating Monte Carlo.** Closed forms, standard errors, known-answer tests, brute force.
   → [Lesson 5](docs/lessons/05-validating-monte-carlo.md)
6. **Precision, FMA and streams.** Why `--fmad=false`, float32 vs float64, and chunking over
   CUDA streams. → [Lesson 6](docs/lessons/06-precision-and-streams.md)

More: [`docs/DESIGN.md`](docs/DESIGN.md) · [`docs/RESOURCES.md`](docs/RESOURCES.md) · [`ARTICLES.md`](ARTICLES.md)

## Talking about this project in an interview
- **Model:** multi-factor Gaussian copula. Correlated sector factors via Cholesky. Default
  when the latent variable falls below Φ⁻¹(PD).
- **GPU design:** the work is a sum over n loans for each of m scenarios. A block handles 4
  scenarios, threads stride over loans (coalesced loan reads, factor values broadcast from
  cache), and partial sums are reduced with `__shfl_down_sync`.
- **RNG:** I implemented Philox4x32-10 in CUDA and NumPy, checked it against published
  known-answer vectors, and hash user seeds into keys.
- **Bug I caught with a test:** converting 32-bit integers to float uniforms with 24 bits can
  round up to exactly 1.0 in float32. The fix is 23 bits.
- **Validation:** Vasicek formula, Black-Scholes, exact Euler sums, chunk-invariance, brute force.
- **Limitations:** one-period default model (no migration or maturity adjustment), Gaussian
  copula (no tail dependence, so a t-copula is the next step), GBM for options (no volatility smile).

## Project layout
```
risksim/   rng (Philox, NumPy + CUDA), analytic, portfolio, credit, options, kernels, api, cli, bench
tests/     RNG known answers + CUDA compile, credit vs Vasicek/brute force, options vs Black-Scholes, API, GPU parity
docs/      DESIGN.md, RESOURCES.md, lessons/
notebooks/ colab_benchmark.ipynb
```

## License
MIT
