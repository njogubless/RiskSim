"""
CUDA kernels for the credit and option engines.

Compiled with --fmad=false so that `a*z + b*e` is computed as two rounded
multiplies and a rounded add, exactly like NumPy does in float32. Without it,
the compiler may fuse a multiply-add (FMA, one rounding) and a loan sitting
right on its default barrier could flip between CPU and GPU, or between two
kernels that must agree (losses vs. tail contributions).
See docs/lessons/06-precision-and-streams.md.
"""
from __future__ import annotations

from functools import lru_cache

from .rng import PHILOX_CUDA, STREAM_IDIO, STREAM_PATHS

COMMON = PHILOX_CUDA + r"""
__inline__ __device__ float warp_sum(float v)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__inline__ __device__ double warp_sum_d(double v)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
"""

CREDIT_SRC = COMMON + r"""
#define STREAM_IDIO %(stream_idio)du

// One block = 4 consecutive scenarios. Threads stride over loans; ONE Philox
// call per loan yields the 4 idiosyncratic shocks for those 4 scenarios.
extern "C" __global__
void credit_loss(const float* __restrict__ ead_lgd, const float* __restrict__ threshold,
                 const float* __restrict__ sqrt_rho, const float* __restrict__ sqrt_1m_rho,
                 const int* __restrict__ sector, const float* __restrict__ Z,   // Z: (K, m_total)
                 int n, long long m_total, long long scen_offset,
                 unsigned int k0, unsigned int k1, float* __restrict__ loss)
{
    long long s0 = scen_offset + 4LL * blockIdx.x;            // multiple of 4
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float e[4];
        normals4((unsigned int)i, (unsigned int)(s0 >> 2), STREAM_IDIO, k0, k1, e);
        const int   s  = sector[i];
        const float a  = sqrt_rho[i], b = sqrt_1m_rho[i], th = threshold[i], el = ead_lgd[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            long long sj = s0 + j;
            if (sj < m_total) {
                float x = a * Z[(long long)s * m_total + sj] + b * e[j];   // latent variable
                if (x < th) acc[j] += el;                                 // default -> loss
            }
        }
    }
    // block reduction: warp shuffles, then one warp reduces the per-warp sums
    __shared__ float part[4][32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = warp_sum(acc[j]);
        if (lane == 0) part[j][wid] = v;
    }
    __syncthreads();
    if (wid == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = warp_sum(lane < nwarps ? part[j][lane] : 0.0f);
            if (lane == 0 && s0 + j < m_total) loss[s0 + j - scen_offset] = v;
        }
    }
}

// Expected-shortfall contributions: for each loan, its average loss over the
// tail scenarios. The shocks are REGENERATED from (loan, scenario) instead of
// being stored: n x m random numbers would not fit in memory.
extern "C" __global__
void credit_contrib(const float* __restrict__ ead_lgd, const float* __restrict__ threshold,
                    const float* __restrict__ sqrt_rho, const float* __restrict__ sqrt_1m_rho,
                    const int* __restrict__ sector, const float* __restrict__ Z,
                    int n, long long m_total, const long long* __restrict__ tail, int n_tail,
                    unsigned int k0, unsigned int k1, double* __restrict__ contrib)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int   s  = sector[i];
        const float a  = sqrt_rho[i], b = sqrt_1m_rho[i], th = threshold[i], el = ead_lgd[i];
        double acc = 0.0;
        for (int t = 0; t < n_tail; ++t) {
            long long sc = tail[t];
            float e[4];
            normals4((unsigned int)i, (unsigned int)(sc >> 2), STREAM_IDIO, k0, k1, e);
            float x = a * Z[(long long)s * m_total + sc] + b * e[sc & 3];
            if (x < th) acc += el;
        }
        contrib[i] = acc / n_tail;
    }
}
""" % {"stream_idio": STREAM_IDIO}

OPTION_SRC = COMMON + r"""
#define STREAM_PATHS %(stream_paths)du

// One thread per path (or antithetic pair). Accumulates, in double:
//   n, sum Y, sum Y^2, sum C, sum C^2, sum Y*C
// Y = payoff (undiscounted), C = control variate:
//   european: C = S_T              (E[C] = S0 e^{rT})
//   asian:    C = geometric payoff (E[C] known in closed form)
extern "C" __global__
void option_paths(int asian, int is_call, float S0, float K, float r, float sigma, float T,
                  int steps, long long n_paths, int antithetic,
                  unsigned int k0, unsigned int k1, double* __restrict__ partials)
{
    const float dt = T / steps;
    const float drift = (r - 0.5f * sigma * sigma) * dt;
    const float vol = sigma * sqrtf(dt);
    const float logS0 = logf(S0);
    double acc[6] = {0, 0, 0, 0, 0, 0};

    for (long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x; p < n_paths;
         p += (long long)gridDim.x * blockDim.x) {
        float lp = logS0, lm = logS0;          // + and - (antithetic) paths
        float sp = 0.f, sm = 0.f, gp = 0.f, gm = 0.f;
        for (int s = 0; s < steps; s += 4) {
            float z[4];
            normals4((unsigned int)p, (unsigned int)(s >> 2), STREAM_PATHS, k0, k1, z);
            for (int j = 0; j < 4 && s + j < steps; ++j) {
                lp += drift + vol * z[j];
                lm += drift - vol * z[j];
                sp += expf(lp); gp += lp;
                sm += expf(lm); gm += lm;
            }
        }
        float y, c;
        if (asian) {
            float ap = sp / steps, gpv = expf(gp / steps);
            float yp = is_call ? fmaxf(ap - K, 0.f) : fmaxf(K - ap, 0.f);
            float cp = is_call ? fmaxf(gpv - K, 0.f) : fmaxf(K - gpv, 0.f);
            y = yp; c = cp;
            if (antithetic) {
                float am = sm / steps, gmv = expf(gm / steps);
                y = 0.5f * (yp + (is_call ? fmaxf(am - K, 0.f) : fmaxf(K - am, 0.f)));
                c = 0.5f * (cp + (is_call ? fmaxf(gmv - K, 0.f) : fmaxf(K - gmv, 0.f)));
            }
        } else {
            float STp = expf(lp);
            y = is_call ? fmaxf(STp - K, 0.f) : fmaxf(K - STp, 0.f);
            c = STp;
            if (antithetic) {
                float STm = expf(lm);
                y = 0.5f * (y + (is_call ? fmaxf(STm - K, 0.f) : fmaxf(K - STm, 0.f)));
                c = 0.5f * (STp + STm);
            }
        }
        acc[0] += 1.0; acc[1] += y; acc[2] += (double)y * y;
        acc[3] += c;   acc[4] += (double)c * c; acc[5] += (double)y * c;
    }

    __shared__ double part[6][32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int k = 0; k < 6; ++k) {
        double v = warp_sum_d(acc[k]);
        if (lane == 0) part[k][wid] = v;
    }
    __syncthreads();
    if (wid == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        for (int k = 0; k < 6; ++k) {
            double v = warp_sum_d(lane < nwarps ? part[k][lane] : 0.0);
            if (lane == 0) partials[blockIdx.x * 6 + k] = v;
        }
    }
}
""" % {"stream_paths": STREAM_PATHS}

OPTIONS = ("--fmad=false",)


@lru_cache(maxsize=1)
def credit_module():
    import cupy as cp
    return cp.RawModule(code=CREDIT_SRC, options=OPTIONS)


@lru_cache(maxsize=1)
def option_module():
    import cupy as cp
    return cp.RawModule(code=OPTION_SRC, options=OPTIONS)
