"""
Philox4x32-10: a counter-based random number generator, in NumPy and CUDA C.

A counter-based RNG is a pure function:

    random_bits = philox(counter, key)

with no hidden state. Any thread can generate "the random numbers for loan i
in scenario j" directly, by using (i, j) as the counter. That gives:

  * parallelism: no shared state, no per-thread state to initialise or store
  * reproducibility: the same seed gives the same numbers on CPU and GPU,
    for any thread count, chunking or launch configuration
  * recomputation: a later kernel can regenerate exactly the same numbers
    instead of storing billions of them (see credit.py, tail contributions)

This is the generator from Salmon et al., "Parallel Random Numbers: As Easy as
1, 2, 3" (SC'11), the same algorithm as cuRAND's PHILOX4_32_10 generator and the
Random123 library.
See docs/lessons/01-counter-based-rng.md.
"""
from __future__ import annotations

import numpy as np

M0, M1 = 0xD2511F53, 0xCD9E8D57          # round multipliers
W0, W1 = 0x9E3779B9, 0xBB67AE85          # Weyl key increments (golden ratio, sqrt(3)-1)
ROUNDS = 10

# Streams separate independent uses of the same seed.
STREAM_FACTORS = 0      # systematic risk factors
STREAM_IDIO = 1         # idiosyncratic (per-loan) shocks
STREAM_PATHS = 2        # option price paths

_MASK32 = np.uint64(0xFFFFFFFF)


def philox4x32(c0, c1, c2, c3, k0, k1, rounds: int = ROUNDS, xp=np):
    """
    Vectorised Philox4x32. Inputs are uint32 arrays (or scalars) and are broadcast.
    Returns four uint32 arrays. `xp` may be numpy or cupy (same bits either way).
    """
    c0, c1, c2, c3 = (xp.asarray(c, dtype=xp.uint64) for c in (c0, c1, c2, c3))
    k0 = xp.asarray(k0, dtype=xp.uint64)
    k1 = xp.asarray(k1, dtype=xp.uint64)
    m0, m1 = np.uint64(M0), np.uint64(M1)
    for r in range(rounds):
        p0 = m0 * c0                        # < 2^64: exact in uint64
        p1 = m1 * c2
        hi0, lo0 = p0 >> np.uint64(32), p0 & _MASK32
        hi1, lo1 = p1 >> np.uint64(32), p1 & _MASK32
        c0, c1, c2, c3 = (hi1 ^ c1 ^ k0), lo1, (hi0 ^ c3 ^ k1), lo0
        if r < rounds - 1:
            k0 = (k0 + np.uint64(W0)) & _MASK32
            k1 = (k1 + np.uint64(W1)) & _MASK32
    return tuple(x.astype(xp.uint32) for x in (c0, c1, c2, c3))


def splitmix64(x: int) -> int:
    """SplitMix64 finaliser: turns nearby integers into unrelated 64-bit values."""
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def seed_to_key(seed: int) -> tuple[int, int]:
    """
    User seed -> Philox key. The seed is hashed first: people pick seeds 0, 1, 2...
    and using small consecutive integers directly as Philox keys gives correlated
    streams. Hashing makes every seed's key look random.
    """
    k = splitmix64(seed & 0xFFFFFFFFFFFFFFFF)
    return k & 0xFFFFFFFF, k >> 32


def uniform_from_bits(x, xp=np):
    """
    uint32 -> float32 in the OPEN interval (0, 1), using the top 23 bits.

    23, not 24: (2^24 - 1) + 0.5 needs 25 significant bits, so in float32 it
    rounds up to 2^24 and the "open" interval would include 1.0. With 23 bits,
    k + 0.5 is always exact. (tests/test_rng.py::test_uniform_is_open_interval)
    """
    return ((xp.asarray(x, dtype=xp.uint32) >> np.uint32(9)).astype(xp.float32) + np.float32(0.5)) \
        * np.float32(1.0 / 8388608.0)


def normals4(c0, c1, c2, seed: int, xp=np):
    """
    Four standard normals per counter (c0, c1, c2, 0) via two Box-Muller pairs.
    Float32 throughout, matching the CUDA implementation operation for operation.
    """
    k0, k1 = seed_to_key(seed)
    x0, x1, x2, x3 = philox4x32(c0, c1, c2, 0, k0, k1, xp=xp)
    u0, u1, u2, u3 = (uniform_from_bits(x, xp) for x in (x0, x1, x2, x3))
    two_pi = np.float32(6.283185307179586)
    r0 = xp.sqrt(np.float32(-2.0) * xp.log(u0))
    r1 = xp.sqrt(np.float32(-2.0) * xp.log(u2))
    return (r0 * xp.cos(two_pi * u1), r0 * xp.sin(two_pi * u1),
            r1 * xp.cos(two_pi * u3), r1 * xp.sin(two_pi * u3))


# ---------------------------------------------------------------------------
# The same generator in CUDA C. Prepended to every kernel source in kernels.py.
# ---------------------------------------------------------------------------
PHILOX_CUDA = r"""
#define PHILOX_M0 0xD2511F53u
#define PHILOX_M1 0xCD9E8D57u
#define PHILOX_W0 0x9E3779B9u
#define PHILOX_W1 0xBB67AE85u

struct u4 { unsigned int x, y, z, w; };

__device__ __forceinline__
u4 philox4x32_10(unsigned int c0, unsigned int c1, unsigned int c2, unsigned int c3,
                 unsigned int k0, unsigned int k1)
{
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        unsigned int hi0 = __umulhi(PHILOX_M0, c0), lo0 = PHILOX_M0 * c0;
        unsigned int hi1 = __umulhi(PHILOX_M1, c2), lo1 = PHILOX_M1 * c2;
        unsigned int n0 = hi1 ^ c1 ^ k0, n2 = hi0 ^ c3 ^ k1;
        c0 = n0; c1 = lo1; c2 = n2; c3 = lo0;
        k0 += PHILOX_W0; k1 += PHILOX_W1;   // the extra bump after round 10 is never used
    }
    u4 out = {c0, c1, c2, c3};
    return out;
}

__device__ __forceinline__ float u01(unsigned int x)
{
    return ((float)(x >> 9) + 0.5f) * (1.0f / 8388608.0f);    // 23 bits: never 0, never 1
}

// Four standard normals for counter (c0, c1, c2, 0): two Box-Muller pairs.
__device__ __forceinline__
void normals4(unsigned int c0, unsigned int c1, unsigned int c2,
              unsigned int k0, unsigned int k1, float out[4])
{
    u4 b = philox4x32_10(c0, c1, c2, 0u, k0, k1);
    float u0 = u01(b.x), u1 = u01(b.y), u2 = u01(b.z), u3 = u01(b.w);
    const float two_pi = 6.283185307179586f;
    float r0 = sqrtf(-2.0f * logf(u0));
    float r1 = sqrtf(-2.0f * logf(u2));
    float s, c;
    sincosf(two_pi * u1, &s, &c); out[0] = r0 * c; out[1] = r0 * s;
    sincosf(two_pi * u3, &s, &c); out[2] = r1 * c; out[3] = r1 * s;
}
"""
