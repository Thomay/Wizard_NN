#ifndef WIZARD_RNG_H
#define WIZARD_RNG_H

#include <math.h>
#include <stdint.h>

/* Small, fast, seedable pseudo-random generator (xoshiro256**).
 * Every random draw goes through an explicit Rng, so experiments are
 * reproducible and threads never share generator state. */
typedef struct {
    uint64_t s[4];
} Rng;

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void rng_seed(Rng *rng, uint64_t seed) {
    for (int i = 0; i < 4; i++) rng->s[i] = splitmix64(&seed);
}

/* Seed of the `stream`-th generator derived from `base` (e.g. one per deal). */
static inline uint64_t seed_mix(uint64_t base, uint64_t stream) {
    uint64_t x = base ^ (0xD1B54A32D192ED03ULL * (stream + 1));
    return splitmix64(&x);
}

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t rng_u64(Rng *rng) {
    uint64_t *s = rng->s;
    uint64_t result = rotl64(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return result;
}

/* Uniform integer in [0, n) for n >= 1, without modulo bias (Lemire's method). */
static inline int rng_int(Rng *rng, int n) {
    uint32_t bound = (uint32_t)n;
    uint64_t m = (rng_u64(rng) >> 32) * bound;
    if ((uint32_t)m < bound) {
        uint32_t threshold = (0u - bound) % bound;
        while ((uint32_t)m < threshold) m = (rng_u64(rng) >> 32) * bound;
    }
    return (int)(m >> 32);
}

/* Uniform double in [0, 1). */
static inline double rng_uniform(Rng *rng) { return (double)(rng_u64(rng) >> 11) * 0x1.0p-53; }

/* Standard normal sample (Box-Muller). */
static inline double rng_normal(Rng *rng) {
    double u1 = 1.0 - rng_uniform(rng); /* in (0, 1], so log() is finite */
    double u2 = rng_uniform(rng);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

/* Uniformly chosen set bit of a non-zero 64-bit mask. */
static inline int rng_bit(Rng *rng, uint64_t mask) {
    int k = rng_int(rng, __builtin_popcountll(mask));
    while (k-- > 0) mask &= mask - 1;
    return __builtin_ctzll(mask);
}

#endif
