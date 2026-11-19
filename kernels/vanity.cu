// GF(2^255 - 19) in 8 x 32-bit limbs, values kept in [0, 2^256) and reduced via 2^256 = 38.
#include <stdint.h>

// build.rs reads these values for src/cuda.rs.
// Table points per batch; each thread checks 2 * BATCH + 1 keys per iteration.
#define BATCH 128
#define BLOCK 128
#define BLOCKS_PER_SM 6

struct fe {
    uint32_t v[8];
};

__device__ __forceinline__ fe fe_one() {
    fe r = {{1, 0, 0, 0, 0, 0, 0, 0}};
    return r;
}

// r += 38 * c for small c (< 2^16). A carry out leaves r < 38c, so the second fold cannot carry.
__device__ __forceinline__ void fold(fe &r, uint32_t c) {
    uint32_t c2;
    asm("mad.lo.cc.u32 %0, %9, 38, %0;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.cc.u32 %7, %7, 0;\n\t"
        "addc.u32 %8, 0, 0;"
        : "+r"(r.v[0]), "+r"(r.v[1]), "+r"(r.v[2]), "+r"(r.v[3]), "+r"(r.v[4]), "+r"(r.v[5]),
          "+r"(r.v[6]), "+r"(r.v[7]), "=r"(c2)
        : "r"(c));
    r.v[0] += 38 * c2;
}

__device__ __forceinline__ fe fe_add(fe a, const fe &b) {
    uint32_t c;
    asm("add.cc.u32 %0, %0, %9;\n\t"
        "addc.cc.u32 %1, %1, %10;\n\t"
        "addc.cc.u32 %2, %2, %11;\n\t"
        "addc.cc.u32 %3, %3, %12;\n\t"
        "addc.cc.u32 %4, %4, %13;\n\t"
        "addc.cc.u32 %5, %5, %14;\n\t"
        "addc.cc.u32 %6, %6, %15;\n\t"
        "addc.cc.u32 %7, %7, %16;\n\t"
        "addc.u32 %8, 0, 0;"
        : "+r"(a.v[0]), "+r"(a.v[1]), "+r"(a.v[2]), "+r"(a.v[3]), "+r"(a.v[4]), "+r"(a.v[5]),
          "+r"(a.v[6]), "+r"(a.v[7]), "=r"(c)
        : "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]), "r"(b.v[5]),
          "r"(b.v[6]), "r"(b.v[7]));
    fold(a, c);
    return a;
}

// a - b; a borrow means the result wrapped by 2^256 = 38, so subtract 38 (twice at most).
__device__ __forceinline__ fe fe_sub(fe a, const fe &b) {
    uint32_t c = 0;
    asm("sub.cc.u32 %0, %0, %9;\n\t"
        "subc.cc.u32 %1, %1, %10;\n\t"
        "subc.cc.u32 %2, %2, %11;\n\t"
        "subc.cc.u32 %3, %3, %12;\n\t"
        "subc.cc.u32 %4, %4, %13;\n\t"
        "subc.cc.u32 %5, %5, %14;\n\t"
        "subc.cc.u32 %6, %6, %15;\n\t"
        "subc.cc.u32 %7, %7, %16;\n\t"
        "subc.u32 %8, 0, 0;\n\t"
        "and.b32 %8, %8, 38;\n\t"
        "sub.cc.u32 %0, %0, %8;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.cc.u32 %6, %6, 0;\n\t"
        "subc.cc.u32 %7, %7, 0;\n\t"
        "subc.u32 %8, 0, 0;\n\t"
        "and.b32 %8, %8, 38;\n\t"
        "sub.u32 %0, %0, %8;"
        : "+r"(a.v[0]), "+r"(a.v[1]), "+r"(a.v[2]), "+r"(a.v[3]), "+r"(a.v[4]), "+r"(a.v[5]),
          "+r"(a.v[6]), "+r"(a.v[7]), "+r"(c)
        : "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]), "r"(b.v[5]),
          "r"(b.v[6]), "r"(b.v[7]));
    return a;
}

// Reduces a 512-bit product r to [0, 2^256) via 2^256 = 38.
__device__ __forceinline__ fe reduce(const uint32_t (&r)[16]) {
    fe l;
    for (int i = 0; i < 8; i++) l.v[i] = r[i];
    uint32_t c = 0;
    asm("mad.lo.cc.u32 %0, %9, 38, %0;\n\t"
        "madc.lo.cc.u32 %1, %10, 38, %1;\n\t"
        "madc.lo.cc.u32 %2, %11, 38, %2;\n\t"
        "madc.lo.cc.u32 %3, %12, 38, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, 38, %4;\n\t"
        "madc.lo.cc.u32 %5, %14, 38, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, 38, %6;\n\t"
        "madc.lo.cc.u32 %7, %16, 38, %7;\n\t"
        "addc.u32 %8, 0, 0;\n\t"
        "mad.hi.cc.u32 %1, %9, 38, %1;\n\t"
        "madc.hi.cc.u32 %2, %10, 38, %2;\n\t"
        "madc.hi.cc.u32 %3, %11, 38, %3;\n\t"
        "madc.hi.cc.u32 %4, %12, 38, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, 38, %5;\n\t"
        "madc.hi.cc.u32 %6, %14, 38, %6;\n\t"
        "madc.hi.cc.u32 %7, %15, 38, %7;\n\t"
        "madc.hi.u32 %8, %16, 38, %8;"
        : "+r"(l.v[0]), "+r"(l.v[1]), "+r"(l.v[2]), "+r"(l.v[3]), "+r"(l.v[4]), "+r"(l.v[5]),
          "+r"(l.v[6]), "+r"(l.v[7]), "+r"(c)
        : "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]),
          "r"(r[15]));
    fold(l, c);
    return l;
}

// Plain 64-bit row sums compile to one IMAD.WIDE per product, cheaper than mad.lo/madc.hi pairs.
__device__ __forceinline__ fe fe_mul(const fe &a, const fe &b) {
    uint32_t r[16] = {0};
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint64_t c = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            uint64_t t = (uint64_t)a.v[i] * b.v[j] + r[i + j] + c;
            r[i + j] = (uint32_t)t;
            c = t >> 32;
        }
        r[i + 8] = (uint32_t)c;
    }
    return reduce(r);
}

// Single carry-chain steps. Volatile keeps them in order, so the carry flag flows between them.
#define CHAIN_OP(name, op)                                                                         \
    __device__ __forceinline__ uint32_t name(uint32_t a, uint32_t b, uint32_t c) {                 \
        uint32_t d;                                                                                \
        asm volatile(op " %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));                    \
        return d;                                                                                  \
    }
CHAIN_OP(mad_lo_cc, "mad.lo.cc.u32")
CHAIN_OP(madc_lo_cc, "madc.lo.cc.u32")
CHAIN_OP(mad_hi_cc, "mad.hi.cc.u32")
CHAIN_OP(madc_hi_cc, "madc.hi.cc.u32")

__device__ __forceinline__ uint32_t add_cc(uint32_t a, uint32_t b) {
    uint32_t d;
    asm volatile("add.cc.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t addc_cc(uint32_t a, uint32_t b) {
    uint32_t d;
    asm volatile("addc.cc.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t carry() {
    uint32_t d;
    asm volatile("addc.u32 %0, 0, 0;" : "=r"(d));
    return d;
}

// Cross products a[i] a[j] (i < j) once, doubled, plus the squares: 36 products instead of 64.
__device__ __forceinline__ fe fe_sqr(const fe &a) {
    uint32_t r[16] = {0};
#pragma unroll
    for (int i = 0; i < 7; i++) {
        r[2 * i + 1] = mad_lo_cc(a.v[i], a.v[i + 1], r[2 * i + 1]);
#pragma unroll
        for (int j = i + 2; j < 8; j++) r[i + j] = madc_lo_cc(a.v[i], a.v[j], r[i + j]);
        r[i + 8] = carry();
        r[2 * i + 2] = mad_hi_cc(a.v[i], a.v[i + 1], r[2 * i + 2]);
#pragma unroll
        for (int j = i + 2; j < 8; j++) r[i + j + 1] = madc_hi_cc(a.v[i], a.v[j], r[i + j + 1]);
    }
    r[1] = add_cc(r[1], r[1]);
#pragma unroll
    for (int k = 2; k < 15; k++) r[k] = addc_cc(r[k], r[k]);
    r[15] = carry();
    r[0] = mad_lo_cc(a.v[0], a.v[0], r[0]);
    r[1] = madc_hi_cc(a.v[0], a.v[0], r[1]);
#pragma unroll
    for (int i = 1; i < 8; i++) {
        r[2 * i] = madc_lo_cc(a.v[i], a.v[i], r[2 * i]);
        r[2 * i + 1] = madc_hi_cc(a.v[i], a.v[i], r[2 * i + 1]);
    }
    return reduce(r);
}

// Canonical value in [0, p).
__device__ __forceinline__ fe fe_canonical(fe a) {
    uint64_t c = (a.v[7] >> 31) * 19;
    a.v[7] &= 0x7fffffff;
    for (int i = 0; i < 8; i++) {
        c += a.v[i];
        a.v[i] = (uint32_t)c;
        c >>= 32;
    }
    fe t;
    c = 19;
    for (int i = 0; i < 8; i++) {
        c += a.v[i];
        t.v[i] = (uint32_t)c;
        c >>= 32;
    }
    if (t.v[7] >> 31) {
        t.v[7] &= 0x7fffffff;
        return t;
    }
    return a;
}

// Variable-time safegcd (Bernstein-Yang) inversion, ported from libsecp256k1's modinv32 for
// p = 2^255 - 19. Values are signed 9 x 30-bit limbs; inputs are public, so variable time is fine.
struct s30 {
    int32_t v[9];
};

struct trans {
    int32_t u, v, q, r;
};

#define M30 0x3fffffff
__device__ __constant__ int32_t P30[9] = {0x3fffffed, M30, M30, M30, M30, M30, M30, M30, 0x7fff};
#define PINV30 0x179435e5u  // p^-1 mod 2^30

__device__ __forceinline__ s30 to_s30(const fe &a) {
    s30 r;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        int b = 30 * i, w = b / 32, s = b % 32;
        uint64_t x = a.v[w] >> s;
        if (w + 1 < 8) x |= (uint64_t)a.v[w + 1] << (32 - s);
        r.v[i] = (int32_t)(x & M30);
    }
    return r;
}

__device__ __forceinline__ fe from_s30(const s30 &a) {
    fe r;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int b = 32 * i, w = b / 30, s = b % 30;
        uint64_t x = (uint64_t)(uint32_t)a.v[w] >> s | (uint64_t)(uint32_t)a.v[w + 1] << (30 - s);
        if (w + 2 < 9) x |= (uint64_t)(uint32_t)a.v[w + 2] << (60 - s);
        r.v[i] = (uint32_t)x;
    }
    return r;
}

// -f^-1 mod 256 for odd f, by Newton iteration instead of a lookup table.
__device__ __forceinline__ uint32_t neg_inv8(uint32_t f) {
    uint32_t x = (3 * f) ^ 2;
    x *= 2 - f * x;
    return -x;
}

// 30 divsteps on the low limbs of f and g; returns the new eta and the transition matrix.
__device__ __forceinline__ int32_t divsteps_30(int32_t eta, uint32_t f, uint32_t g, trans &t) {
    uint32_t u = 1, v = 0, q = 0, r = 1;
    int i = 30;
    for (;;) {
        int zeros = __ffs(g | 0xffffffffu << i) - 1;
        g >>= zeros, u <<= zeros, v <<= zeros, eta -= zeros, i -= zeros;
        if (i == 0) break;
        if (eta < 0) {
            uint32_t tmp;
            eta = -eta;
            tmp = f, f = g, g = -tmp;
            tmp = u, u = q, q = -tmp;
            tmp = v, v = r, r = -tmp;
        }
        int limit = eta + 1 > i ? i : eta + 1;
        uint32_t w = g * neg_inv8(f) & (0xffffffffu >> (32 - limit)) & 255;
        g += f * w, q += u * w, r += v * w;
    }
    t = {(int32_t)u, (int32_t)v, (int32_t)q, (int32_t)r};
    return eta;
}

// (f, g) = t (f, g) / 2^30.
__device__ __forceinline__ void update_fg(s30 &f, s30 &g, const trans &t) {
    int64_t cf = ((int64_t)t.u * f.v[0] + (int64_t)t.v * g.v[0]) >> 30;
    int64_t cg = ((int64_t)t.q * f.v[0] + (int64_t)t.r * g.v[0]) >> 30;
#pragma unroll
    for (int i = 1; i < 9; i++) {
        cf += (int64_t)t.u * f.v[i] + (int64_t)t.v * g.v[i];
        cg += (int64_t)t.q * f.v[i] + (int64_t)t.r * g.v[i];
        f.v[i - 1] = (int32_t)cf & M30, cf >>= 30;
        g.v[i - 1] = (int32_t)cg & M30, cg >>= 30;
    }
    f.v[8] = (int32_t)cf, g.v[8] = (int32_t)cg;
}

// (d, e) = t (d, e) / 2^30 mod p, adding multiples of p so the division is exact.
__device__ __forceinline__ void update_de(s30 &d, s30 &e, const trans &t) {
    int32_t sd = d.v[8] >> 31, se = e.v[8] >> 31;
    int32_t md = (t.u & sd) + (t.v & se), me = (t.q & sd) + (t.r & se);
    int64_t cd = (int64_t)t.u * d.v[0] + (int64_t)t.v * e.v[0];
    int64_t ce = (int64_t)t.q * d.v[0] + (int64_t)t.r * e.v[0];
    md -= (PINV30 * (uint32_t)cd + md) & M30;
    me -= (PINV30 * (uint32_t)ce + me) & M30;
    cd = (cd + (int64_t)P30[0] * md) >> 30;
    ce = (ce + (int64_t)P30[0] * me) >> 30;
#pragma unroll
    for (int i = 1; i < 9; i++) {
        cd += (int64_t)t.u * d.v[i] + (int64_t)t.v * e.v[i] + (int64_t)P30[i] * md;
        ce += (int64_t)t.q * d.v[i] + (int64_t)t.r * e.v[i] + (int64_t)P30[i] * me;
        d.v[i - 1] = (int32_t)cd & M30, cd >>= 30;
        e.v[i - 1] = (int32_t)ce & M30, ce >>= 30;
    }
    d.v[8] = (int32_t)cd, e.v[8] = (int32_t)ce;
}

// r (negated if sign < 0) reduced to [0, p).
__device__ __forceinline__ fe normalize(s30 r, int32_t sign) {
    int32_t c = r.v[8] >> 31;
    for (int i = 0; i < 9; i++) r.v[i] += P30[i] & c;
    c = sign >> 31;
    for (int i = 0; i < 9; i++) r.v[i] = (r.v[i] ^ c) - c;
    for (int i = 0; i < 8; i++) r.v[i + 1] += r.v[i] >> 30, r.v[i] &= M30;
    c = r.v[8] >> 31;
    for (int i = 0; i < 9; i++) r.v[i] += P30[i] & c;
    for (int i = 0; i < 8; i++) r.v[i + 1] += r.v[i] >> 30, r.v[i] &= M30;
    return from_s30(r);
}

__device__ fe fe_invert(const fe &x) {
    s30 d = {}, e = {}, f, g = to_s30(fe_canonical(x));
    e.v[0] = 1;
    for (int i = 0; i < 9; i++) f.v[i] = P30[i];
    int32_t eta = -1, any;
#pragma unroll 1
    do {
        trans t;
        eta = divsteps_30(eta, f.v[0], g.v[0], t);
        update_de(d, e, t);
        update_fg(f, g, t);
        any = 0;
        for (int i = 0; i < 9; i++) any |= g.v[i];
    } while (any);
    return normalize(d, f.v[8]);
}

__device__ __forceinline__ fe shfl(const fe &a, int lane) {
    fe r;
    for (int i = 0; i < 8; i++) r.v[i] = __shfl_sync(0xffffffff, a.v[i], lane);
    return r;
}

// Inverse of every thread's a with one inversion per block: 1/a_t = (a_0 ... a_(t-1)) (a_(t+1) ... a_last) / total.
// Warps scan prefix and suffix products with shuffles; warp 0 combines the warp totals and inverts.
__device__ __forceinline__ fe block_invert(const fe &a) {
    constexpr int WARPS = BLOCK / 32;
    __shared__ fe tot[WARPS], scale[WARPS];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    fe p = a, q = a;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        fe x = shfl(p, lane - o), y = shfl(q, lane + o);
        p = fe_mul(p, lane >= o ? x : fe_one());
        q = fe_mul(q, lane + o < 32 ? y : fe_one());
    }
    if (lane == 31) tot[w] = p;
    __syncthreads();
    if (w == 0) {
        fe pre[WARPS], suf = fe_one();
        pre[0] = fe_one();
        for (int k = 1; k < WARPS; k++) pre[k] = fe_mul(pre[k - 1], tot[k - 1]);
        fe inv = fe_invert(fe_mul(pre[WARPS - 1], tot[WARPS - 1]));
        for (int k = WARPS - 1; k >= 0; k--) {
            if (lane == k) scale[k] = fe_mul(fe_mul(pre[k], suf), inv);
            suf = fe_mul(suf, tot[k]);
        }
    }
    __syncthreads();
    fe pe = shfl(p, lane - 1), qe = shfl(q, lane + 1);
    return fe_mul(fe_mul(lane > 0 ? pe : fe_one(), lane < 31 ? qe : fe_one()), scale[w]);
}

// First 8 bytes of the canonical encoding, as a big-endian integer.
__device__ __forceinline__ uint64_t fe_prefix(const fe &x) {
    uint64_t lo = (uint64_t)x.v[1] << 32 | x.v[0];
    uint32_t correction = 19 * (x.v[7] >> 31);
    // After folding bit 255, one more subtraction of p may be needed. The
    // low word gains another 19 exactly when the remaining 255 bits plus
    // correction + 19 reach 2^255.
    if (lo > UINT64_MAX - (correction + 19) &&
        (x.v[2] & x.v[3] & x.v[4] & x.v[5] & x.v[6] & (x.v[7] | 0x80000000u)) == UINT32_MAX) {
        correction += 19;
    }
    lo += correction;
    return (uint64_t)__byte_perm((uint32_t)lo, 0, 0x0123) << 32 | __byte_perm((uint32_t)(lo >> 32), 0, 0x0123);
}

// Prefix groups: values[starts[g]..starts[g + 1]] are sorted and compared against x & masks[g].
__device__ __forceinline__ bool matches(const uint64_t *masks, const uint32_t *starts,
                                        const uint64_t *values, uint32_t groups, uint64_t x) {
    for (uint32_t g = 0; g < groups; g++) {
        uint64_t key = x & masks[g];
        uint32_t lo = starts[g], hi = starts[g + 1];
        while (lo < hi) {
            uint32_t mid = lo + (hi - lo) / 2;
            uint64_t v = values[mid];
            if (v == key) return true;
            if (v < key) lo = mid + 1;
            else hi = mid;
        }
    }
    return false;
}

// State layout: word tid * 16 + coord * 8 + limb, coords affine u, v, so the host can replace
// one thread's center with a single copy.
__device__ __forceinline__ fe load(const uint32_t *s, int coord, uint32_t tid) {
    fe r;
    for (int i = 0; i < 8; i++) r.v[i] = s[tid * 16 + coord * 8 + i];
    return r;
}

__device__ __forceinline__ void store(uint32_t *s, int coord, uint32_t tid, const fe &a) {
    for (int i = 0; i < 8; i++) s[tid * 16 + coord * 8 + i] = a.v[i];
}

// Table entries are 32-byte aligned, so each coordinate is two 128-bit loads.
__device__ __forceinline__ fe entry(const uint32_t *__restrict__ table, int i, int coord) {
    const uint4 *p = (const uint4 *)(table + (i * 2 + coord) * 8);
    uint4 lo = __ldg(p), hi = __ldg(p + 1);
    return {{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}};
}

// Low 32 or 64 bits of X_lo + 38 X_hi' for X = a^2 = X_lo + 2^256 X_hi, where X_hi' = X_hi - e with
// e in [0, 16]: columns 0..6 and the low halves of column 7 carry at most 7 + 8 into X_hi, so they
// are skipped, and columns 8 and 9 are only needed mod 2^64 and mod 2^32.
template <typename Word>
__device__ __forceinline__ Word sqr_low(const fe &a) {
    const uint32_t *v = a.v;
    Word lo = (Word)v[0] * v[0];
    Word c7 = (Word)__umulhi(v[0], v[7]) + __umulhi(v[1], v[6]) +
              __umulhi(v[2], v[5]) + __umulhi(v[3], v[4]);
    Word c8 = (Word)v[1] * v[7] + (Word)v[2] * v[6] + (Word)v[3] * v[5];
    Word hi = 2 * (c7 + c8) + (Word)v[4] * v[4];
    if (sizeof(Word) == 8) {
        uint32_t c9 = v[2] * v[7] + v[3] * v[6] + v[4] * v[5];
        hi += (uint64_t)c9 << 33;
        lo += (uint64_t)(v[0] * v[1]) << 33;
    }
    return lo + 38 * hi;
}

__device__ __forceinline__ uint64_t lo64(const fe &a) { return (uint64_t)a.v[1] << 32 | a.v[0]; }

// For each i, writes mul, add, sub, invert, sqr of a[i], b[i] (8 words each), the prefix and sqr_low (2 words each).
extern "C" __global__ void field_test(const uint32_t *a, const uint32_t *b, uint32_t *out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fe x, y;
    for (int k = 0; k < 8; k++) x.v[k] = a[8 * i + k], y.v[k] = b[8 * i + k];
    fe r[5] = {fe_mul(x, y), fe_add(x, y), fe_sub(x, y), fe_invert(x), fe_sqr(x)};
    uint32_t *o = out + 44 * i;
    for (int j = 0; j < 5; j++)
        for (int k = 0; k < 8; k++) o[8 * j + k] = r[j].v[k];
    uint64_t p = fe_prefix(x);
    o[40] = (uint32_t)(p >> 32), o[41] = (uint32_t)p;
    uint64_t l = sqr_low<uint64_t>(x);
    o[42] = (uint32_t)l, o[43] = (uint32_t)(l >> 32);
}

struct Matcher {
    const uint64_t *masks;
    const uint32_t *starts;
    const uint64_t *values;
    uint32_t groups;
    uint64_t chars[6];
    uint64_t chars3_wide;  // chars[3] widened by one position either way
    uint32_t *hits;
    uint32_t max_hits;
    uint32_t prefix_mask, prefix_limit;
};

// Hits are appended as (tid, j, iter, prefix hi, prefix lo) after the count in hits[0].
__device__ __forceinline__ void check(const Matcher &m, const fe &u, uint32_t tid, uint32_t j, uint32_t it) {
    uint64_t p = fe_prefix(u);
    bool maybe = m.chars[0] >> (p >> 58) & m.chars[1] >> (p >> 52 & 63) & 1;
    if (maybe && matches(m.masks, m.starts, m.values, m.groups, p)) {
        uint32_t k = atomicAdd(m.hits, 1);
        if (k < m.max_hits) {
            uint32_t *h = m.hits + 1 + 5 * k;
            h[0] = tid, h[1] = j, h[2] = it, h[3] = (uint32_t)(p >> 32), h[4] = (uint32_t)p;
        }
    }
}

// l is the low 64 bits of u + k p - 38 e with k in [-5, 78] (the unreduced u) and e in [0, 16]
// (from sqr_low), so the low 64 bits of u are l + 19 k + 38 e, an offset in [-95, 2090], and bits
// 16.. differ from those of l by -1, 0 or 1. Characters 3..5 of the key live in those bits
// (little-endian bits 16..21, 26..31 and 24..25 + 36..39), so this test never misses.
__device__ __forceinline__ bool maybe_fast(const Matcher &m, uint64_t l) {
    uint64_t h = l >> 16;
    uint32_t c3 = h & 63, c4 = h >> 10 & 63, c5 = (h >> 8 & 3) << 4 | (h >> 20 & 15);
    // Unless character 3 is 0 or 63, the -1/+1 cannot carry into characters 4 and 5.
    if (c3 - 1 < 62) return m.chars3_wide >> c3 & m.chars[4] >> c4 & m.chars[5] >> c5 & 1;
    bool any = false;
#pragma unroll
    for (int c = -1; c <= 1; c++) {
        uint64_t x = h + c;
        uint32_t c3 = x & 63, c4 = x >> 10 & 63, c5 = (x >> 8 & 3) << 4 | (x >> 20 & 15);
        any |= m.chars[3] >> c3 & m.chars[4] >> c4 & m.chars[5] >> c5 & 1;
    }
    return any;
}

enum Filter { EXACT, BITMAP, SINGLE_PREFIX };

template <Filter F>
__device__ __forceinline__ bool maybe_match(const Matcher &m, const fe &slope, uint64_t base) {
    if (F == SINGLE_PREFIX) {
        uint32_t estimate = sqr_low<uint32_t>(slope) - (uint32_t)base;
        // Every correction is a multiple of 19. Division modulo the known bytes
        // maps the 116 possible corrections to consecutive integers, even across wraparound.
        constexpr uint32_t inv19 = 0x286bca1bu;
        return (((m.prefix_limit - estimate) * inv19) & m.prefix_mask) <= 115u;
    }
    return maybe_fast(m, sqr_low<uint64_t>(slope) - base);
}

// Each thread holds a center C and checks u(C + (j - BATCH) G) for j in 0..=2 BATCH, where
// table entry i < BATCH is (i + 1) G and entry BATCH is the center step (2 BATCH + 1) G.
// On v^2 = u^3 + A u^2 + u, u(C +- P) = lambda^2 - A - uC - uP with lambda = (+-vP - vC) / (uP - uC),
// so both signs share one inverse, and all inverses of a thread share one batch inversion.
template <Filter F>
__device__ __forceinline__ void walk_body(uint32_t *state, const uint32_t *__restrict__ table, const Matcher &m,
                                          uint32_t iters) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    fe cu = load(state, 0, tid), cv = load(state, 1, tid), acc[BATCH + 1];
    const fe a_coef = {{486662, 0, 0, 0, 0, 0, 0, 0}};
    for (uint32_t it = 0; it < iters; it++) {
        fe a = fe_one();
#pragma unroll 1
        for (int i = 0; i <= BATCH; i++) {
            acc[i] = a;
            a = fe_mul(a, fe_sub(entry(table, i, 0), cu));
        }
        fe inv = block_invert(a);
        fe su = entry(table, BATCH, 0);
        fe inv_s = fe_mul(inv, acc[BATCH]);
        inv = fe_mul(inv, fe_sub(su, cu));
        fe a_cu = fe_add(a_coef, cu);
        check(m, cu, tid, BATCH, it);
#pragma unroll 1
        for (int i = BATCH - 1; i >= 0; i--) {
            fe ru = entry(table, i, 0), rv = entry(table, i, 1);
            fe di = fe_mul(inv, acc[i]);
            inv = fe_mul(inv, fe_sub(ru, cu));
            fe lp = fe_mul(fe_sub(rv, cv), di), lm = fe_mul(fe_add(rv, cv), di);
            if (F != EXACT) {
                uint64_t base = lo64(a_cu) + lo64(ru);
                if (maybe_match<F>(m, lp, base))
                    check(m, fe_sub(fe_sqr(lp), fe_add(a_cu, ru)), tid, BATCH + 1 + i, it);
                if (maybe_match<F>(m, lm, base))
                    check(m, fe_sub(fe_sqr(lm), fe_add(a_cu, ru)), tid, BATCH - 1 - i, it);
            } else {
                fe base = fe_add(a_cu, ru);
                check(m, fe_sub(fe_sqr(lp), base), tid, BATCH + 1 + i, it);
                check(m, fe_sub(fe_sqr(lm), base), tid, BATCH - 1 - i, it);
            }
        }
        fe lambda = fe_mul(fe_sub(entry(table, BATCH, 1), cv), inv_s);
        fe nu = fe_sub(fe_sub(fe_sqr(lambda), a_cu), su);
        cv = fe_sub(fe_mul(lambda, fe_sub(cu, nu)), cv);
        cu = nu;
    }
    store(state, 0, tid, cu);
    store(state, 1, tid, cv);
}

__device__ __forceinline__ Matcher matcher(const uint64_t *masks, const uint32_t *starts, const uint64_t *values,
                                           uint32_t groups, const uint64_t *chars, uint32_t *hits,
                                           uint32_t max_hits) {
    Matcher m = {masks, starts, values, groups, {}, 0, hits, max_hits, 0, 0};
    for (int i = 0; i < 6; i++) m.chars[i] = chars[i];
    m.chars3_wide = m.chars[3] << 1 | m.chars[3] | m.chars[3] >> 1;
    return m;
}

extern "C" __global__ void __launch_bounds__(BLOCK, BLOCKS_PER_SM)
    walk(uint32_t *state, const uint32_t *__restrict__ table, const uint64_t *masks, const uint32_t *starts,
         const uint64_t *values, uint32_t groups, const uint64_t *chars, uint32_t *hits, uint32_t max_hits,
         uint32_t iters) {
    walk_body<EXACT>(state, table, matcher(masks, starts, values, groups, chars, hits, max_hits), iters);
}

extern "C" __global__ void __launch_bounds__(BLOCK, BLOCKS_PER_SM)
    walk_fast(uint32_t *state, const uint32_t *__restrict__ table, const uint64_t *masks, const uint32_t *starts,
              const uint64_t *values, uint32_t groups, const uint64_t *chars, uint32_t *hits, uint32_t max_hits,
              uint32_t iters) {
    walk_body<BITMAP>(state, table, matcher(masks, starts, values, groups, chars, hits, max_hits), iters);
}

extern "C" __global__ void __launch_bounds__(BLOCK, BLOCKS_PER_SM)
    walk_prefix(uint32_t *state, const uint32_t *__restrict__ table, const uint64_t *masks, const uint32_t *starts,
                const uint64_t *values, uint32_t groups, const uint64_t *chars, uint32_t *hits, uint32_t max_hits,
                uint32_t iters) {
    Matcher m = matcher(masks, starts, values, groups, chars, hits, max_hits);
    // Use up to four complete low bytes fixed by this prefix.
    uint32_t bytes = __popcll(masks[0]) / 8;
    m.prefix_mask = bytes >= 4 ? ~0u : (1u << (8 * bytes)) - 1;
    uint32_t target = __byte_perm((uint32_t)(values[0] >> 32), 0, 0x0123);
    // target - estimate is in [-95, 2090] modulo the known bytes.
    m.prefix_limit = target + 95u;
    walk_body<SINGLE_PREFIX>(state, table, m, iters);
}
