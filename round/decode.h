// The blocks of src/grid.hpp as numbers, one thread for a whole block: the same code for a processor and for a graphics card.
#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define BOTH __host__ __device__ __forceinline__
#else
#define BOTH inline
#endif

namespace grid {
constexpr int BITS[16] = {2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 6, 7, 9, 11, 13}, BY[16] = {2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 2, 2, 2};
constexpr uint32_t ONE = 0x01010101u;

// One word of every vector: L words to eight with L bits in every byte.
template <int L> BOTH void spread(const uint32_t* v, uint32_t* o) {
    constexpr uint32_t M = ((1u << L) - 1) * ONE;
    if constexpr (L == 1) {
        for (int j = 0; j < 8; j++) o[j] = v[0] >> j & M;
    } else if constexpr (L == 2) {
        for (int j = 0; j < 8; j++) o[j] = v[j & 1] >> (j & 6) & M;
    } else {
        for (int i = 0; i < L; i++) o[i] = v[i] & M;
        if constexpr (L == 3) {
            for (int i = 0; i < 3; i++) o[3 + i] = v[i] >> 3 & M;
            o[6] = (v[0] >> 5 & 6 * ONE) | (v[2] >> 7 & ONE);
            o[7] = (v[1] >> 5 & 6 * ONE) | (v[2] >> 6 & ONE);
        } else if constexpr (L == 4) {
            for (int i = 0; i < 4; i++) o[4 + i] = v[i] >> 4 & M;
        } else if constexpr (L == 5) {
            o[5] = (v[0] >> 3 & 28 * ONE) | (v[1] >> 6 & 3 * ONE);
            o[6] = (v[2] >> 3 & 28 * ONE) | (v[3] >> 6 & 3 * ONE);
            o[7] = (v[4] >> 3 & 28 * ONE) | (v[1] >> 4 & 2 * ONE) | (v[3] >> 5 & ONE);
        } else if constexpr (L == 6) {
            for (int k = 0; k < 2; k++) o[6 + k] = (v[3 * k] >> 2 & 48 * ONE) | (v[3 * k + 1] >> 4 & 12 * ONE) | (v[3 * k + 2] >> 6 & 3 * ONE);
        } else
            o[7] = (v[0] >> 1 & 64 * ONE) | (v[1] >> 2 & 32 * ONE) | (v[2] >> 3 & 16 * ONE) | (v[3] >> 4 & 8 * ONE) | (v[4] >> 5 & 4 * ONE) |
                   (v[5] >> 6 & 2 * ONE) | (v[6] >> 7 & ONE);
    }
}

// f(input 0..3, column 0..31, number) for a block of kind Q.
template <int Q, class F> BOTH void block(const uint32_t* p, F&& f) {
    constexpr int B = BITS[Q], K = BY[Q], L = B > 8 ? 6 : B - 1;
    uint32_t a[32], h[32]; // in the order of the chain: columns 0 4 .. 28 1 5 .. 31
    for (int w = 0; w < 4; w++) {
        uint32_t v[L];
        for (int i = 0; i < L; i++) v[i] = p[4 * i + w];
        spread<L>(v, a + 8 * w);
        if constexpr (B > 8) {
            uint32_t more[B - 7];
            for (int i = 0; i < B - 7; i++) more[i] = p[4 * (L + i) + w];
            spread<B - 7>(more, h + 8 * w);
        }
    }
    for (int c = 0; c < 32; c++) {
        const uint32_t x = a[c], q = a[(c + 31) & 31] ^ a[(c + 2) & 31] ^ a[(c + 3) & 31],
                       y = B == 2 ? x | (q ^ ONE) << 1 : (x & ONE) | (q & ONE) << 1 | (x & ~ONE) << 1;
        for (int i = 0; i < 4; i++) {
            int n = int((B == 2 ? y & 3 * ONE : y) >> 8 * i & 255);
            if constexpr (B > 8) n += int(h[c] >> 8 * i & 255) << 7;
            f(i, 4 * (c & 7) + (c >> 3), K * (2 * n - (1 << B) + 1));
        }
    }
}
} // namespace grid
