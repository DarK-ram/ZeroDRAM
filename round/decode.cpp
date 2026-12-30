// c++ -O3 -std=c++20 -shared -fPIC [-fopenmp] decode.cpp -o decode.so
#include "decode.h"
#include <cstring>

template <int Q, class F> static void kinds(const uint16_t* count, const uint8_t*& group, const uint8_t*& p, F&& f) {
    for (int i = 0; i < count[Q]; i++, p += 16 * (grid::BITS[Q] - 1)) {
        uint32_t v[48];
        std::memcpy(v, p, size_t(16 * (grid::BITS[Q] - 1)));
        const int g = *group++;
        grid::block<Q>(v, [&](int i, int c, int n) { f(4 * g + i, c, n); });
    }
    if constexpr (Q < 15) kinds<Q + 1>(count, group, p, f);
}

// The integers of a matrix [k][32 panels] whose panels start at base + 16*at[p].
extern "C" void weights(const uint8_t* base, const uint32_t* at, int panels, int k, int16_t* out) {
    std::memset(out, 0, size_t(k) * size_t(panels) * 64);
#pragma omp parallel for schedule(dynamic, 1)
    for (int n = 0; n < panels; n++) {
        const uint8_t* p = base + size_t(at[n]) * 16;
        for (int first = 0; first < k; first += 1024) {
            uint16_t count[16];
            std::memcpy(count, p, 32);
            int all = 0;
            for (int i = 0; i < 16; i++) all += count[i];
            const uint8_t *group = p + 32, *data = group + (all + 15) / 16 * 16;
            kinds<0>(count, group, data, [&](int row, int c, int v) { out[(size_t(first + row) * size_t(panels) + size_t(n)) * 32 + size_t(c)] = int16_t(v); });
            p = data;
        }
    }
}
