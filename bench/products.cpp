// The numbers of every kind of blocks on this CPU: a digest that has to be the same on all, and with TIME how fast they are.
#include "strips.hpp"
#include "zerodram.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
int main(int argc, char**) {
    using namespace zd;
    using Clock = std::chrono::steady_clock;
    uint64_t all = 1469598103934665603u;
    const auto add = [&](const void* p, size_t n) { for (size_t i = 0; i < n; i++) all = (all ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211u; };
    std::mt19937 rng(1);
    for (int type : {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 23, 39}) {
        const Blocks* b = blocks(uint32_t(type));
        const uint64_t before = all;
        for (size_t k : {size_t(256), size_t(2816), size_t(b->count == 32 ? 2880 : 2560), size_t(32), size_t(64), size_t(96), size_t(128), size_t(160), size_t(192), size_t(224)})
            for (int fill = -1; fill < 6; fill++) {
                if (k % size_t(b->count)) continue;
                std::vector<uint8_t> strip(b->strip(k));
                for (auto& v : strip) v = fill < 0 ? uint8_t(rng()) : uint8_t((const int[]){0, 255, 128, 127, 0x77, 0x88}[fill]);
                const auto half = [&](size_t at) { const float h = float(rng() % 1000 + 1) * 1e-4f; const auto f = float16_t(h); std::memcpy(&strip[at], &f, 2); };
                for (size_t i = 0; i < strip.size(); i += size_t(b->bytes)) {
                    if (type == 39) strip[i] = uint8_t(118 + rng() % 8);
                    if (type == 2 || type == 3 || type == 6 || type == 7 || type == 8 || type == 20 || type == 23 || type == 12 || type == 13) half(i);
                    if (type == 3 || type == 7 || type == 12 || type == 13) half(i + 2);
                    if (type == 14) half(i + 208);
                    if (type == 11) half(i + 108);
                    if (type == 10) half(i + 80), half(i + 82);
                }
                std::vector<float> x(4 * k), out(k), y(4);
                for (size_t i = 0; i < x.size(); i++)
                    x[i] = fill < 0 ? float(int(rng() % 2001) - 1000) * 1e-3f * float(1 + rng() % 5)
                                    : (i / k == 0 ? 1.f : i / k == 1 ? -1.f : (rng() & 1 ? 1.f : -1.f)) * (i / k == 3 && i % 32 ? 16192.f / 16256 : 1.f);
                for (int rows : {0, -1, 1, 2, 3, 4}) {
                    const int64_t n = zd_strip(uint32_t(type), strip.data(), int64_t(k), rows ? x.data() : nullptr, rows, rows > 0 ? y.data() : out.data());
                    if (n < 0) printf("wrong %d\n", type);
                    rows > 0 ? add(y.data(), size_t(rows) * 4) : add(out.data(), k * 4);
                }
            }
        printf("%-7s %016llx", b->name, (unsigned long long)(all ^ before));
        if (argc > 1) {
            const size_t k = b->count == 32 ? 2880 : 2816, n = 64;
            std::vector<uint8_t> strips(b->strip(k) * n + 64, 0x35), room(Fed::bytes(k) * 4);
            std::vector<float> x(k, .5f);
            Fed in[4];
            for (size_t r = 0; r < 4; r++) feed(x.data(), k, room.data() + r * Fed::bytes(k)), in[r] = Fed(room.data() + r * Fed::bytes(k), k);
            for (int rows : {1, 4}) {
                float y[4], sum = 0;
                double best = 1e9;
                for (int t = 0; t < 30; t++) {
                    const auto t0 = Clock::now();
                    for (size_t i = 0; i < n; i++) b->dot(strips.data() + i * b->strip(k), k, in, rows, y), sum += y[0];
                    best = std::min(best, std::chrono::duration<double>(Clock::now() - t0).count());
                }
                printf("  %d: %6.1f G/s%s", rows, double(k * n) * rows / best * 1e-9, sum == 1 ? "!" : "");
            }
        }
        printf("\n");
    }
    printf("all %016llx\n", (unsigned long long)all);
}
