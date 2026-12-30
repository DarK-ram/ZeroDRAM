// How fast the products with GGUF blocks are: a few kinds, with weights that lie in the cache and in the memory.
#include "foreign.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <cmath>
namespace zd {
#include "feed.inc"
}
using Clock = std::chrono::steady_clock;
template <class T> void one(const char* name, bool time) {
    using namespace zd;
    using foreign::GROUP;
    std::mt19937 rng(1);
    uint64_t all = 1469598103934665603u;
    const auto strip = [](size_t k) { return k / size_t(T::COUNT) * size_t(T::BYTES); };
    const auto fill = [&](uint8_t* p, size_t n, bool small) {
        for (size_t i = 0; i < n; i++) p[i] = uint8_t(rng());
        for (size_t i = 0; i < n; i += size_t(T::BYTES)) {
            const auto half = [&](size_t at) { const float h = float(rng() % 1000 + 1) * 1e-4f; const auto f = float16_t(h); std::memcpy(p + at, &f, 2); };
            if (T::BYTES == 17) p[i] = uint8_t(small && rng() % 5 == 0 ? rng() % 4 : 118 + rng() % 8); // products with the smallest numbers take a hundred times as long, and hardly any file has them
            else if (T::BYTES < 40 || T::BYTES == 144) half(i), half(i + (T::BYTES == 34 ? 0 : 2));
        }
    };
    for (size_t k : {size_t(256), size_t(2816), size_t(T::COUNT == 32 ? 2880 : 2560), size_t(T::COUNT == 32 ? 96 : 512)}) {
        std::vector<uint8_t> p(strip(k)), room(Fed::bytes(k) * 4 + 64);
        std::vector<float> x(4 * k);
        fill(p.data(), p.size(), true);
        for (auto& v : x) v = float(int(rng() % 2001) - 1000) * 1e-3f * float(1 + rng() % 5);
        Fed in[4];
        uint8_t* const r0 = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(room.data()) + 63) & ~uintptr_t(63));
        for (size_t r = 0; r < 4; r++) feed(x.data() + r * k, k, r0 + r * Fed::bytes(k)), in[r] = Fed(r0 + r * Fed::bytes(k), k);
        for (int rows : {1, 2, 3, 4}) {
            float y[4] = {};
            foreign::dot<T>(p.data(), k, in, rows, y);
            for (size_t i = 0; i < 16; i++) all = (all ^ reinterpret_cast<const uint8_t*>(y)[i]) * 1099511628211u;
        }
    }
    printf("%-6s %016llx", name, (unsigned long long)all);
    if (time) {
        const size_t k = T::COUNT == 32 ? 2880 : 2816, much = (size_t(160) << 20) / strip(k);
        std::vector<uint8_t> weights(strip(k) * much + 1024), room(Fed::bytes(k) * 4 + 64);
        fill(weights.data(), strip(k) * 64, false);
        for (size_t i = 64; i < much; i++) std::memcpy(weights.data() + i * strip(k), weights.data() + (i % 64) * strip(k), strip(k));
        std::vector<float> x(4 * k);
        for (auto& v : x) v = float(int(rng() % 2001) - 1000) * 1e-3f;
        Fed in[4];
        uint8_t* const r0 = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(room.data()) + 63) & ~uintptr_t(63));
        for (size_t r = 0; r < 4; r++) feed(x.data() + r * k, k, r0 + r * Fed::bytes(k)), in[r] = Fed(r0 + r * Fed::bytes(k), k);
        const auto run = [&](size_t from, size_t to, int rows) {
            float y[4], s = 0;
            for (size_t i = from; i < to; i++) foreign::dot<T>(weights.data() + i * strip(k), k, in, rows, y), s += y[0];
            return s;
        };
        volatile float sink = 0;
        for (int rows : {1, 2, 4}) {
            double best = 1e9;
            for (int t = 0; t < 40; t++) {
                const auto t0 = Clock::now();
                sink = sink + run(0, 64, rows);
                best = std::min(best, std::chrono::duration<double>(Clock::now() - t0).count());
            }
            printf(" %5.1f", double(k * 64) * rows / best * 1e-9);
        }
        for (int threads : {1, 2, 4}) {
            double best = 1e9;
            for (int t = 0; t < 5; t++) {
                const auto t0 = Clock::now();
                std::vector<std::thread> crew;
                for (int i = 0; i < threads; i++) crew.emplace_back([&, i] { sink = sink + run(much * size_t(i) / size_t(threads), much * size_t(i + 1) / size_t(threads), 1); });
                for (auto& c : crew) c.join();
                best = std::min(best, std::chrono::duration<double>(Clock::now() - t0).count());
            }
            printf(" | %d: %5.1f G/s %4.1f GB/s", threads, double(k * much) / best * 1e-9, double(strip(k) * much) / best * 1e-9);
        }
    }
    printf("\n");
}
int main(int argc, char**) {
    using namespace zd::foreign;
    one<Q80>("Q8_0", argc > 1), one<MXFP4>("MXFP4", argc > 1), one<Q4K>("Q4_K", argc > 1), one<Q40>("Q4_0", argc > 1), one<IQ4XS>("IQ4_XS", argc > 1);
}
