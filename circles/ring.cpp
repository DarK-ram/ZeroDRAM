// The rule of the engine that notices circles (Scheduler::circles), for many finished texts at once.
#include <cstdint>
#include <unordered_map>
#include <vector>

// After how many of its tokens would the rule have ended this text? -1: never.
static long first(const int32_t* t, long n, int least, int share) {
    constexpr int GROUP = 12;
    const long m = n - GROUP + 1;
    if (n < least || m < 1) return -1;
    std::vector<int32_t> before(static_cast<size_t>(m));
    std::unordered_map<uint64_t, int32_t> last;
    last.reserve(static_cast<size_t>(m) * 2);
    for (long p = 0; p < m; p++) {
        uint64_t h = 0;
        for (int i = 0; i < GROUP; i++) h = (h ^ (h >> 29) ^ uint64_t(t[p + i])) * 0x9E3779B97F4A7C15ull;
        auto [at, fresh] = last.try_emplace(h, int32_t(p));
        before[size_t(p)] = fresh ? -1 : at->second;
        at->second = int32_t(p);
    }
    long best = -1;
    for (int k = 0; k < 9; k++) {
        const int wide = (k & 1 ? least * 181 / 128 : least) << (k / 2);
        if (wide > n) break;
        for (long count = (wide + wide / 8 - 1) / (wide / 8) * (wide / 8); count <= n && (best < 0 || count < best); count += wide / 8) {
            const long from = count - wide;
            long different = 0;
            for (long p = from; p <= count - GROUP; p++) different += before[size_t(p)] < from;
            if (different * share <= wide) best = count;
        }
    }
    return best;
}

extern "C" void rings(const int32_t* t, const int64_t* from, const int64_t* to, long rows, int least, int share, int32_t* out) {
#pragma omp parallel for schedule(dynamic, 64)
    for (long r = 0; r < rows; r++) out[r] = int32_t(first(t + from[r], to[r] - from[r], least, share));
}
