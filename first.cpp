// Which registers survive when memory is handed out at its first touch? The state of a processor consists of parts: x (the low halves of 0-15), y (their
// upper halves), z (the upper 256 bits of 0-15), h (16-31) and k (masks). A part whose numbers are all zero need not be saved. Every combination of parts
// that are zero, with a handler that leaves something in all registers, and one that repairs the state that the system goes on with.
#include <windows.h>
#include <atomic>
#include <cpuid.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <random>
#include <string>
#include <thread>
#include <vector>
static std::atomic<uint64_t> least{~0ull}, sum{0};
static std::atomic<int> way{0};
static std::atomic<long> times{0};
#define ALL(f) f(0) f(1) f(2) f(3) f(4) f(5) f(6) f(7) f(8) f(9) f(10) f(11) f(12) f(13) f(14) f(15)
#define MORE(f) f(16) f(17) f(18) f(19) f(20) f(21) f(22) f(23) f(24) f(25) f(26) f(27) f(28) f(29) f(30) f(31)
#define EIGHT(f) f(0) f(1) f(2) f(3) f(4) f(5) f(6) f(7)
#define CLOBBER "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", \
        "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", \
        "k1", "k2", "k3", "k4", "k5", "k6", "k7"
#define ONES(i) "vpternlogd $255, %%zmm" #i ", %%zmm" #i ", %%zmm" #i "\n"
#define KONES(i) "kxnorq %%k" #i ", %%k" #i ", %%k" #i "\n"
__attribute__((target("avx512f,avx512bw"), noinline)) static void dirty() { asm volatile(ALL(ONES) MORE(ONES) EIGHT(KONES) : : : CLOBBER); }
static LONG CALLBACK touched(EXCEPTION_POINTERS* e) {
    const EXCEPTION_RECORD& r = *e->ExceptionRecord;
    if (r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    void* const p = reinterpret_cast<void*>(r.ExceptionInformation[1] / 4096 * 4096);
    MEMORY_BASIC_INFORMATION m;
    if (!VirtualQuery(p, &m, sizeof m) || m.State == MEM_FREE) return EXCEPTION_CONTINUE_SEARCH;
    times++;
    DWORD64 mask = 0;
    GetXStateFeaturesMask(e->ContextRecord, &mask);
    least &= mask;
    sum |= mask;
    if (way == 2) { // the parts that are zero are written down, too
        const DWORD64 all = GetEnabledXStateFeatures() & 0xe4;
        if ((mask & all) != all && SetXStateFeaturesMask(e->ContextRecord, mask | all))
            for (int i : {2, 5, 6, 7})
                if (DWORD n = 0; !(mask >> i & 1))
                    if (void* const at = LocateXStateFeature(e->ContextRecord, DWORD(i), &n)) std::memset(at, 0, n);
    }
    const bool good = VirtualAlloc(p, 4096, MEM_COMMIT, PAGE_READWRITE);
    if (way) dirty();
    return good ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}
#define Z(i) "vmovdqu64 " #i "*64(%[in]), %%zmm" #i "\n"
#define Y(i) "vmovdqu " #i "*64(%[in]), %%ymm" #i "\n"
#define X(i) "vmovdqu " #i "*64(%[in]), %%xmm" #i "\n"
#define z(i) "vmovdqu64 %%zmm" #i ", " #i "*64(%[out])\n"
#define K(i) "kmovq 2048+8*" #i "(%[in]), %%k" #i "\n"
#define k(i) "kmovq %%k" #i ", 2048+8*" #i "(%[out])\n"
#define TOUCH "movb $1, (%[page])\n" ALL(z) MORE(z) EIGHT(k) "vzeroupper\n" : : [in] "r"(in), [out] "r"(out), [page] "r"(page) : "memory", CLOBBER
#define T __attribute__((target("avx512f,avx512bw"), noinline)) static void
// A part that is not loaded stays as vzeroall and the start of the thread left it.
T z_h_k(const char* in, char* out, char* page) { asm volatile("vzeroall\n" ALL(Z) MORE(Z) EIGHT(K) TOUCH); }
T z_h(const char* in, char* out, char* page) { asm volatile("vzeroall\n" ALL(Z) MORE(Z) TOUCH); }
T z_k(const char* in, char* out, char* page) { asm volatile("vzeroall\n" ALL(Z) EIGHT(K) TOUCH); }
T z_(const char* in, char* out, char* page) { asm volatile("vzeroall\n" ALL(Z) TOUCH); }
T y_(const char* in, char* out, char* page) { asm volatile("vzeroall\n" ALL(Y) TOUCH); }
T y_k(const char* in, char* out, char* page) { asm volatile("vzeroall\n" ALL(Y) EIGHT(K) TOUCH); }
T x_(const char* in, char* out, char* page) { asm volatile("vzeroall\n" ALL(X) TOUCH); }
T n_(const char* in, char* out, char* page) { asm volatile("vzeroall\n" TOUCH); }
T n_h(const char* in, char* out, char* page) { asm volatile("vzeroall\n" MORE(Z) TOUCH); }
static uint64_t xget(uint32_t c) {
    uint32_t a, d;
    asm volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(c));
    return uint64_t(d) << 32 | a;
}
struct Way {
    const char* name;
    void (*run)(const char*, char*, char*);
    int x, y, z, h, k; // loaded
};
int main() {
    char name[49] = {};
    for (unsigned i = 0; i < 3; i++) __get_cpuid(0x80000002 + i, reinterpret_cast<unsigned*>(name + 16 * i), reinterpret_cast<unsigned*>(name + 16 * i + 4), reinterpret_cast<unsigned*>(name + 16 * i + 8), reinterpret_cast<unsigned*>(name + 16 * i + 12));
    const bool big = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    std::printf("%s, avx512 %d, xcr0 %llx, enabled %llx\n", name, big, (unsigned long long)xget(0), (unsigned long long)GetEnabledXStateFeatures());
    if (!big) return 0;
    AddVectoredExceptionHandler(1, touched);
    const Way ways[] = {{"x y z h k", z_h_k, 1, 1, 1, 1, 1}, {"x y z h -", z_h, 1, 1, 1, 1, 0}, {"x y z - k", z_k, 1, 1, 1, 0, 1}, {"x y z - -", z_, 1, 1, 1, 0, 0}, {"x y - - k", y_k, 1, 1, 0, 0, 1},
                        {"x y - - -", y_, 1, 1, 0, 0, 0}, {"x - - - -", x_, 1, 0, 0, 0, 0}, {"- - - h -", n_h, 0, 0, 0, 1, 0}, {"- - - - -", n_, 0, 0, 0, 0, 0}};
    for (int w = 0; w < 3; w++) {
        way = w;
        for (const Way& f : ways) {
            least = ~0ull, sum = 0, times = 0;
            std::atomic<long> bad{0}, all{0}, part[5]{};
            std::vector<std::thread> crew;
            std::string shown;
            for (int t = 0; t < 4; t++)
                crew.emplace_back([&, t] {
                    std::mt19937_64 r(t);
                    const size_t PAGES = 1000;
                    char* const p = static_cast<char*>(VirtualAlloc(nullptr, PAGES * 4096, MEM_RESERVE, PAGE_READONLY));
                    for (size_t i = 0; i < PAGES; i++) {
                        alignas(64) uint64_t in[264], out[264] = {}, want[264] = {};
                        for (uint64_t& x : in) x = r();
                        for (size_t j = 0; j < 264; j++) {
                            const int which = j >= 256 ? 4 : j >= 128 ? 3 : j % 8 < 2 ? 0 : j % 8 < 4 ? 1 : 2;
                            if ((&f.x)[which]) want[j] = in[j];
                        }
                        f.run(reinterpret_cast<const char*>(in), reinterpret_cast<char*>(out), p + i * 4096);
                        all++;
                        bool wrong[5] = {};
                        for (size_t j = 0; j < 264; j++)
                            if (out[j] != want[j]) wrong[j >= 256 ? 4 : j >= 128 ? 3 : j % 8 < 2 ? 0 : j % 8 < 4 ? 1 : 2] = true;
                        bool any = false;
                        for (int j = 0; j < 5; j++) part[j] += wrong[j], any |= wrong[j];
                        bad += any;
                    }
                    VirtualFree(p, 0, MEM_RELEASE);
                });
            for (std::thread& t : crew) t.join();
            std::printf("handler %s, in use %s: %ld touches, %ld exceptions, saved %llx..%llx, %ld damaged: x %ld y %ld z %ld h %ld k %ld\n", w == 0 ? "plain" : w == 1 ? "that leaves ones" : "that repairs", f.name, all.load(),
                        times.load(), (unsigned long long)least.load(), (unsigned long long)sum.load(), bad.load(), part[0].load(), part[1].load(), part[2].load(), part[3].load(), part[4].load());
        }
    }
    return 0;
}
