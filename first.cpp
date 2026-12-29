// Do the wide registers survive when memory is handed out at its first touch? With a handler that uses AVX, as that of the engine does, and
// with one that does not.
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
static std::atomic<long> times{0}, flags{0}, without{0}, noavx{0};
static std::atomic<uint64_t> masks{0};
static std::atomic<int> way{0};
__attribute__((target("avx2"), noinline)) static void clobber() {
    asm volatile("vpxor %%ymm0, %%ymm0, %%ymm0\n vpxor %%ymm3, %%ymm3, %%ymm3\n vzeroupper" : : : "ymm0", "ymm3");
}
static LONG CALLBACK touched(EXCEPTION_POINTERS* e) {
    const EXCEPTION_RECORD& r = *e->ExceptionRecord;
    if (r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    void* const p = reinterpret_cast<void*>(r.ExceptionInformation[1] / 4096 * 4096);
    MEMORY_BASIC_INFORMATION m;
    if (!VirtualQuery(p, &m, sizeof m) || m.State == MEM_FREE) return EXCEPTION_CONTINUE_SEARCH;
    times++;
    flags = long(e->ContextRecord->ContextFlags);
    if ((e->ContextRecord->ContextFlags & CONTEXT_XSTATE) != CONTEXT_XSTATE) without++;
    DWORD64 mask = 0;
    if (GetXStateFeaturesMask(e->ContextRecord, &mask)) masks = mask;
    if (!(mask & 4)) noavx++;
    if (way) clobber();
    return VirtualAlloc(p, 4096, MEM_COMMIT, PAGE_READWRITE) ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}
#define Y(i) "vmovdqu " #i "*32(%[in]), %%ymm" #i "\n"
#define y(i) "vmovdqu %%ymm" #i ", " #i "*32(%[out])\n"
#define ALL(f) f(0) f(1) f(2) f(3) f(4) f(5) f(6) f(7) f(8) f(9) f(10) f(11) f(12) f(13) f(14) f(15)
__attribute__((target("avx2"), noinline)) static void half(const char* in, char* out, char* page) {
    asm volatile(ALL(Y) "movb $1, (%[page])\n" ALL(y) "vzeroupper\n" : : [in] "r"(in), [out] "r"(out), [page] "r"(page) : "memory",
        "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
}
#define Z(i) "vmovdqu64 " #i "*64(%[in]), %%zmm" #i "\n"
#define z(i) "vmovdqu64 %%zmm" #i ", " #i "*64(%[out])\n"
#define MORE(f) f(16) f(17) f(18) f(19) f(20) f(21) f(22) f(23) f(24) f(25) f(26) f(27) f(28) f(29) f(30) f(31)
#define K(i) "kmovq 2048+8*" #i "(%[in]), %%k" #i "\n"
#define k(i) "kmovq %%k" #i ", 2048+8*" #i "(%[out])\n"
#define EIGHT(f) f(0) f(1) f(2) f(3) f(4) f(5) f(6) f(7)
__attribute__((target("avx512f,avx512bw"), noinline)) static void wide(const char* in, char* out, char* page) {
    asm volatile(ALL(Z) MORE(Z) EIGHT(K) "movb $1, (%[page])\n" ALL(z) MORE(z) EIGHT(k) "vzeroupper\n" : : [in] "r"(in), [out] "r"(out), [page] "r"(page) : "memory",
        "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
        "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31",
        "k1", "k2", "k3", "k4", "k5", "k6", "k7");
}
static uint64_t xget(uint32_t c) {
    uint32_t a, d;
    asm volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(c));
    return uint64_t(d) << 32 | a;
}
int main() {
    char name[49] = {};
    for (unsigned i = 0; i < 3; i++) __get_cpuid(0x80000002 + i, reinterpret_cast<unsigned*>(name + 16 * i), reinterpret_cast<unsigned*>(name + 16 * i + 4), reinterpret_cast<unsigned*>(name + 16 * i + 8), reinterpret_cast<unsigned*>(name + 16 * i + 12));
    unsigned a, b, c, d, a1, b1, c1, d1;
    __cpuid_count(0xd, 0, a, b, c, d);
    __cpuid_count(0xd, 1, a1, b1, c1, d1);
    const bool big = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    std::printf("%s, avx512 %d, xcr0 %llx, xsave sizes %u %u, features %x size %u supervisor %x, enabled %llx\n", name, big, (unsigned long long)xget(0), b, c, a1, b1, c1,
                (unsigned long long)GetEnabledXStateFeatures());
    AddVectoredExceptionHandler(1, touched);
    long worst = 0;
    for (int w = 0; w < 2; w++) {
        way = w;
        for (int what = 0; what < (big ? 2 : 1); what++) {
            times = without = noavx = 0;
            std::atomic<long> bad{0}, upper{0}, all{0};
            std::vector<std::thread> crew;
            for (int t = 0; t < 8; t++)
                crew.emplace_back([&, t] {
                    std::mt19937_64 r(t);
                    const size_t PAGES = 2000;
                    for (int round = 0; round < 10; round++) {
                        char* const p = static_cast<char*>(VirtualAlloc(nullptr, PAGES * 4096, MEM_RESERVE, PAGE_READONLY));
                        for (size_t i = 0; i < PAGES; i++) {
                            alignas(64) uint64_t in[264], out[264] = {};
                            for (uint64_t& x : in) x = r();
                            (what ? wide : half)(reinterpret_cast<const char*>(in), reinterpret_cast<char*>(out), p + i * 4096);
                            const size_t n = what ? 264 : 64;
                            all++;
                            if (std::memcmp(in, out, n * 8)) {
                                bool low = false;
                                for (size_t j = 0; j < n; j++) low |= in[j] != out[j] && j % (what ? 8 : 4) < 2;
                                upper += !low;
                                if (bad++ < 2) {
                                    std::string s;
                                    for (size_t j = 0; j < n; j++) s += in[j] == out[j] ? '.' : out[j] ? 'x' : '0';
                                    std::printf("  %s\n", s.c_str());
                                }
                            }
                        }
                        VirtualFree(p, 0, MEM_RELEASE);
                    }
                });
            for (std::thread& t : crew) t.join();
            std::printf("%s registers, handler %s: %ld touches, %ld exceptions, flags %lx, %ld without extended state, %ld without AVX in it, mask %llx, %ld damaged, %ld only in upper parts\n", what ? "wide" : "half",
                        w ? "with AVX" : "without", all.load(), times.load(), flags.load(), without.load(), noavx.load(), (unsigned long long)masks.load(), bad.load(), upper.load());
            worst += bad;
        }
    }
    return 0;
}
