#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <cpuid.h>
static std::atomic<long> times{0};
static LONG CALLBACK touched(EXCEPTION_POINTERS* e) {
    const EXCEPTION_RECORD& r = *e->ExceptionRecord;
    if (r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    void* const p = reinterpret_cast<void*>(r.ExceptionInformation[1] / 4096 * 4096);
    MEMORY_BASIC_INFORMATION m;
    if (!VirtualQuery(p, &m, sizeof m) || m.State == MEM_FREE) return EXCEPTION_CONTINUE_SEARCH;
    times++;
    volatile float x = 3, y = 7; // the handler uses the registers, too
    for (int i = 0; i < 100; i++) x = x * y / (y + float(i));
    return VirtualAlloc(p, 4096, MEM_COMMIT, PAGE_READWRITE) ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}
__attribute__((target("avx512f,avx512bw"))) static void wide(const char* in, char* out, char* page) {
    asm volatile(
"vmovdqu64 0(%[in]), %%zmm0\n"
"vmovdqu64 64(%[in]), %%zmm1\n"
"vmovdqu64 128(%[in]), %%zmm2\n"
"vmovdqu64 192(%[in]), %%zmm3\n"
"vmovdqu64 256(%[in]), %%zmm4\n"
"vmovdqu64 320(%[in]), %%zmm5\n"
"vmovdqu64 384(%[in]), %%zmm6\n"
"vmovdqu64 448(%[in]), %%zmm7\n"
"vmovdqu64 512(%[in]), %%zmm8\n"
"vmovdqu64 576(%[in]), %%zmm9\n"
"vmovdqu64 640(%[in]), %%zmm10\n"
"vmovdqu64 704(%[in]), %%zmm11\n"
"vmovdqu64 768(%[in]), %%zmm12\n"
"vmovdqu64 832(%[in]), %%zmm13\n"
"vmovdqu64 896(%[in]), %%zmm14\n"
"vmovdqu64 960(%[in]), %%zmm15\n"
"vmovdqu64 1024(%[in]), %%zmm16\n"
"vmovdqu64 1088(%[in]), %%zmm17\n"
"vmovdqu64 1152(%[in]), %%zmm18\n"
"vmovdqu64 1216(%[in]), %%zmm19\n"
"vmovdqu64 1280(%[in]), %%zmm20\n"
"vmovdqu64 1344(%[in]), %%zmm21\n"
"vmovdqu64 1408(%[in]), %%zmm22\n"
"vmovdqu64 1472(%[in]), %%zmm23\n"
"vmovdqu64 1536(%[in]), %%zmm24\n"
"vmovdqu64 1600(%[in]), %%zmm25\n"
"vmovdqu64 1664(%[in]), %%zmm26\n"
"vmovdqu64 1728(%[in]), %%zmm27\n"
"vmovdqu64 1792(%[in]), %%zmm28\n"
"vmovdqu64 1856(%[in]), %%zmm29\n"
"vmovdqu64 1920(%[in]), %%zmm30\n"
"vmovdqu64 1984(%[in]), %%zmm31\n"
"kmovq 2048(%[in]), %%k0\n"
"kmovq 2056(%[in]), %%k1\n"
"kmovq 2064(%[in]), %%k2\n"
"kmovq 2072(%[in]), %%k3\n"
"kmovq 2080(%[in]), %%k4\n"
"kmovq 2088(%[in]), %%k5\n"
"kmovq 2096(%[in]), %%k6\n"
"kmovq 2104(%[in]), %%k7\n"
"movb $1, (%[page])\n"
"vmovdqu64 %%zmm0, 0(%[out])\n"
"vmovdqu64 %%zmm1, 64(%[out])\n"
"vmovdqu64 %%zmm2, 128(%[out])\n"
"vmovdqu64 %%zmm3, 192(%[out])\n"
"vmovdqu64 %%zmm4, 256(%[out])\n"
"vmovdqu64 %%zmm5, 320(%[out])\n"
"vmovdqu64 %%zmm6, 384(%[out])\n"
"vmovdqu64 %%zmm7, 448(%[out])\n"
"vmovdqu64 %%zmm8, 512(%[out])\n"
"vmovdqu64 %%zmm9, 576(%[out])\n"
"vmovdqu64 %%zmm10, 640(%[out])\n"
"vmovdqu64 %%zmm11, 704(%[out])\n"
"vmovdqu64 %%zmm12, 768(%[out])\n"
"vmovdqu64 %%zmm13, 832(%[out])\n"
"vmovdqu64 %%zmm14, 896(%[out])\n"
"vmovdqu64 %%zmm15, 960(%[out])\n"
"vmovdqu64 %%zmm16, 1024(%[out])\n"
"vmovdqu64 %%zmm17, 1088(%[out])\n"
"vmovdqu64 %%zmm18, 1152(%[out])\n"
"vmovdqu64 %%zmm19, 1216(%[out])\n"
"vmovdqu64 %%zmm20, 1280(%[out])\n"
"vmovdqu64 %%zmm21, 1344(%[out])\n"
"vmovdqu64 %%zmm22, 1408(%[out])\n"
"vmovdqu64 %%zmm23, 1472(%[out])\n"
"vmovdqu64 %%zmm24, 1536(%[out])\n"
"vmovdqu64 %%zmm25, 1600(%[out])\n"
"vmovdqu64 %%zmm26, 1664(%[out])\n"
"vmovdqu64 %%zmm27, 1728(%[out])\n"
"vmovdqu64 %%zmm28, 1792(%[out])\n"
"vmovdqu64 %%zmm29, 1856(%[out])\n"
"vmovdqu64 %%zmm30, 1920(%[out])\n"
"vmovdqu64 %%zmm31, 1984(%[out])\n"
"kmovq %%k0, 2048(%[out])\n"
"kmovq %%k1, 2056(%[out])\n"
"kmovq %%k2, 2064(%[out])\n"
"kmovq %%k3, 2072(%[out])\n"
"kmovq %%k4, 2080(%[out])\n"
"kmovq %%k5, 2088(%[out])\n"
"kmovq %%k6, 2096(%[out])\n"
"kmovq %%k7, 2104(%[out])\n"
: : [in] "r"(in), [out] "r"(out), [page] "r"(page) : "memory", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "k1", "k2", "k3", "k4", "k5", "k6", "k7");
}
__attribute__((target("avx2"))) static void half(const char* in, char* out, char* page) {
    asm volatile(
"vmovdqu 0(%[in]), %%ymm0\n"
"vmovdqu 32(%[in]), %%ymm1\n"
"vmovdqu 64(%[in]), %%ymm2\n"
"vmovdqu 96(%[in]), %%ymm3\n"
"vmovdqu 128(%[in]), %%ymm4\n"
"vmovdqu 160(%[in]), %%ymm5\n"
"vmovdqu 192(%[in]), %%ymm6\n"
"vmovdqu 224(%[in]), %%ymm7\n"
"vmovdqu 256(%[in]), %%ymm8\n"
"vmovdqu 288(%[in]), %%ymm9\n"
"vmovdqu 320(%[in]), %%ymm10\n"
"vmovdqu 352(%[in]), %%ymm11\n"
"vmovdqu 384(%[in]), %%ymm12\n"
"vmovdqu 416(%[in]), %%ymm13\n"
"vmovdqu 448(%[in]), %%ymm14\n"
"vmovdqu 480(%[in]), %%ymm15\n"
"movb $1, (%[page])\n"
"vmovdqu %%ymm0, 0(%[out])\n"
"vmovdqu %%ymm1, 32(%[out])\n"
"vmovdqu %%ymm2, 64(%[out])\n"
"vmovdqu %%ymm3, 96(%[out])\n"
"vmovdqu %%ymm4, 128(%[out])\n"
"vmovdqu %%ymm5, 160(%[out])\n"
"vmovdqu %%ymm6, 192(%[out])\n"
"vmovdqu %%ymm7, 224(%[out])\n"
"vmovdqu %%ymm8, 256(%[out])\n"
"vmovdqu %%ymm9, 288(%[out])\n"
"vmovdqu %%ymm10, 320(%[out])\n"
"vmovdqu %%ymm11, 352(%[out])\n"
"vmovdqu %%ymm12, 384(%[out])\n"
"vmovdqu %%ymm13, 416(%[out])\n"
"vmovdqu %%ymm14, 448(%[out])\n"
"vmovdqu %%ymm15, 480(%[out])\n"
: : [in] "r"(in), [out] "r"(out), [page] "r"(page) : "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15");
}
int main() {
    char name[49] = {};
    for (unsigned i = 0; i < 3; i++) __get_cpuid(0x80000002 + i, reinterpret_cast<unsigned*>(name + 16 * i), reinterpret_cast<unsigned*>(name + 16 * i + 4), reinterpret_cast<unsigned*>(name + 16 * i + 8), reinterpret_cast<unsigned*>(name + 16 * i + 12));
    const bool big = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    std::printf("%s, avx512 %d\n", name, big);
    AddVectoredExceptionHandler(1, touched);
    std::atomic<long> bad{0}, all{0};
    std::vector<std::thread> crew;
    for (int t = 0; t < 8; t++)
        crew.emplace_back([&, t] {
            std::mt19937_64 r(t);
            const size_t PAGES = 2000;
            for (int round = 0; round < 40; round++) {
                char* const p = static_cast<char*>(VirtualAlloc(nullptr, PAGES * 4096, MEM_RESERVE, PAGE_READONLY));
                for (size_t i = 0; i < PAGES; i++) {
                    alignas(64) uint64_t in[264], out[264] = {};
                    for (uint64_t& x : in) x = r();
                    const bool w = big && i % 2;
                    (w ? wide : half)(reinterpret_cast<const char*>(in), reinterpret_cast<char*>(out), p + i * 4096);
                    const size_t n = w ? 2048 + 64 : 512;
                    all++;
                    if (std::memcmp(in, out, n)) {
                        if (bad++ < 5) {
                            size_t k = 0;
                            while (in[k] == out[k]) k++;
                            std::printf("%s registers: 8 bytes number %zu of %zu differ: %016llx became %016llx\n", w ? "wide" : "half", k, n / 8, (unsigned long long)in[k], (unsigned long long)out[k]);
                        }
                    }
                }
                VirtualFree(p, 0, MEM_RELEASE);
            }
        });
    for (std::thread& t : crew) t.join();
    std::printf("%ld touches, %ld exceptions, %ld with damaged registers\n", all.load(), times.load(), bad.load());
    return bad ? 1 : 0;
}
