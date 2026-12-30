// nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC unfold.cu -o unfold.so: the integers of many sections of blocks (src/grid.hpp) as half precision, times a factor of every column
#include "decode.h"
#include <cuda_fp16.h>

struct Section { long long at, out; int wide, factor; }; // where it is, where its first number goes to, columns of that matrix, its first factor

template <int Q> __device__ __forceinline__ void kinds(int i, const uint16_t* count, const uint8_t* data, int group, half* out, int wide, const float* factor) {
    const int n = count[Q], size = 4 * (grid::BITS[Q] - 1);
    if (i < n) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(data) + size_t(i) * size;
        uint32_t v[4 * (grid::BITS[Q] - 1)];
        for (int k = 0; k < size; k++) v[k] = p[k];
        out += size_t(4 * group) * wide;
        grid::block<Q>(v, [&](int row, int c, int x) { out[size_t(row) * wide + c] = __float2half(float(x) * factor[c]); });
    } else if constexpr (Q < 15) kinds<Q + 1>(i - n, count, data + size_t(n) * 4 * size, group, out, wide, factor);
}

// One block of threads for a section, one thread for each of its at most 256 blocks.
__global__ void work(const uint8_t* base, const Section* list, half* out, const float* factor) {
    const Section s = list[blockIdx.x];
    const uint8_t* p = base + s.at;
    uint16_t count[16];
    int all = 0;
    for (int i = 0; i < 16; i++) all += count[i] = reinterpret_cast<const uint16_t*>(p)[i];
    const int i = threadIdx.x;
    if (i < all) kinds<0>(i, count, p + 32 + (all + 15) / 16 * 16, p[32 + i], out + s.out, s.wide, factor + s.factor);
}

extern "C" int section_size() { return sizeof(Section); }
extern "C" int unfold(int device, const uint8_t* base, const Section* list, int count, void* out, const float* factor, void* stream) {
    cudaSetDevice(device);
    for (int a = 0; a < count; a += 65535) work<<<count - a < 65535 ? count - a : 65535, 256, 0, cudaStream_t(stream)>>>(base, list + a, static_cast<half*>(out), factor);
    return int(cudaGetLastError());
}
