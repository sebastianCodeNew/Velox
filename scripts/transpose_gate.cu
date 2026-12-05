// Standalone gate for the float4 weight-layout transpose.
// Verifies that the CPU transpose + GPU read-back matches the original layout.
//
// Build: powershell -ExecutionPolicy Bypass -File scripts\build_transpose_gate.ps1
// Run:   scripts\transpose_gate.exe

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

// Q4_K block layout constants (must match velox_lfm3_layout.h)
static const int QBLOCK_WEIGHTS = 256;
static const int Q4K_WORDS_BYTES = 128;
static const int Q4K_PARAMS_BYTES = 20;

// CPU transpose: [row][block][128] -> [row][lane][block]
// hw[((r*bpr+b)*128) + g*32 + sub*8] -> hwt[((r*32+lane)*bpr + b)*8]
// where h = lane>>2, sub = lane&3, g = h>>1
static void cpu_transpose(const uint8_t* hw, uint8_t* hwt, int rows, int bpr) {
    memset(hwt, 0, (size_t)rows * 32 * bpr * 8);
    for (int r = 0; r < rows; ++r) {
        for (int lane = 0; lane < 32; ++lane) {
            const int h = lane >> 2;
            const int sub = lane & 3;
            const int g = h >> 1;
            for (int b = 0; b < bpr; ++b) {
                const uint8_t* src = hw + ((size_t)r * bpr + b) * 128 + (size_t)g * 32 + sub * 8;
                uint8_t* dst = hwt + ((size_t)r * 32 + lane) * bpr * 8 + (size_t)b * 8;
                memcpy(dst, src, 8);
            }
        }
    }
}

// GPU kernel: read back transposed layout with the SAME indexing the GEMV kernel uses.
// For scalar path: p = wrow + lane*blocks*8 + b*8, read 8 bytes.
// For float4 path: p = wrow + lane*blocks*8 + b*8, read 16 bytes (2 blocks).
__global__ void readback_scalar(const uint8_t* hwt, uint8_t* out, int rows, int bpr) {
    const int r = blockIdx.y;
    const int lane = threadIdx.x;
    const int blocks = bpr;
    const uint8_t* wrow = hwt + (size_t)r * 32 * blocks * 8;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = wrow + (size_t)lane * blocks * 8 + (size_t)b * 8;
        uint32_t w0, w1;
        memcpy(&w0, p, 4);
        memcpy(&w1, p + 4, 4);
        // Write back as 8 bytes
        uint8_t* o = out + ((size_t)r * 32 + lane) * blocks * 8 + (size_t)b * 8;
        memcpy(o, &w0, 4);
        memcpy(o + 4, &w1, 4);
    }
}

__global__ void readback_float4(const uint8_t* hwt, uint8_t* out, int rows, int bpr) {
    const int r = blockIdx.y;
    const int lane = threadIdx.x;
    const int blocks = bpr;
    const uint8_t* wrow = hwt + (size_t)r * 32 * blocks * 8;
    int b = 0;
    for (; b + 1 < blocks; b += 2) {
        const uint8_t* p = wrow + (size_t)lane * blocks * 8 + (size_t)b * 8;
        uint4 raw = *reinterpret_cast<const uint4*>(p);
        // raw.x = block b bytes 0-3, raw.y = block b bytes 4-7
        // raw.z = block b+1 bytes 0-3, raw.w = block b+1 bytes 4-7
        uint8_t* o0 = out + ((size_t)r * 32 + lane) * blocks * 8 + (size_t)b * 8;
        uint8_t* o1 = o0 + 8;
        memcpy(o0, &raw.x, 4);
        memcpy(o0 + 4, &raw.y, 4);
        memcpy(o1, &raw.z, 4);
        memcpy(o1 + 4, &raw.w, 4);
    }
    for (; b < blocks; ++b) {
        const uint8_t* p = wrow + (size_t)lane * blocks * 8 + (size_t)b * 8;
        uint8_t* o = out + ((size_t)r * 32 + lane) * blocks * 8 + (size_t)b * 8;
        uint32_t w0, w1;
        memcpy(&w0, p, 4);
        memcpy(&w1, p + 4, 4);
        memcpy(o, &w0, 4);
        memcpy(o + 4, &w1, 4);
    }
}

int main() {
    // Test with small dimensions: 2 rows, 2 blocks per row (cols = 512)
    const int rows = 2;
    const int bpr = 2;  // cols / 256 = 2 => cols = 512
    const int cols = bpr * QBLOCK_WEIGHTS;

    // Create synthetic Q4_K words with a known pattern
    std::vector<uint8_t> hw((size_t)rows * bpr * Q4K_WORDS_BYTES);
    for (size_t i = 0; i < hw.size(); ++i)
        hw[i] = (uint8_t)((i * 7 + 13) & 0xFF);

    // CPU transpose
    std::vector<uint8_t> hwt((size_t)rows * 32 * bpr * 8);
    cpu_transpose(hw.data(), hwt.data(), rows, bpr);

    // GPU readback (scalar)
    uint8_t *d_hwt, *d_out;
    cudaMalloc(&d_hwt, hwt.size());
    cudaMalloc(&d_out, hwt.size());
    cudaMemcpy(d_hwt, hwt.data(), hwt.size(), cudaMemcpyHostToDevice);

    dim3 block(32), grid(1, rows);
    readback_scalar<<<grid, block>>>(d_hwt, d_out, rows, bpr);
    cudaDeviceSynchronize();

    std::vector<uint8_t> out_scalar(hwt.size());
    cudaMemcpy(out_scalar.data(), d_out, hwt.size(), cudaMemcpyDeviceToHost);

    // Compare: readback should equal the transposed buffer
    bool scalar_ok = (memcmp(out_scalar.data(), hwt.data(), hwt.size()) == 0);
    printf("Scalar readback: %s\n", scalar_ok ? "PASS" : "FAIL");

    // GPU readback (float4)
    cudaMemset(d_out, 0, hwt.size());
    readback_float4<<<grid, block>>>(d_hwt, d_out, rows, bpr);
    cudaDeviceSynchronize();

    std::vector<uint8_t> out_f4(hwt.size());
    cudaMemcpy(out_f4.data(), d_out, hwt.size(), cudaMemcpyDeviceToHost);

    bool f4_ok = (memcmp(out_f4.data(), hwt.data(), hwt.size()) == 0);
    printf("Float4 readback: %s\n", f4_ok ? "PASS" : "FAIL");

    // Also verify: transposed buffer, when read with original indexing, gives original
    // This is the critical check: does the transpose preserve data?
    // Read hwt with ORIGINAL indexing: hw[((r*bpr+b)*128) + g*32 + sub*8]
    std::vector<uint8_t> reconstructed((size_t)rows * bpr * Q4K_WORDS_BYTES);
    for (int r = 0; r < rows; ++r) {
        for (int lane = 0; lane < 32; ++lane) {
            const int h = lane >> 2;
            const int sub = lane & 3;
            const int g = h >> 1;
            for (int b = 0; b < bpr; ++b) {
                const uint8_t* src = hwt.data() + ((size_t)r * 32 + lane) * bpr * 8 + (size_t)b * 8;
                uint8_t* dst = reconstructed.data() + ((size_t)r * bpr + b) * 128 + (size_t)g * 32 + sub * 8;
                memcpy(dst, src, 8);
            }
        }
    }
    bool roundtrip_ok = (memcmp(reconstructed.data(), hw.data(), hw.size()) == 0);
    printf("Roundtrip (transpose + inverse): %s\n", roundtrip_ok ? "PASS" : "FAIL");

    // Print first mismatch for debugging
    if (!scalar_ok) {
        for (size_t i = 0; i < hwt.size(); ++i) {
            if (out_scalar[i] != hwt[i]) {
                printf("  Scalar mismatch at byte %zu: expected %02x got %02x\n", i, hwt[i], out_scalar[i]);
                break;
            }
        }
    }
    if (!f4_ok) {
        for (size_t i = 0; i < hwt.size(); ++i) {
            if (out_f4[i] != hwt[i]) {
                printf("  Float4 mismatch at byte %zu: expected %02x got %02x\n", i, hwt[i], out_f4[i]);
                break;
            }
        }
    }

    cudaFree(d_hwt);
    cudaFree(d_out);

    printf("\nTranspose gate: %s\n", (scalar_ok && f4_ok && roundtrip_ok) ? "ALL PASS" : "FAILED");
    return (scalar_ok && f4_ok && roundtrip_ok) ? 0 : 1;
}