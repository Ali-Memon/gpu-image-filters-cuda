#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstring>

// stb_image for loading, stb_image_write for saving
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image.h"
#include "stb_image_write.h"

#define CUDA_CHECK(err) do { \
    cudaError_t err__ = (err); \
    if (err__ != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err__) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        std::exit(1); \
    } \
} while (0)

#define BLOCK_W 16
#define BLOCK_H 16

// ---------------- GPU KERNEL: RGB -> GRAYSCALE ----------------

__global__ void rgb_to_grayscale_kernel(
    const unsigned char* __restrict__ rgb,
    unsigned char* gray,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;  // column
    int y = blockIdx.y * blockDim.y + threadIdx.y;  // row

    if (x >= width || y >= height) return;

    int idx = (y * width + x) * 3; // RGB index
    unsigned char r = rgb[idx + 0];
    unsigned char g = rgb[idx + 1];
    unsigned char b = rgb[idx + 2];

    float gray_f = 0.299f * r + 0.587f * g + 0.114f * b;
    gray[y * width + x] = static_cast<unsigned char>(gray_f);
}

// ---------------- CPU: RGB -> GRAYSCALE ----------------

void rgb_to_grayscale_cpu(
    const std::vector<unsigned char>& rgb,
    std::vector<unsigned char>& gray,
    int width,
    int height
) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = (y * width + x) * 3;
            unsigned char r = rgb[idx + 0];
            unsigned char g = rgb[idx + 1];
            unsigned char b = rgb[idx + 2];

            float gray_f = 0.299f * r + 0.587f * g + 0.114f * b;
            gray[y * width + x] = static_cast<unsigned char>(gray_f);
        }
    }
}

// ---------------- CPU: 3x3 CONVOLUTION ON GRAYSCALE ----------------

void conv3x3_cpu(
    const std::vector<unsigned char>& in,
    std::vector<unsigned char>& out,
    int width,
    int height,
    const float kernel[9]
) {
    auto clamp = [&](int v, int lo, int hi) {
        if (v < lo) return lo;
        if (v > hi) return hi;
        return v;
    };

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int ky = -1; ky <= 1; ++ky) {
                for (int kx = -1; kx <= 1; ++kx) {
                    int yy = clamp(y + ky, 0, height - 1);
                    int xx = clamp(x + kx, 0, width  - 1);
                    unsigned char pix = in[yy * width + xx];
                    float w = kernel[(ky + 1) * 3 + (kx + 1)];
                    sum += w * pix;
                }
            }
            int val = static_cast<int>(std::round(sum));
            if (val < 0) val = 0;
            if (val > 255) val = 255;
            out[y * width + x] = static_cast<unsigned char>(val);
        }
    }
}

// ---------------- GPU: 3x3 CONVOLUTION WITH SHARED MEMORY ----------------

__global__ void conv3x3_shared_kernel(
    const unsigned char* __restrict__ in,
    unsigned char* out,
    int width,
    int height,
    const float* __restrict__ kernel
) {
    __shared__ unsigned char tile[(BLOCK_H + 2) * (BLOCK_W + 2)];

    int gx = blockIdx.x * BLOCK_W + threadIdx.x;
    int gy = blockIdx.y * BLOCK_H + threadIdx.y;

    int tx = threadIdx.x + 1; // +1 for halo
    int ty = threadIdx.y + 1;
    int tile_w = BLOCK_W + 2;

    auto clamp = [&](int v, int lo, int hi) {
        if (v < lo) return lo;
        if (v > hi) return hi;
        return v;
    };

    int cx = clamp(gx, 0, width  - 1);
    int cy = clamp(gy, 0, height - 1);
    tile[ty * tile_w + tx] = in[cy * width + cx];

    if (threadIdx.x == 0) {
        int lx = clamp(gx - 1, 0, width - 1);
        tile[ty * tile_w + 0] = in[cy * width + lx];
    }
    if (threadIdx.x == BLOCK_W - 1) {
        int rx = clamp(gx + 1, 0, width - 1);
        tile[ty * tile_w + (BLOCK_W + 1)] = in[cy * width + rx];
    }

    if (threadIdx.y == 0) {
        int uy = clamp(gy - 1, 0, height - 1);
        int cx_u = clamp(gx, 0, width - 1);
        tile[0 * tile_w + tx] = in[uy * width + cx_u];

        if (threadIdx.x == 0) {
            int lx = clamp(gx - 1, 0, width - 1);
            tile[0 * tile_w + 0] = in[uy * width + lx];
        }
        if (threadIdx.x == BLOCK_W - 1) {
            int rx = clamp(gx + 1, 0, width - 1);
            tile[0 * tile_w + (BLOCK_W + 1)] = in[uy * width + rx];
        }
    }

    if (threadIdx.y == BLOCK_H - 1) {
        int dy = clamp(gy + 1, 0, height - 1);
        int cx_d = clamp(gx, 0, width - 1);
        tile[(BLOCK_H + 1) * tile_w + tx] = in[dy * width + cx_d];

        if (threadIdx.x == 0) {
            int lx = clamp(gx - 1, 0, width - 1);
            tile[(BLOCK_H + 1) * tile_w + 0] = in[dy * width + lx];
        }
        if (threadIdx.x == BLOCK_W - 1) {
            int rx = clamp(gx + 1, 0, width - 1);
            tile[(BLOCK_H + 1) * tile_w + (BLOCK_W + 1)] = in[dy * width + rx];
        }
    }

    __syncthreads();

    if (gx < width && gy < height) {
        float sum = 0.0f;
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                int ty_n = ty + ky;
                int tx_n = tx + kx;
                unsigned char pix = tile[ty_n * tile_w + tx_n];
                float w = kernel[(ky + 1) * 3 + (kx + 1)];
                sum += w * pix;
            }
        }
        int val = static_cast<int>(roundf(sum));
        if (val < 0) val = 0;
        if (val > 255) val = 255;
        out[gy * width + gx] = static_cast<unsigned char>(val);
    }
}

// ---------------- MAIN ----------------

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: ./image_filters <input_image> <output_gray_image>\n";
        return 1;
    }

    const char* input_path  = argv[1];
    const char* gray_path   = argv[2];

    const char* blur_path    = "output_blur.png";
    const char* sharpen_path = "output_sharpen.png";
    const char* edge_path    = "output_edge.png";

    int width, height, channels_in_file;
    unsigned char* img_data = stbi_load(input_path, &width, &height,
                                        &channels_in_file, 3);
    if (!img_data) {
        std::cerr << "Failed to load image: " << input_path << "\n";
        return 1;
    }

    std::cout << "Loaded image: " << input_path
              << " (" << width << "x" << height
              << ", channels in file = " << channels_in_file << ", using 3)\n";

    const int num_pixels = width * height;

    std::vector<unsigned char> h_rgb(num_pixels * 3);
    std::memcpy(h_rgb.data(), img_data, num_pixels * 3 * sizeof(unsigned char));
    stbi_image_free(img_data);

    std::vector<unsigned char> h_gray_cpu(num_pixels);
    std::vector<unsigned char> h_gray_gpu(num_pixels);

    auto t1 = std::chrono::high_resolution_clock::now();
    rgb_to_grayscale_cpu(h_rgb, h_gray_cpu, width, height);
    auto t2 = std::chrono::high_resolution_clock::now();
    double cpu_gray_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::cout << "CPU grayscale time: " << cpu_gray_ms << " ms\n";

    unsigned char *d_rgb = nullptr, *d_gray = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rgb,  num_pixels * 3 * sizeof(unsigned char)));
    CUDA_CHECK(cudaMalloc(&d_gray, num_pixels     * sizeof(unsigned char)));

    CUDA_CHECK(cudaMemcpy(d_rgb, h_rgb.data(),
                          num_pixels * 3 * sizeof(unsigned char),
                          cudaMemcpyHostToDevice));

    dim3 block(BLOCK_W, BLOCK_H);
    dim3 grid((width  + BLOCK_W - 1) / BLOCK_W,
              (height + BLOCK_H - 1) / BLOCK_H);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    rgb_to_grayscale_kernel<<<grid, block>>>(d_rgb, d_gray, width, height);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpu_gray_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_gray_ms, start, stop));
    std::cout << "GPU grayscale kernel time: " << gpu_gray_ms << " ms\n";
    std::cout << "Grayscale Speedup (CPU / GPU): ~"
              << (cpu_gray_ms / gpu_gray_ms) << "x\n";

    CUDA_CHECK(cudaMemcpy(h_gray_gpu.data(), d_gray,
                          num_pixels * sizeof(unsigned char),
                          cudaMemcpyDeviceToHost));

    int gray_max_diff = 0;
    for (int i = 0; i < num_pixels; ++i) {
        int diff = std::abs((int)h_gray_cpu[i] - (int)h_gray_gpu[i]);
        if (diff > gray_max_diff) gray_max_diff = diff;
    }
    std::cout << "Max difference CPU vs GPU (grayscale): "
              << gray_max_diff << std::endl;

    if (!stbi_write_png(gray_path, width, height, 1,
                        h_gray_gpu.data(), width)) {
        std::cerr << "Failed to write grayscale image: " << gray_path << "\n";
    } else {
        std::cout << "Saved grayscale image to: " << gray_path << "\n";
    }

    // ----- Allocate common GPU conv buffers -----
    unsigned char *d_in_gray = nullptr, *d_out = nullptr;
    float* d_kernel = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in_gray, num_pixels * sizeof(unsigned char)));
    CUDA_CHECK(cudaMalloc(&d_out,     num_pixels * sizeof(unsigned char)));
    CUDA_CHECK(cudaMalloc(&d_kernel,  9 * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_in_gray, h_gray_gpu.data(),
                          num_pixels * sizeof(unsigned char),
                          cudaMemcpyHostToDevice));

    std::vector<unsigned char> h_conv_cpu(num_pixels);
    std::vector<unsigned char> h_conv_gpu(num_pixels);

    auto run_filter = [&](const char* name,
                          const float kernel[9],
                          const char* out_path) {
        std::cout << "\n=== Filter: " << name << " ===\n";

        auto c1 = std::chrono::high_resolution_clock::now();
        conv3x3_cpu(h_gray_cpu, h_conv_cpu, width, height, kernel);
        auto c2 = std::chrono::high_resolution_clock::now();
        double cpu_ms = std::chrono::duration<double, std::milli>(c2 - c1).count();
        std::cout << "CPU time: " << cpu_ms << " ms\n";

        CUDA_CHECK(cudaMemcpy(d_kernel, kernel,
                              9 * sizeof(float),
                              cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(start));
        conv3x3_shared_kernel<<<grid, block>>>(d_in_gray, d_out,
                                               width, height, d_kernel);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float gpu_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));
        std::cout << "GPU kernel time: " << gpu_ms << " ms\n";
        std::cout << "Speedup (CPU / GPU): ~" << (cpu_ms / gpu_ms) << "x\n";

        CUDA_CHECK(cudaMemcpy(h_conv_gpu.data(), d_out,
                              num_pixels * sizeof(unsigned char),
                              cudaMemcpyDeviceToHost));

        int max_diff = 0;
        for (int i = 0; i < num_pixels; ++i) {
            int diff = std::abs((int)h_conv_cpu[i] - (int)h_conv_gpu[i]);
            if (diff > max_diff) max_diff = diff;
        }
        std::cout << "Max difference CPU vs GPU (" << name << "): "
                  << max_diff << std::endl;

        if (!stbi_write_png(out_path, width, height, 1,
                            h_conv_gpu.data(), width)) {
            std::cerr << "Failed to write " << name << " image: "
                      << out_path << "\n";
        } else {
            std::cout << "Saved " << name << " image to: "
                      << out_path << "\n";
        }
    };

    const float blur_kernel[9] = {
        1.f/9, 1.f/9, 1.f/9,
        1.f/9, 1.f/9, 1.f/9,
        1.f/9, 1.f/9, 1.f/9
    };

    const float sharpen_kernel[9] = {
         0.f, -1.f,  0.f,
        -1.f,  5.f, -1.f,
         0.f, -1.f,  0.f
    };

    const float edge_kernel[9] = {
         0.f, -1.f,  0.f,
        -1.f,  4.f, -1.f,
         0.f, -1.f,  0.f
    };

    run_filter("blur",    blur_kernel,    blur_path);
    run_filter("sharpen", sharpen_kernel, sharpen_path);
    run_filter("edge",    edge_kernel,    edge_path);

    CUDA_CHECK(cudaFree(d_rgb));
    CUDA_CHECK(cudaFree(d_gray));
    CUDA_CHECK(cudaFree(d_in_gray));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_kernel));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::cout << "\nDone.\n";
    return 0;
}
