#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <string>
#include <cuda_runtime.h>

// ============== Configuration Parameters ==============
int N = 1024;
int STEPS = 1000;
std::string OUTPUT_FILE = "none";
const int SAVE_INTERVAL = 10;
const int BLOCK_SIZE = 32; // Thread block dimension
const float L = 1.0f;      // Domain length
const float D = 1.0f;      // Diffusion coefficient

void check_cuda(cudaError_t result)
{
    if (result != cudaSuccess)
    {
        std::cerr << "[ERROR] CUDA Error: " << cudaGetErrorString(result) << std::endl;
        exit(1);
    }
}

__global__ void diffusion_kernel_shared(const float *__restrict__ P_curr,
                                        float *__restrict__ P_next,
                                        int n, float c)
{
    __shared__ float tile[BLOCK_SIZE + 2][BLOCK_SIZE + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int gx = blockIdx.x * blockDim.x + tx;
    int gy = blockIdx.y * blockDim.y + ty;

    if (gx < n && gy < n)
    {
        tile[ty + 1][tx + 1] = P_curr[gy * n + gx];

        if (tx == 0)
            tile[ty + 1][0] = (gx > 0) ? P_curr[gy * n + (gx - 1)] : 0;
        if (tx == BLOCK_SIZE - 1)
            tile[ty + 1][BLOCK_SIZE + 1] = (gx < n - 1) ? P_curr[gy * n + (gx + 1)] : 0;
        if (ty == 0)
            tile[0][tx + 1] = (gy > 0) ? P_curr[(gy - 1) * n + gx] : 0;
        if (ty == BLOCK_SIZE - 1)
            tile[BLOCK_SIZE + 1][tx + 1] = (gy < n - 1) ? P_curr[(gy + 1) * n + gx] : 0;
    }

    __syncthreads();

    if (gx > 0 && gx < n - 1 && gy > 0 && gy < n - 1)
    {
        float center = tile[ty + 1][tx + 1];
        float res = c * (tile[ty + 1][tx] + tile[ty + 1][tx + 2] +
                         tile[ty][tx + 1] + tile[ty + 2][tx + 1] - 4.0f * center) +
                    center;
        P_next[gy * n + gx] = res;
    }
}

void save_frame(std::ofstream &out, const float *d_data, float *h_buffer, int n)
{
    size_t size = n * n * sizeof(float);
    cudaMemcpy(h_buffer, d_data, size, cudaMemcpyDeviceToHost);
    out.write(reinterpret_cast<const char *>(h_buffer), size);
}

int main(int argc, char **argv)
{
    if (argc >= 2)
        N = atoi(argv[1]);
    if (argc >= 3)
        STEPS = atoi(argv[2]);
    if (argc >= 4)
        OUTPUT_FILE = argv[3];

    // Calculate simulation parameters
    float dx = L / (N - 1);
    float dt = 0.20f * (dx * dx) / D; // CFL stability condition
    float rx = (D * dt) / (dx * dx);

    size_t size_bytes = N * N * sizeof(float);
    float *h_P_buffer = nullptr;

    std::ofstream outfile;
    bool save_mode = (OUTPUT_FILE != "none");

    if (save_mode)
    {
        h_P_buffer = (float *)malloc(size_bytes);
        outfile.open(OUTPUT_FILE, std::ios::binary);
        outfile.write(reinterpret_cast<const char *>(&N), sizeof(int));
        outfile.write(reinterpret_cast<const char *>(&STEPS), sizeof(int));
        outfile.write(reinterpret_cast<const char *>(&SAVE_INTERVAL), sizeof(int));
    }

    float *d_P_curr, *d_P_next;
    check_cuda(cudaMalloc((void **)&d_P_curr, size_bytes));
    check_cuda(cudaMalloc((void **)&d_P_next, size_bytes));

    // Initialize concentration field (circular source in center)
    float *h_init = (float *)malloc(size_bytes);
    float radius = N / 10.0f;
    int center_x = N / 2;
    int center_y = N / 2;

    for (int y = 0; y < N; ++y)
    {
        for (int x = 0; x < N; ++x)
        {
            int idx = y * N + x;
            float dist = sqrtf((float)((x - center_x) * (x - center_x) + (y - center_y) * (y - center_y)));
            h_init[idx] = (dist < radius) ? 1.0f : 0.0f;
        }
    }

    check_cuda(cudaMemcpy(d_P_curr, h_init, size_bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemset(d_P_next, 0, size_bytes));
    free(h_init);

    dim3 threads(16, 16);
    dim3 grid((N + threads.x - 1) / threads.x, (N + threads.y - 1) / threads.y);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm-up run to initialize GPU (important for accurate timing!)
    diffusion_kernel_shared<<<grid, threads>>>(d_P_curr, d_P_next, N, rx);
    cudaDeviceSynchronize();

    // Re-initialize data after warmup
    float *h_reinit = (float *)malloc(size_bytes);
    for (int y = 0; y < N; ++y)
    {
        for (int x = 0; x < N; ++x)
        {
            int idx = y * N + x;
            float dist = sqrtf((float)((x - center_x) * (x - center_x) + (y - center_y) * (y - center_y)));
            h_reinit[idx] = (dist < radius) ? 1.0f : 0.0f;
        }
    }
    check_cuda(cudaMemcpy(d_P_curr, h_reinit, size_bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemset(d_P_next, 0, size_bytes));
    free(h_reinit);

    cudaEventRecord(start);

    float *d_in = d_P_curr;
    float *d_out = d_P_next;

    // Main simulation loop
    for (int k = 0; k < STEPS; ++k)
    {
        if (save_mode && k % SAVE_INTERVAL == 0)
        {
            save_frame(outfile, d_in, h_P_buffer, N);
        }

        diffusion_kernel_shared<<<grid, threads>>>(d_in, d_out, N, rx);

        float *temp = d_in;
        d_in = d_out;
        d_out = temp;
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    if (save_mode)
    {
        save_frame(outfile, d_in, h_P_buffer, N);
        outfile.close();
        free(h_P_buffer);
    }

    std::cout << "BENCHMARK_DATA," << N << "," << STEPS << "," << milliseconds << std::endl;

    cudaFree(d_P_curr);
    cudaFree(d_P_next);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
