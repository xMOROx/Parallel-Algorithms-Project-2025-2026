#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <cuda_runtime.h>

__global__ void diffusion_serial_kernel(float* P_curr, float* P_next, int N, int steps) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float c = 0.1f;

        for (int t = 0; t < steps; ++t) {
            for (int y = 1; y < N - 1; ++y) {
                for (int x = 1; x < N - 1; ++x) {
                    int idx = y * N + x;
                    
                    float val = P_curr[idx] + c * (
                        P_curr[idx - 1] + 
                        P_curr[idx + 1] + 
                        P_curr[idx - N] + 
                        P_curr[idx + N] - 
                        4.0f * P_curr[idx]
                    );
                    P_next[idx] = val;
                }
            }
            
            for (int k = 0; k < N * N; ++k) {
                P_curr[k] = P_next[k];
            }
        }
    }
}


int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <N> <STEPS> <OUTPUT_FILE>" << std::endl;
        return 1;
    }

    int N = std::stoi(argv[1]);
    int steps = std::stoi(argv[2]);
    std::string output_file = argv[3];

    size_t size = N * N * sizeof(float);
    
    float *d_P, *d_P_next;
    cudaMalloc(&d_P, size);
    cudaMalloc(&d_P_next, size);
    
    std::vector<float> h_P(N * N, 0.0f);
    
    int center = (N / 2) * N + (N / 2);
    h_P[center] = 1.0f; 

    cudaMemcpy(d_P, h_P.data(), size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_P_next, h_P.data(), size, cudaMemcpyHostToDevice);
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    
    diffusion_serial_kernel<<<1, 1>>>(d_P, d_P_next, N, steps);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    std::cout << "BENCHMARK_DATA," << N << "," << steps << "," << milliseconds << std::endl;
    
    if (output_file != "none") {
        std::vector<float> h_result(N * N);
        cudaMemcpy(h_result.data(), d_P, size, cudaMemcpyDeviceToHost);

        std::ofstream outfile(output_file, std::ios::binary);
        if (outfile.is_open()) {
            int interval = steps; 
            outfile.write(reinterpret_cast<const char*>(&N), sizeof(int));
            outfile.write(reinterpret_cast<const char*>(&steps), sizeof(int));
            outfile.write(reinterpret_cast<const char*>(&interval), sizeof(int));
            outfile.write(reinterpret_cast<const char*>(h_result.data()), size);
            outfile.close();
        }
    }

    cudaFree(d_P);
    cudaFree(d_P_next);
    return 0;
}
