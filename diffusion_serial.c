/**
 * ============================================================================
 *  2D Heat Diffusion Solver - CPU Serial Implementation
 * ============================================================================
 *  This program solves the 2D heat diffusion equation using an explicit
 *  finite difference method. It serves as a baseline for GPU performance
 *  comparison benchmarks.
 *
 *  Usage: ./diffusion_serial <N> <STEPS> <OUTPUT_FILE>
 *    - N:           Grid size (NxN)
 *    - STEPS:       Number of simulation time steps
 *    - OUTPUT_FILE: Output binary file ("none" to disable)
 *
 *  Compile: gcc -O3 -o diffusion_serial diffusion_serial.c -lm
 * ============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

int main(int argc, char **argv)
{
    // Parse command line arguments
    if (argc < 4)
    {
        fprintf(stderr, "Usage: %s <N> <STEPS> <OUTPUT_FILE>\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    int steps = atoi(argv[2]);
    const char *output_file = argv[3];

    size_t size = (size_t)N * N * sizeof(float);

    // Allocate memory for double buffering
    float *P_curr = (float *)malloc(size);
    float *P_next = (float *)malloc(size);

    if (!P_curr || !P_next)
    {
        fprintf(stderr, "[ERROR] Memory allocation failed\n");
        return 1;
    }

    // Initialize concentration field (circular source in center)
    float radius = N / 10.0f;
    int center_x = N / 2;
    int center_y = N / 2;

    for (int y = 0; y < N; ++y)
    {
        for (int x = 0; x < N; ++x)
        {
            int idx = y * N + x;
            float dist = sqrtf((float)((x - center_x) * (x - center_x) +
                                       (y - center_y) * (y - center_y)));
            P_curr[idx] = (dist < radius) ? 1.0f : 0.0f;
            P_next[idx] = 0.0f;
        }
    }

    // Simulation parameters (CFL stability condition)
    float L = 1.0f; // Domain length
    float D = 1.0f; // Diffusion coefficient
    float dx = L / (N - 1);
    float dt = 0.20f * (dx * dx) / D;
    float c = (D * dt) / (dx * dx);

    clock_t start = clock();

    // Main simulation loop (explicit finite difference)
    for (int t = 0; t < steps; ++t)
    {
        // Apply 5-point stencil to interior points
        for (int y = 1; y < N - 1; ++y)
        {
            for (int x = 1; x < N - 1; ++x)
            {
                int idx = y * N + x;

                float val = P_curr[idx] + c * (P_curr[idx - 1] +  // West
                                               P_curr[idx + 1] +  // East
                                               P_curr[idx - N] +  // North
                                               P_curr[idx + N] -  // South
                                               4.0f * P_curr[idx] // Center
                                              );
                P_next[idx] = val;
            }
        }

        float *temp = P_curr;
        P_curr = P_next;
        P_next = temp;
    }

    clock_t end = clock();
    double milliseconds = ((double)(end - start) / CLOCKS_PER_SEC) * 1000.0;

    printf("BENCHMARK_DATA,%d,%d,%.3f\n", N, steps, milliseconds);

    if (strcmp(output_file, "none") != 0)
    {
        FILE *outfile = fopen(output_file, "wb");
        if (outfile)
        {
            int interval = steps;
            fwrite(&N, sizeof(int), 1, outfile);
            fwrite(&steps, sizeof(int), 1, outfile);
            fwrite(&interval, sizeof(int), 1, outfile);
            fwrite(P_curr, sizeof(float), N * N, outfile);
            fclose(outfile);
        }
    }

    free(P_curr);
    free(P_next);

    return 0;
}
