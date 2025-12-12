import subprocess
import time
import csv
import struct
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from numba import njit

# ================= KONFIGURACJA =================
OUTPUT_CSV = "benchmark_results.csv"
CUDA_EXEC = "./diffusion_gpu"

GRID_SIZES = [(128, 1000), (256, 1000), (512, 2000), (1024, 3000), (2048, 4000)]

STEPS_BENCHMARK = 1000

P_CORES = 3584


# ================= 1. FUNKCJE WIZUALIZACJI (GIF) =================
def create_gif_robust(bin_filename, gif_filename, expected_N):
    if not os.path.exists(bin_filename):
        return

    frames = []
    with open(bin_filename, "rb") as f:
        header_data = f.read(12)
        if not header_data:
            return

        N_file, _, interval_file = struct.unpack("iii", header_data)
        frame_size = N_file * N_file * 4

        while True:
            data_chunk = f.read(frame_size)
            if len(data_chunk) != frame_size:
                break
            grid = np.frombuffer(data_chunk, dtype=np.float32).reshape((N_file, N_file))
            frames.append(grid)

    if not frames:
        return

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(frames[0], cmap="inferno", animated=True, vmin=0.0, vmax=1.0)
    plt.colorbar(im, label="Stężenie P(x,y)")
    ax.set_title(f"Symulacja Dyfuzji N={expected_N} (CUDA)")

    ax.axis("off")

    def update(frame_idx):
        im.set_array(frames[frame_idx])
        real_step = frame_idx * interval_file
        ax.set_title(f"N={expected_N} | Krok: {real_step}")
        return [im]

    ani = animation.FuncAnimation(
        fig, update, frames=len(frames), interval=50, blit=True
    )
    ani.save(gif_filename, writer="pillow", fps=15)
    plt.close(fig)


# ================= 2. BENCHMARKING =================
@njit(fastmath=True)
def diffusion_cpu_kernel(P_curr, P_next, N, steps):
    for _ in range(steps):
        for j in range(1, N - 1):
            for i in range(1, N - 1):
                idx = j * N + i
                val = P_curr[idx] + 0.1 * (
                    P_curr[idx - 1]
                    + P_curr[idx + 1]
                    + P_curr[idx - N]
                    + P_curr[idx + N]
                    - 4 * P_curr[idx]
                )
                P_next[idx] = val
        for k in range(N * N):
            P_curr[k] = P_next[k]


def run_cpu_bench(n, steps):
    print(f"  [CPU] N={n} ... ", end="", flush=True)
    data_curr = np.zeros(n * n, dtype=np.float32)
    data_next = np.zeros(n * n, dtype=np.float32)
    # Warmup
    if n == GRID_SIZES[0]:
        diffusion_cpu_kernel(data_curr, data_next, n, 10)

    start = time.time()
    diffusion_cpu_kernel(data_curr, data_next, n, steps)
    duration = time.time() - start
    print(f"{duration:.4f} s")
    return duration


def run_gpu(n, steps, output_file="none"):
    if not os.path.exists(CUDA_EXEC):
        return None
    try:
        result = subprocess.run(
            [CUDA_EXEC, str(n), str(steps), output_file], capture_output=True, text=True
        )
        for line in result.stdout.split("\n"):
            if line.startswith("BENCHMARK_DATA"):
                ms = float(line.split(",")[3])
                return ms / 1000.0
    except Exception:
        return None
    return None


# ================= 3. FUNKCJA RYSUJĄCA PROFESJONALNE WYKRESY =================
def add_labels(ax, x, y, unit="", color="black", offset=10):
    """Dodaje dokładne wartości liczbowe nad każdym punktem wykresu"""
    for _, (xi, yi) in enumerate(zip(x, y)):
        ax.annotate(
            f"{yi:.4f}{unit}",
            (xi, yi),
            textcoords="offset points",
            xytext=(0, offset),
            ha="center",
            fontsize=9,
            color=color,
            fontweight="bold",
        )


def generate_plots(results):
    Ns = [r["N"] for r in results]
    T_cpu = np.array([r["Time_CPU"] for r in results])
    T_gpu = np.array([r["Time_GPU"] for r in results])

    speedup = T_cpu / T_gpu
    efficiency = speedup / P_CORES
    karp_flatt = ((1 / speedup) - (1 / P_CORES)) / (1 - (1 / P_CORES))

    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "Analiza Wydajności - Dyfuzja GPU (CUDA)", fontsize=18, fontweight="bold"
    )

    def format_ax(ax, title, ylabel):
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Rozmiar Siatki (N)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(Ns)
        ax.set_xticklabels([str(n) for n in Ns])
        ax.grid(True, which="both", linestyle="--", alpha=0.7)

    # --- WYKRES 1: CZAS WYKONANIA ---
    ax = axs[0, 0]
    format_ax(ax, "Czas Wykonania (Mniej = Lepiej)", "Czas [s]")

    # Perf Line CPU
    ax.plot(
        Ns,
        T_cpu,
        "o--",
        color="#e74c3c",
        label="CPU (Serial)",
        linewidth=2,
        markersize=8,
    )
    add_labels(ax, Ns, T_cpu, "s", color="#c0392b")

    # Perf Line GPU
    ax.plot(
        Ns,
        T_gpu,
        "o-",
        color="#2ecc71",
        label="GPU (CUDA)",
        linewidth=2.5,
        markersize=8,
    )
    add_labels(ax, Ns, T_gpu, "s", color="#27ae60", offset=-20)

    ax.set_yscale("log")
    ax.legend()

    # --- WYKRES 2: PRZYSPIESZENIE  ---
    ax = axs[0, 1]
    format_ax(ax, "Przyspieszenie (Speedup)", "Przyspieszenie [x razy]")

    # Perf Line Speedup
    ax.plot(
        Ns,
        speedup,
        "o-",
        color="#3498db",
        linewidth=2.5,
        markersize=8,
        label="Osiągnięte Przyspieszenie",
    )
    add_labels(ax, Ns, speedup, "x", color="#2980b9")

    ax.axhline(y=1.0, color="gray", linestyle="--", label="Brak przyspieszenia (1x)")
    ax.legend()

    # --- WYKRES 3: WYDAJNOŚĆ  ---
    ax = axs[1, 0]
    format_ax(ax, f"Wydajność (Efficiency) dla P={P_CORES} rdzeni", "Efficiency [0-1]")

    ax.plot(Ns, efficiency, "o-", color="#f1c40f", linewidth=2.5, markersize=8)
    for _, (xi, yi) in enumerate(zip(Ns, efficiency)):
        ax.annotate(
            f"{yi:.2e}",
            (xi, yi),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
        )

    # Linia Idealna
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="Ideal (1.0)")
    ax.legend()

    # --- WYKRES 4: METRYKA KARPA-FLATTA ---
    ax = axs[1, 1]
    format_ax(ax, "Metryka Karpa-Flatta (Serial Fraction)", "e (im mniej tym lepiej)")

    # Perf Line Karp-Flatt
    ax.plot(Ns, karp_flatt, "o-", color="#9b59b6", linewidth=2.5, markersize=8)
    for _, (xi, yi) in enumerate(zip(Ns, karp_flatt)):
        ax.annotate(
            f"{yi:.3f}",
            (xi, yi),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
        )

    # Linia Idealna
    ax.axhline(y=0.0, color="gray", linestyle="--", alpha=0.5, label="Ideal (0.0)")
    ax.legend()

    plt.tight_layout()
    plt.savefig("final_benchmark_report.png", dpi=300)
    print("-> Wygenerowano wykresy w wysokiej jakości: final_benchmark_report.png")


# ================= 4. GŁÓWNA LOGIKA =================
def main():
    results = []
    print(f"=== START BENCHMARKU (Siatki: {GRID_SIZES}) ===")

    for n, steps_visualization in GRID_SIZES:
        print(f"\n--- Przetwarzanie N={n} ---")

        # 1. CPU
        t_cpu = run_cpu_bench(n, STEPS_BENCHMARK)

        # 2. GPU (Benchmark Mode)
        print(f"  [GPU Perf] N={n} ... ", end="", flush=True)
        t_gpu = run_gpu(n, STEPS_BENCHMARK, "none")
        if t_gpu is None:
            t_gpu = 0.0001
        print(f"{t_gpu:.4f} s")

        # 3. GPU (Viz Mode)
        bin_file = f"data_N{n}.bin"
        gif_file = f"anim_N{n}.gif"
        print("[GPU Viz] Generowanie GIF...")
        run_gpu(n, steps_visualization, bin_file)
        create_gif_robust(bin_file, gif_file, n)
        if os.path.exists(bin_file):
            os.remove(bin_file)

        results.append({"N": n, "Time_CPU": t_cpu, "Time_GPU": t_gpu})

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["N", "Time_CPU", "Time_GPU"])
        writer.writeheader()
        writer.writerows(results)

    if results:
        generate_plots(results)


if __name__ == "__main__":
    main()
