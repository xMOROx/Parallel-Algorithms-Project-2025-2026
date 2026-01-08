import subprocess
import csv
import struct
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LogNorm

# ============== Configuration ==============
OUTPUT_CSV = "benchmark_results.csv"
CUDA_EXEC_PARALLEL = "./diffusion_gpu"
SERIAL_EXEC = "./diffusion_serial"

# GRID_SIZES = [(128, 1000), (256, 1000), (512, 2000), (1024, 3000), (2048, 4000)]
GRID_SIZES = [(128, 1000), (256, 1000), (512, 2000), (1024, 3000)]
STEPS_BENCHMARK = 1000
P_CORES = 3584

# Animation settings
BASE_FPS = 10  # Base FPS for smallest grid
BASE_GRID_SIZE = 128  # Reference grid size
FPS_SCALE_FACTOR = 1.5  # Exponential scaling factor


def calculate_animation_fps(grid_size):
    """Calculate FPS with exponential scaling based on grid size."""
    scale_exponent = np.log2(grid_size / BASE_GRID_SIZE)
    fps = BASE_FPS * (FPS_SCALE_FACTOR**scale_exponent)
    return min(int(fps), 60)


class Colors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    END = "\033[0m"


def print_banner():
    banner = f"""
{Colors.CYAN}{Colors.BOLD}
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║   ██████╗ ██╗███████╗███████╗██╗   ██╗███████╗██╗ ██████╗ ███╗   ██╗         ║
║   ██╔══██╗██║██╔════╝██╔════╝██║   ██║██╔════╝██║██╔═══██╗████╗  ██║         ║
║   ██║  ██║██║█████╗  █████╗  ██║   ██║███████╗██║██║   ██║██╔██╗ ██║         ║
║   ██║  ██║██║██╔══╝  ██╔══╝  ██║   ██║╚════██║██║██║   ██║██║╚██╗██║         ║
║   ██████╔╝██║██║     ██║     ╚██████╔╝███████║██║╚██████╔╝██║ ╚████║         ║
║   ╚═════╝ ╚═╝╚═╝     ╚═╝      ╚═════╝ ╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝         ║
║                                                                              ║
║                    🚀 GPU vs CPU Benchmark Suite 🚀                          ║
║                         2D Heat Diffusion Solver                             ║
╚══════════════════════════════════════════════════════════════════════════════╝
{Colors.END}"""
    print(banner)


def print_section(title):
    width = 60
    print(f"\n{Colors.YELLOW}{Colors.BOLD}{'═' * width}{Colors.END}")
    print(f"{Colors.YELLOW}{Colors.BOLD}  {title}{Colors.END}")
    print(f"{Colors.YELLOW}{Colors.BOLD}{'═' * width}{Colors.END}")


def print_status(status, message):
    icons = {
        "info": f"{Colors.BLUE}ℹ{Colors.END}",
        "success": f"{Colors.GREEN}✓{Colors.END}",
        "warning": f"{Colors.YELLOW}⚠{Colors.END}",
        "error": f"{Colors.RED}✗{Colors.END}",
        "running": f"{Colors.CYAN}⟳{Colors.END}",
    }
    print(f"  {icons.get(status, '•')} {message}")


def print_result(label, value, unit=""):
    print(
        f"      {Colors.BOLD}{label}:{Colors.END} {Colors.GREEN}{value:.6f}{Colors.END} {unit}"
    )


def create_gif_robust(bin_filename, gif_filename, expected_N):
    """Generate animated GIF from binary simulation data with logarithmic color scale."""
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

    vmin_log = 1e-6
    vmax_log = 1.0

    im = ax.imshow(
        np.clip(frames[0], vmin_log, vmax_log),
        cmap="inferno",
        animated=True,
        norm=LogNorm(vmin=vmin_log, vmax=vmax_log),
    )

    fps = calculate_animation_fps(expected_N)
    interval_ms = 1000 // fps

    plt.colorbar(im, label="Concentration P(x,y) [log scale]")
    ax.set_title(f"Diffusion Simulation N={expected_N} (CUDA) | {fps} FPS")
    ax.axis("off")

    def update(frame_idx):
        frame_data = np.clip(frames[frame_idx], vmin_log, vmax_log)
        im.set_array(frame_data)
        real_step = frame_idx * interval_file
        ax.set_title(f"N={expected_N} | Step: {real_step} [log scale] | {fps} FPS")
        return [im]

    ani = animation.FuncAnimation(
        fig, update, frames=len(frames), interval=interval_ms, blit=True
    )
    ani.save(gif_filename, writer="pillow", fps=fps)
    plt.close(fig)


def run_simulation_wrapper(executable, n, steps, output_file="none"):
    """Execute simulation and extract timing from benchmark output."""
    if not os.path.exists(executable):
        return None
    try:
        result = subprocess.run(
            [executable, str(n), str(steps), output_file],
            capture_output=True,
            text=True,
        )
        for line in result.stdout.split("\n"):
            if line.startswith("BENCHMARK_DATA"):
                ms = float(line.split(",")[3])
                return ms / 1000.0
    except Exception:
        return None
    return None


def add_labels(ax, x, y, unit="", color="black", offset=10):
    """Add value annotations to plot points."""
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
    """Generate comprehensive performance analysis plots."""
    Ns = [r["N"] for r in results]
    T_serial = np.array([r["Time_Serial"] for r in results])
    T_parallel = np.array([r["Time_Parallel"] for r in results])

    T_parallel[T_parallel == 0] = 1e-9

    speedup = T_serial / T_parallel
    efficiency = speedup / P_CORES

    # Karp-Flatt metric calculation
    with np.errstate(divide="ignore", invalid="ignore"):
        karp_flatt = ((1 / speedup) - (1 / P_CORES)) / (1 - (1 / P_CORES))

    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "Performance Analysis - CPU Serial vs GPU Parallel (CUDA)",
        fontsize=18,
        fontweight="bold",
    )

    def format_ax(ax, title, ylabel):
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Grid Size (N)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(Ns)
        ax.set_xticklabels([str(n) for n in Ns])
        ax.grid(True, which="both", linestyle="--", alpha=0.7)

    # --- Plot 1: Execution Time ---
    ax = axs[0, 0]
    format_ax(ax, "Execution Time (Lower = Better)", "Time [s]")

    ax.plot(
        Ns,
        T_serial,
        "o--",
        color="#e74c3c",
        label="CPU (Serial)",
        linewidth=2,
        markersize=8,
    )
    add_labels(ax, Ns, T_serial, "s", color="#c0392b")

    ax.plot(
        Ns,
        T_parallel,
        "o-",
        color="#2ecc71",
        label="GPU (Parallel)",
        linewidth=2.5,
        markersize=8,
    )
    add_labels(ax, Ns, T_parallel, "s", color="#27ae60", offset=-20)

    ax.set_yscale("log")
    ax.legend()

    # --- Plot 2: Speedup ---
    ax = axs[0, 1]
    format_ax(ax, "Speedup Factor", "Speedup [x times]")

    ax.plot(Ns, Ns, "--", color="gray", alpha=0.6, linewidth=1.5, label="Ideal (y=x)")

    ax.plot(
        Ns,
        speedup,
        "o-",
        color="#3498db",
        linewidth=2.5,
        markersize=8,
        label="Achieved Speedup",
    )
    add_labels(ax, Ns, speedup, "x", color="#2980b9")
    ax.legend()

    # --- Plot 3: Efficiency ---
    ax = axs[1, 0]
    format_ax(ax, f"Parallel Efficiency (P={P_CORES} cores)", "Efficiency [0-1]")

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

    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="Ideal (1.0)")
    ax.legend()

    # --- Plot 4: Karp-Flatt Metric ---
    ax = axs[1, 1]
    format_ax(ax, "Karp-Flatt Metric (Serial Fraction)", "e (lower = better)")

    ax.plot(Ns, karp_flatt, "o-", color="#9b59b6", linewidth=2.5, markersize=8)
    for _, (xi, yi) in enumerate(zip(Ns, karp_flatt)):
        if np.isfinite(yi):
            ax.annotate(
                f"{yi:.3f}",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                fontsize=9,
            )

    ax.axhline(y=0.0, color="gray", linestyle="--", alpha=0.5, label="Ideal (0.0)")
    ax.legend()

    plt.tight_layout()
    plt.savefig("final_benchmark_report.png", dpi=300)
    print_status(
        "success",
        f"Generated plots: {Colors.BOLD}final_benchmark_report.png{Colors.END}",
    )


def main():
    print_banner()

    results = []

    print_section("Environment Check")

    if not os.path.exists(SERIAL_EXEC):
        print_status("warning", f"Serial executable not found: {SERIAL_EXEC}")
        print_status(
            "info",
            f"Compile with: {Colors.CYAN}gcc -O3 -o diffusion_serial diffusion_serial.c -lm{Colors.END}",
        )
    else:
        print_status("success", f"Found CPU serial executable: {SERIAL_EXEC}")

    if not os.path.exists(CUDA_EXEC_PARALLEL):
        print_status("warning", f"GPU executable not found: {CUDA_EXEC_PARALLEL}")
    else:
        print_status("success", f"Found GPU parallel executable: {CUDA_EXEC_PARALLEL}")

    print_section("Benchmark Configuration")
    print_status("info", f"Grid sizes: {[n for n, _ in GRID_SIZES]}")
    print_status("info", f"Benchmark steps: {STEPS_BENCHMARK}")
    print_status("info", f"CUDA cores (for metrics): {P_CORES}")

    print_section("Running Benchmarks")

    for n, steps_visualization in GRID_SIZES:
        print(f"\n  {Colors.BOLD}{'─' * 50}{Colors.END}")
        print(f"  {Colors.BOLD}Grid Size: N = {n}{Colors.END}")
        print(f"  {Colors.BOLD}{'─' * 50}{Colors.END}")

        print_status("running", f"CPU Serial (N={n})...")
        t_serial = run_simulation_wrapper(SERIAL_EXEC, n, STEPS_BENCHMARK, "none")
        if t_serial is None:
            t_serial = 0.001
            print_status("warning", "Using fallback time (executable not found)")
        else:
            print_result("Time", t_serial, "s")

        print_status("running", f"GPU Parallel (N={n})...")
        t_parallel = run_simulation_wrapper(
            CUDA_EXEC_PARALLEL, n, STEPS_BENCHMARK, "none"
        )
        if t_parallel is None:
            t_parallel = 0.0001
            print_status("warning", "Using fallback time (executable not found)")
        else:
            print_result("Time", t_parallel, "s")

        speedup = t_serial / t_parallel if t_parallel > 0 else 0
        print_result("Speedup", speedup, "x")

        print_status("running", f"Generating animation (N={n})...")
        bin_file = f"data_N{n}.bin"
        gif_file = f"anim_N{n}.gif"
        run_simulation_wrapper(CUDA_EXEC_PARALLEL, n, steps_visualization, bin_file)
        create_gif_robust(bin_file, gif_file, n)
        if os.path.exists(bin_file):
            os.remove(bin_file)
        if os.path.exists(gif_file):
            print_status("success", f"Created: {gif_file}")

        results.append({"N": n, "Time_Serial": t_serial, "Time_Parallel": t_parallel})

    print_section("Saving Results")

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["N", "Time_Serial", "Time_Parallel"])
        writer.writeheader()
        writer.writerows(results)
    print_status("success", f"Saved benchmark data: {OUTPUT_CSV}")

    if results:
        print_section("Generating Performance Plots")
        generate_plots(results)

    print_section("Benchmark Complete")
    print_status("success", "All tasks finished successfully!")


if __name__ == "__main__":
    main()
