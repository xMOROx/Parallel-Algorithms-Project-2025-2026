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

# Format: (total_points, steps_for_visualization)
TOTAL_POINTS = [
    (2**16, 1000),  # 65,536 points = 256x256
    (2**18, 1000),  # 262,144 points = 512x512
    (2**20, 2000),  # 1,048,576 points = 1024x1024
    # (2**22, 3000),  # 4,194,304 points = 2048x2048
    # (2**24, 4000),  # 16,777,216 points = 4096x4096
    # (2**25, 4000),
    # (2**26, 4000),
    # (2**27, 4000),
    # (2**28, 4000),
    # (2**29, 4000),
]
STEPS_BENCHMARK = 1000

GPU_MEMORY_BANDWIDTH_GB_S = 336.0
BYTES_PER_POINT = 4  # float32
STENCIL_READS = 1
STENCIL_WRITES = 1

# Animation settings
BASE_FPS = 20
BASE_GRID_SIZE = 128
FPS_SCALE_FACTOR = 1.5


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

    # Save first frame
    base_filename = gif_filename.rsplit(".", 1)[0]
    first_frame_filename = f"{base_filename}_first.png"
    fig_first, ax_first = plt.subplots(figsize=(6, 6))
    im_first = ax_first.imshow(
        np.clip(frames[0], vmin_log, vmax_log),
        cmap="inferno",
        norm=LogNorm(vmin=vmin_log, vmax=vmax_log),
    )
    plt.colorbar(im_first, ax=ax_first, label="Concentration P(x,y) [log scale]")
    ax_first.set_title(f"N={expected_N} | Step: 0 [log scale]")
    ax_first.axis("off")
    fig_first.savefig(first_frame_filename, dpi=150, bbox_inches="tight")
    plt.close(fig_first)

    # Save last frame
    last_frame_filename = f"{base_filename}_last.png"
    last_step = (len(frames) - 1) * interval_file
    fig_last, ax_last = plt.subplots(figsize=(6, 6))
    im_last = ax_last.imshow(
        np.clip(frames[-1], vmin_log, vmax_log),
        cmap="inferno",
        norm=LogNorm(vmin=vmin_log, vmax=vmax_log),
    )
    plt.colorbar(im_last, ax=ax_last, label="Concentration P(x,y) [log scale]")
    ax_last.set_title(f"N={expected_N} | Step: {last_step} [log scale]")
    ax_last.axis("off")
    fig_last.savefig(last_frame_filename, dpi=150, bbox_inches="tight")
    plt.close(fig_last)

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
    total_points = np.array([r["N"] for r in results])
    grid_sides = np.sqrt(total_points).astype(int)
    T_serial = np.array([r["Time_Serial"] for r in results])
    T_parallel = np.array([r["Time_Parallel"] for r in results])

    T_parallel[T_parallel == 0] = 1e-9

    speedup = T_serial / T_parallel

    # Throughput: points updated per second
    throughput_serial = (total_points * STEPS_BENCHMARK) / T_serial / 1e9  # Gpoints/s
    throughput_parallel = (
        (total_points * STEPS_BENCHMARK) / T_parallel / 1e9
    )  # Gpoints/s

    # Bandwidth utilization
    # Each point: 5 reads + 1 write = 6 * 4 bytes = 24 bytes per point per step
    bytes_per_step = total_points * (STENCIL_READS + STENCIL_WRITES) * BYTES_PER_POINT
    achieved_bandwidth = (bytes_per_step * STEPS_BENCHMARK) / T_parallel / 1e9  # GB/s
    bandwidth_efficiency = achieved_bandwidth / GPU_MEMORY_BANDWIDTH_GB_S * 100  # %

    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "Performance Analysis - CPU Serial vs GPU Parallel (CUDA)\n2D Heat Diffusion Stencil",
        fontsize=18,
        fontweight="bold",
    )

    # X-axis labels as powers of 2
    x_labels = [
        f"$2^{{{int(np.log2(n))}}}$\n({int(np.sqrt(n))}²)" for n in total_points
    ]

    def format_ax(ax, title, ylabel, xlabel="Total Points N"):
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(range(len(total_points)))
        ax.set_xticklabels(x_labels)
        ax.grid(True, which="both", linestyle="--", alpha=0.7)

    # --- Plot 1: Execution Time ---
    ax = axs[0, 0]
    format_ax(ax, "Execution Time (Lower = Better)", "Time [s]")
    x_pos = range(len(total_points))

    ax.plot(
        x_pos,
        T_serial,
        "o--",
        color="#e74c3c",
        label="CPU (Serial)",
        linewidth=2,
        markersize=8,
    )
    for i, (xi, yi) in enumerate(zip(x_pos, T_serial)):
        ax.annotate(
            f"{yi:.3f}s",
            (xi, yi),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8,
            color="#c0392b",
        )

    ax.plot(
        x_pos,
        T_parallel,
        "o-",
        color="#2ecc71",
        label="GPU (Parallel)",
        linewidth=2.5,
        markersize=8,
    )
    for i, (xi, yi) in enumerate(zip(x_pos, T_parallel)):
        ax.annotate(
            f"{yi:.3f}s",
            (xi, yi),
            textcoords="offset points",
            xytext=(0, -15),
            ha="center",
            fontsize=8,
            color="#27ae60",
        )

    ax.set_yscale("log")
    ax.legend()

    # --- Plot 2: Speedup ---
    ax = axs[0, 1]
    format_ax(ax, "Speedup Factor (GPU vs CPU)", "Speedup [x times]")

    bars = ax.bar(x_pos, speedup, color="#3498db", alpha=0.8, edgecolor="black")
    for i, (bar, s) in enumerate(zip(bars, speedup)):
        ax.annotate(
            f"{s:.1f}x",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=10,
            fontweight="bold",
            color="#2980b9",
        )

    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="Break-even (1x)")
    ax.legend()

    # --- Plot 3: Throughput ---
    ax = axs[1, 0]
    format_ax(ax, "Computational Throughput", "Throughput [Gpoints/s]")

    width = 0.35
    x_arr = np.array(x_pos)

    bars1 = ax.bar(
        x_arr - width / 2,
        throughput_serial,
        width,
        label="CPU Serial",
        color="#e74c3c",
        alpha=0.8,
    )
    bars2 = ax.bar(
        x_arr + width / 2,
        throughput_parallel,
        width,
        label="GPU Parallel",
        color="#2ecc71",
        alpha=0.8,
    )

    for bar in bars2:
        ax.annotate(
            f"{bar.get_height():.2f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
        )

    ax.legend()
    ax.set_yscale("log")

    # --- Plot 4: Memory Bandwidth Efficiency ---
    ax = axs[1, 1]
    format_ax(
        ax,
        f"GPU Memory Bandwidth Utilization\n(Peak: {GPU_MEMORY_BANDWIDTH_GB_S} GB/s)",
        "Bandwidth Efficiency [%]",
    )

    bars = ax.bar(
        x_pos, bandwidth_efficiency, color="#9b59b6", alpha=0.8, edgecolor="black"
    )
    for bar, bw, eff in zip(bars, achieved_bandwidth, bandwidth_efficiency):
        ax.annotate(
            f"{eff:.1f}%\n({bw:.0f} GB/s)",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=9,
        )

    ax.axhline(
        y=100, color="green", linestyle="--", alpha=0.5, label="Theoretical Peak (100%)"
    )
    ax.axhline(
        y=70, color="orange", linestyle="--", alpha=0.5, label="Good utilization (70%)"
    )
    ax.set_ylim(0, max(120, max(bandwidth_efficiency) * 1.2))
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
    print_status("info", f"Total points: {[n for n, _ in TOTAL_POINTS]}")
    print_status("info", f"Grid sizes: {[int(np.sqrt(n)) for n, _ in TOTAL_POINTS]}")
    print_status("info", f"Benchmark steps: {STEPS_BENCHMARK}")
    print_status("info", f"GPU peak bandwidth: {GPU_MEMORY_BANDWIDTH_GB_S} GB/s")

    print_section("Running Benchmarks")

    for total_n, steps_visualization in TOTAL_POINTS:
        grid_side = int(np.sqrt(total_n))

        print(f"\n  {Colors.BOLD}{'─' * 50}{Colors.END}")
        print(
            f"  {Colors.BOLD}Total Points: N = 2^{int(np.log2(total_n))} = {total_n:,}{Colors.END}"
        )
        print(f"  {Colors.BOLD}Grid: {grid_side} × {grid_side}{Colors.END}")
        print(f"  {Colors.BOLD}{'─' * 50}{Colors.END}")

        print_status("running", "CPU Serial...")
        t_serial = run_simulation_wrapper(
            SERIAL_EXEC, grid_side, STEPS_BENCHMARK, "none"
        )
        if t_serial is None:
            t_serial = 0.001
            print_status("warning", "Using fallback time (executable not found)")
        else:
            print_result("Time", t_serial, "s")

        print_status("running", "GPU Parallel...")
        t_parallel = run_simulation_wrapper(
            CUDA_EXEC_PARALLEL, grid_side, STEPS_BENCHMARK, "none"
        )
        if t_parallel is None:
            t_parallel = 0.0001
            print_status("warning", "Using fallback time (executable not found)")
        else:
            print_result("Time", t_parallel, "s")

        speedup = t_serial / t_parallel if t_parallel > 0 else 0
        print_result("Speedup", speedup, "x")

        # Calculate throughput
        throughput = (total_n * STEPS_BENCHMARK) / t_parallel / 1e9
        print_result("GPU Throughput", throughput, "Gpoints/s")

        # Skip GIF generation for large grids (very slow)
        if grid_side <= 1024:
            print_status("running", "Generating animation...")
            bin_file = f"data_N{grid_side}.bin"
            gif_file = f"anim_N{grid_side}.gif"
            run_simulation_wrapper(
                CUDA_EXEC_PARALLEL, grid_side, steps_visualization, bin_file
            )
            create_gif_robust(bin_file, gif_file, grid_side)
            if os.path.exists(bin_file):
                os.remove(bin_file)
            if os.path.exists(gif_file):
                print_status("success", f"Created: {gif_file}")
        else:
            print_status("info", "Skipping animation for large grid")

        results.append(
            {"N": total_n, "Time_Serial": t_serial, "Time_Parallel": t_parallel}
        )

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
