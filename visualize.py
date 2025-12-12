import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import struct
import os

INPUT_FILE = "diffusion_data.bin"


def load_data():
    """Wczytuje nagłówek i ramki z pliku binarnego."""
    if not os.path.exists(INPUT_FILE):
        print(
            f"Błąd: Nie znaleziono pliku {INPUT_FILE}. Uruchom najpierw ./diffusion_gpu"
        )
        return None, None, None, None

    with open(INPUT_FILE, "rb") as f:
        header_data = f.read(12)
        if not header_data:
            return None, None, None, None

        N, steps, interval = struct.unpack("iii", header_data)
        print(f"Wczytano nagłówek: N={N}, Steps={steps}, Save Interval={interval}")

        frame_size = N * N * 4
        frames = []

        while True:
            data_chunk = f.read(frame_size)
            if len(data_chunk) != frame_size:
                break

            grid = np.frombuffer(data_chunk, dtype=np.float32).reshape((N, N))
            frames.append(grid)

    return frames, N, steps, interval


def create_animation(frames, N):
    """Tworzy animację z wczytanych klatek."""
    print(f"Tworzenie GIF z {len(frames)} klatek...")

    fig, ax = plt.subplots(figsize=(6, 6))

    im = ax.imshow(frames[0], cmap="inferno", animated=True, vmin=0.0, vmax=1.0)
    plt.colorbar(im, label="Stężenie P(x,y)")
    ax.set_title("Symulacja Dyfuzji 2D (CUDA)")

    def update(frame_idx):
        im.set_array(frames[frame_idx])
        ax.set_title(f"Symulacja Dyfuzji - Klatka {frame_idx}")
        return [im]

    ani = animation.FuncAnimation(
        fig, update, frames=len(frames), interval=50, blit=True
    )

    output_gif = "diffusion_result.gif"
    ani.save(output_gif, writer="pillow", fps=20)
    print(f"Zapisano animację do: {output_gif}")
    plt.show()


if __name__ == "__main__":
    frames, N, steps, interval = load_data()
    if frames:
        create_animation(frames, N)
