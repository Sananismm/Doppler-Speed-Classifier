import csv
import json
import os
from pathlib import Path
import shutil

import h5py
import numpy as np

from lora_speed_config import SPEED_CLASSES


# Keep Matplotlib cache files inside the project workspace.
PROJECT_DIR = Path(__file__).resolve().parent
MPL_CONFIG_DIR = PROJECT_DIR / ".matplotlib"
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Paths
# ============================================================

H5_FILE = PROJECT_DIR / "Dataset_Original.h5"
DATASET_DIR = PROJECT_DIR / "speed_spectrogram_dataset"
METADATA_CSV = DATASET_DIR / "metadata.csv"
METADATA_JSON = DATASET_DIR / "metadata.json"


# ============================================================
# Signal settings
# ============================================================

FS_HZ = 1_000_000
FC_HZ = 862.5e6
C = 299_792_458.0

NUM_FRAMES = 1000
DOPPLER_SCALE = 5000
RANDOM_SEED = 42
CLEAR_OUTPUT = True


# ============================================================
# Helper functions
# ============================================================

def kmh_to_mps(velocity_kmh):
    return velocity_kmh * 1000.0 / 3600.0


def calculate_doppler(velocity_mps, fc_hz):
    return (velocity_mps / C) * fc_hz


def apply_doppler(iq, fs_hz, fd_hz):
    n = np.arange(len(iq), dtype=np.float64)
    rotator = np.exp(1j * 2 * np.pi * fd_hz * n / fs_hz)
    return iq * rotator


def clean_iq(iq):
    iq = np.asarray(iq, dtype=np.complex64)

    mask = np.isfinite(np.real(iq)) & np.isfinite(np.imag(iq))
    iq = iq[mask]

    iq = iq - np.mean(iq)

    rms = np.sqrt(np.mean(np.abs(iq) ** 2))
    if rms > 0:
        iq = iq / rms

    return iq


def row_to_iq(row):
    row = np.asarray(row).reshape(-1)

    if len(row) % 2 != 0:
        row = row[:-1]

    i_samples = row[0::2].astype(np.float32)
    q_samples = row[1::2].astype(np.float32)

    return (i_samples + 1j * q_samples).astype(np.complex64)


def sample_velocity_kmh(speed_class, rng):
    if speed_class.min_kmh == 0 and speed_class.max_kmh == 0:
        return 0.0

    return float(rng.uniform(speed_class.min_kmh, speed_class.max_kmh))


def sample_direction_sign(speed_class, rng):
    if speed_class.min_kmh == 0 and speed_class.max_kmh == 0:
        return 0

    return int(rng.choice([-1, 1]))


def save_spectrogram_image(iq, output_path, fs_hz):
    nfft = 512
    hop = 128

    if len(iq) < nfft:
        return False

    window = np.hanning(nfft)
    frames = []

    for start in range(0, len(iq) - nfft, hop):
        segment = iq[start:start + nfft] * window
        spec = np.fft.fftshift(np.fft.fft(segment, nfft))
        frames.append(spec)

    s_matrix = np.array(frames).T
    s_db = 20 * np.log10(np.abs(s_matrix) + 1e-12)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(4, 4))
    plt.imshow(s_db, aspect="auto", origin="lower", cmap="viridis")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(output_path, dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close()

    return True


def reset_output_dir():
    if DATASET_DIR.exists():
        if DATASET_DIR.name != "speed_spectrogram_dataset":
            raise RuntimeError(f"Refusing to clear unexpected folder: {DATASET_DIR}")
        shutil.rmtree(DATASET_DIR)

    for speed_class in SPEED_CLASSES:
        (DATASET_DIR / speed_class.name).mkdir(parents=True, exist_ok=True)


def write_dataset_metadata():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "fs_hz": FS_HZ,
        "fc_hz": FC_HZ,
        "doppler_scale": DOPPLER_SCALE,
        "random_seed": RANDOM_SEED,
        "num_frames": NUM_FRAMES,
        "classes": [
            {
                "name": speed_class.name,
                "label": speed_class.label,
                "min_kmh": speed_class.min_kmh,
                "max_kmh": speed_class.max_kmh,
            }
            for speed_class in SPEED_CLASSES
        ],
    }

    with METADATA_JSON.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


# ============================================================
# Main
# ============================================================

def main():
    print("Generating six-class speed spectrogram dataset...")

    if not H5_FILE.exists():
        raise FileNotFoundError(f"H5 file not found: {H5_FILE}")

    if CLEAR_OUTPUT:
        reset_output_dir()
    else:
        for speed_class in SPEED_CLASSES:
            (DATASET_DIR / speed_class.name).mkdir(parents=True, exist_ok=True)

    write_dataset_metadata()
    rng = np.random.default_rng(RANDOM_SEED)

    with h5py.File(H5_FILE, "r") as f:
        if "data" not in f:
            raise RuntimeError("Expected /data inside H5 file.")

        data = f["data"]
        total_frames = data.shape[0]
        frames_to_use = min(NUM_FRAMES, total_frames)

        print(f"Total frames: {total_frames}")
        print(f"Frames used per class: {frames_to_use}")
        print(f"Classes: {', '.join(speed_class.label for speed_class in SPEED_CLASSES)}")

        with METADATA_CSV.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "image_path",
                    "class_name",
                    "label",
                    "source_frame",
                    "velocity_kmh",
                    "direction_sign",
                    "physical_fd_hz",
                    "applied_fd_hz",
                ],
            )
            writer.writeheader()

            for frame_index in range(frames_to_use):
                row = data[frame_index, :]
                iq_raw = row_to_iq(row)
                iq_clean = clean_iq(iq_raw)

                for speed_class in SPEED_CLASSES:
                    velocity_kmh = sample_velocity_kmh(speed_class, rng)
                    direction_sign = sample_direction_sign(speed_class, rng)
                    velocity_mps = kmh_to_mps(velocity_kmh)
                    physical_fd = calculate_doppler(velocity_mps, FC_HZ)
                    applied_fd = direction_sign * physical_fd * DOPPLER_SCALE

                    if direction_sign == 0:
                        iq_shifted = iq_clean
                    else:
                        iq_shifted = apply_doppler(iq_clean, FS_HZ, applied_fd)

                    output_path = (
                        DATASET_DIR
                        / speed_class.name
                        / f"frame_{frame_index:04d}.png"
                    )

                    saved = save_spectrogram_image(iq_shifted, output_path, FS_HZ)
                    if not saved:
                        continue

                    writer.writerow(
                        {
                            "image_path": output_path.relative_to(DATASET_DIR),
                            "class_name": speed_class.name,
                            "label": speed_class.label,
                            "source_frame": frame_index,
                            "velocity_kmh": f"{velocity_kmh:.6f}",
                            "direction_sign": direction_sign,
                            "physical_fd_hz": f"{physical_fd:.6f}",
                            "applied_fd_hz": f"{applied_fd:.6f}",
                        }
                    )

                if frame_index % 50 == 0:
                    print(f"Processed frame {frame_index}/{frames_to_use}")

    print("Speed spectrogram dataset complete.")
    print(f"Images saved in: {DATASET_DIR}")
    print(f"Sample metadata saved at: {METADATA_CSV}")


if __name__ == "__main__":
    main()
