
"""
Create Normal-Distribution Doppler IQ CSV Datasets from Real LoRa H5
===================================================================

Purpose
-------
This script reads the original stationary LoRa H5 dataset and creates
new Doppler-class CSV datasets in the SAME interleaved IQ row format:

    I0, Q0, I1, Q1, I2, Q2, ...

Each output CSV row is one packet/frame, and each row contains 16384 float
values just like the original H5 /data row.

Expected original H5 structure:
    /data   shape = (10000, 16384)
    /CFO    shape = (1, 10000)
    /RSS    shape = (1, 10000)
    /label  shape = (1, 10000)

Main changes from older feature-CSV code:
    1. Doppler velocities are sampled from a truncated normal distribution.
    2. Doppler is applied to the IQ samples.
    3. Output class CSVs contain interleaved IQ values, not extracted features.
    4. Metadata is saved separately so the IQ CSV stays easy to reconstruct.

Install:
    pip install numpy pandas h5py

Run:
    python create_lora_doppler_iq_csvs_normal.py
"""

from pathlib import Path
import csv
import json
import time

import numpy as np
import pandas as pd

try:
    import h5py
except ImportError as error:
    raise ImportError("Install h5py first: pip install h5py") from error


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "doppler_iq_csv_outputs_normal"

DEFAULT_FS_HZ = 1_000_000.0
DEFAULT_FC_MHZ = 433.0

EXPECTED_DEVICE_COUNT = 10
EXPECTED_PACKETS_PER_DEVICE = 1000
EXPECTED_TOTAL_PACKETS = EXPECTED_DEVICE_COUNT * EXPECTED_PACKETS_PER_DEVICE

DEFAULT_WRITE_BATCH_PACKETS = 50

DOPPLER_CLASSES = [
    {
        "class_id": 0,
        "class_name": "stationary",
        "velocity_min_kmh": 0.0,
        "velocity_max_kmh": 0.0,
        "velocity_mean_kmh": 0.0,
        "velocity_std_kmh": 0.0,
        "description": "No synthetic motion Doppler. Output IQ is the stationary reference IQ.",
    },
    {
        "class_id": 1,
        "class_name": "very_low",
        "velocity_min_kmh": 5.0,
        "velocity_max_kmh": 15.0,
        "velocity_mean_kmh": 10.0,
        "velocity_std_kmh": 1.5,
        "description": "Very low mobility. Most values stay around 10 km/h.",
    },
    {
        "class_id": 2,
        "class_name": "low",
        "velocity_min_kmh": 25.0,
        "velocity_max_kmh": 35.0,
        "velocity_mean_kmh": 30.0,
        "velocity_std_kmh": 1.5,
        "description": "Low mobility. Most values stay around 30 km/h.",
    },
    {
        "class_id": 3,
        "class_name": "medium",
        "velocity_min_kmh": 70.0,
        "velocity_max_kmh": 90.0,
        "velocity_mean_kmh": 80.0,
        "velocity_std_kmh": 3.0,
        "description": "Medium mobility. Most values stay around 80 km/h.",
    },
    {
        "class_id": 4,
        "class_name": "high",
        "velocity_min_kmh": 120.0,
        "velocity_max_kmh": 160.0,
        "velocity_mean_kmh": 140.0,
        "velocity_std_kmh": 7.0,
        "description": "High mobility. Most values stay around 140 km/h.",
    },
    {
        "class_id": 5,
        "class_name": "very_high",
        "velocity_min_kmh": 200.0,
        "velocity_max_kmh": 260.0,
        "velocity_mean_kmh": 230.0,
        "velocity_std_kmh": 10.0,
        "description": "Very high artificial Doppler stress-test. Most values stay around 230 km/h.",
    },
]


def ask_int(prompt, default):
    text = input(f"{prompt} [default {default}]: ").strip()
    return int(default) if text == "" else int(text)


def ask_float(prompt, default):
    text = input(f"{prompt} [default {default}]: ").strip()
    return float(default) if text == "" else float(text)


def ask_yes_no(prompt, default="n"):
    text = input(f"{prompt} [y/n, default {default}]: ").strip().lower()
    if text == "":
        text = default
    return text == "y"


def find_h5_file():
    h5_files = sorted(list(SCRIPT_DIR.glob("*.h5")) + list(SCRIPT_DIR.glob("*.hdf5")))

    if not h5_files:
        raise FileNotFoundError(
            "No .h5 or .hdf5 file found. Put Dataset_Original.h5 in the same folder as this script."
        )

    print("\n========== H5 Files Found ==========")
    for i, path in enumerate(h5_files, start=1):
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"{i}. {path.name} ({size_mb:.2f} MB)")

    if len(h5_files) == 1:
        print("\nOnly one H5 file found. It will be used automatically.")
        return h5_files[0]

    choice = ask_int("Choose H5 file number", 1)
    return h5_files[choice - 1]


def print_h5_structure(h5_path):
    print("\n========== H5 Structure ==========")
    with h5py.File(h5_path, "r") as f:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"DATASET /{name}  shape={obj.shape}  dtype={obj.dtype}")
            elif isinstance(obj, h5py.Group):
                print(f"GROUP   /{name}")

        f.visititems(visitor)


def load_vector_dataset(f, name):
    if name not in f:
        return None

    arr = np.asarray(f[name])

    if arr.ndim == 2:
        if arr.shape[0] == 1:
            arr = arr[0, :]
        elif arr.shape[1] == 1:
            arr = arr[:, 0]
        else:
            arr = arr.reshape(-1)
    else:
        arr = arr.reshape(-1)

    return arr


def verify_dataset(h5_path):
    print("\n====================================================")
    print(" Dataset Verification")
    print("====================================================")

    with h5py.File(h5_path, "r") as f:
        required = ["data", "CFO", "RSS", "label"]

        for name in required:
            if name not in f:
                raise RuntimeError(f"Required dataset /{name} is missing.")
            print(f"PASS: /{name} exists, shape={f[name].shape}, dtype={f[name].dtype}")

        data_shape = f["data"].shape

        if len(data_shape) != 2:
            raise RuntimeError("/data must be a 2D matrix.")

        number_of_frames = data_shape[0]
        values_per_frame = data_shape[1]

        if values_per_frame % 2 != 0:
            raise RuntimeError("/data second dimension must be even for interleaved IQ.")

        labels = load_vector_dataset(f, "label").astype(int)

        if len(labels) != number_of_frames:
            raise RuntimeError("Label count does not match number of frames in /data.")

        unique_labels, counts = np.unique(labels, return_counts=True)

        distribution = pd.DataFrame({
            "label": unique_labels,
            "packet_count": counts,
        })

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        distribution_path = OUTPUT_DIR / "original_label_distribution.csv"
        distribution.to_csv(distribution_path, index=False)

        print("\nLabel distribution:")
        print(distribution.to_string(index=False))

        has_expected_frames = number_of_frames == EXPECTED_TOTAL_PACKETS
        has_expected_labels = len(unique_labels) == EXPECTED_DEVICE_COUNT
        has_expected_counts = np.all(counts == EXPECTED_PACKETS_PER_DEVICE)

        print("\nChecks:")
        print(f"{'PASS' if has_expected_frames else 'FAIL'}: total frames = {number_of_frames}, expected {EXPECTED_TOTAL_PACKETS}")
        print(f"{'PASS' if has_expected_labels else 'FAIL'}: unique labels = {len(unique_labels)}, expected {EXPECTED_DEVICE_COUNT}")
        print(f"{'PASS' if has_expected_counts else 'FAIL'}: packets per label = expected {EXPECTED_PACKETS_PER_DEVICE}")

        summary = {
            "h5_file": str(h5_path),
            "data_shape": tuple(data_shape),
            "number_of_frames": int(number_of_frames),
            "values_per_frame": int(values_per_frame),
            "complex_samples_per_frame": int(values_per_frame // 2),
            "unique_labels": unique_labels.tolist(),
            "counts": counts.tolist(),
            "expected_total_packets": EXPECTED_TOTAL_PACKETS,
            "expected_device_count": EXPECTED_DEVICE_COUNT,
            "expected_packets_per_device": EXPECTED_PACKETS_PER_DEVICE,
            "overall_pass": bool(has_expected_frames and has_expected_labels and has_expected_counts),
        }

        summary_path = OUTPUT_DIR / "original_dataset_verification_summary.json"
        with open(summary_path, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=4)

        print("\nSaved label distribution:")
        print(distribution_path)
        print("Saved verification summary:")
        print(summary_path)

    return summary


def h5_row_to_complex_iq(row):
    row = np.asarray(row, dtype=np.float32).reshape(-1)

    if len(row) % 2 != 0:
        row = row[:-1]

    I = row[0::2]
    Q = row[1::2]

    return (I + 1j * Q).astype(np.complex64)


def complex_iq_to_interleaved_row(iq):
    iq = np.asarray(iq, dtype=np.complex64).reshape(-1)

    out = np.empty(iq.size * 2, dtype=np.float32)
    out[0::2] = np.real(iq)
    out[1::2] = np.imag(iq)

    return out


def clean_iq_optional(iq, remove_dc=False, normalize=False):
    iq = np.asarray(iq, dtype=np.complex64).reshape(-1)

    mask = np.isfinite(np.real(iq)) & np.isfinite(np.imag(iq))
    iq = iq[mask]

    if len(iq) == 0:
        raise ValueError("No valid IQ samples after cleaning.")

    if remove_dc:
        iq = iq - np.mean(iq)

    if normalize:
        rms = np.sqrt(np.mean(np.abs(iq) ** 2))
        if rms > 0:
            iq = iq / rms

    return iq.astype(np.complex64)


def kmh_to_mps(velocity_kmh):
    return velocity_kmh * 1000.0 / 3600.0


def calculate_doppler_hz_from_velocity(velocity_kmh, fc_hz):
    c = 299_792_458.0
    velocity_mps = kmh_to_mps(velocity_kmh)
    return (velocity_mps / c) * fc_hz


def apply_doppler(iq, fs_hz, fd_hz):
    n = np.arange(len(iq), dtype=np.float64)
    rotator = np.exp(1j * 2 * np.pi * fd_hz * n / fs_hz)
    return (iq * rotator).astype(np.complex64)


def sample_truncated_normal(rng, mean, std, low, high, size):
    if size <= 0:
        return np.array([], dtype=np.float64)

    if std <= 0 or low == high:
        return np.full(size, mean, dtype=np.float64)

    samples = []

    while len(samples) < size:
        remaining = size - len(samples)
        candidate = rng.normal(loc=mean, scale=std, size=max(remaining * 4, 1000))
        candidate = candidate[(candidate >= low) & (candidate <= high)]

        if len(candidate) > 0:
            samples.extend(candidate[:remaining].tolist())

    return np.asarray(samples, dtype=np.float64)


def sample_direction_signs(rng, size, direction_mode):
    if direction_mode == "towards":
        return np.ones(size, dtype=int)

    if direction_mode == "away":
        return -np.ones(size, dtype=int)

    if direction_mode == "mixed":
        return rng.choice(np.array([-1, 1], dtype=int), size=size, replace=True)

    if direction_mode == "balanced":
        signs = np.ones(size, dtype=int)
        signs[: size // 2] = -1
        rng.shuffle(signs)
        return signs

    raise ValueError("direction_mode must be mixed, balanced, towards, or away.")


def build_class_doppler_table(class_cfg, number_of_packets, rng, fc_hz, direction_mode):
    class_name = class_cfg["class_name"]

    vmin = class_cfg["velocity_min_kmh"]
    vmax = class_cfg["velocity_max_kmh"]
    mean = class_cfg["velocity_mean_kmh"]
    std = class_cfg["velocity_std_kmh"]

    velocities = sample_truncated_normal(
        rng=rng,
        mean=mean,
        std=std,
        low=vmin,
        high=vmax,
        size=number_of_packets,
    )

    if class_name == "stationary":
        signs = np.zeros(number_of_packets, dtype=int)
    else:
        signs = sample_direction_signs(
            rng=rng,
            size=number_of_packets,
            direction_mode=direction_mode,
        )

    fd_abs = calculate_doppler_hz_from_velocity(velocities, fc_hz)
    fd_signed = fd_abs * signs

    direction_labels = []
    for s in signs:
        if s > 0:
            direction_labels.append("towards")
        elif s < 0:
            direction_labels.append("away")
        else:
            direction_labels.append("stationary")

    table = pd.DataFrame({
        "class_id": class_cfg["class_id"],
        "class_name": class_name,
        "velocity_min_kmh": vmin,
        "velocity_max_kmh": vmax,
        "velocity_mean_kmh": mean,
        "velocity_std_kmh": std,
        "sampled_velocity_kmh": velocities,
        "sampled_velocity_mps": kmh_to_mps(velocities),
        "direction": direction_labels,
        "direction_sign": signs,
        "fd_abs_hz": fd_abs,
        "fd_signed_hz": fd_signed,
    })

    return table


def select_frame_indices(labels, packets_per_device, rng, shuffle_output):
    labels = np.asarray(labels).astype(int)
    selected = []

    for label in sorted(np.unique(labels)):
        indices = np.where(labels == label)[0]

        if packets_per_device > len(indices):
            raise ValueError(
                f"Requested {packets_per_device} packets for device label {label}, "
                f"but only {len(indices)} are available."
            )

        if packets_per_device == len(indices):
            chosen = indices
        else:
            chosen = rng.choice(indices, size=packets_per_device, replace=False)

        selected.extend(chosen.tolist())

    selected = np.asarray(selected, dtype=int)

    if shuffle_output:
        rng.shuffle(selected)

    return selected


def make_iq_header(values_per_frame):
    return [f"iq_{i:05d}" for i in range(values_per_frame)]


def write_iq_batch(csv_path, rows, header, write_header):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if write_header:
            writer.writerow(header)

        writer.writerows(rows)


def describe_doppler_classes(fc_hz):
    rows = []

    for cfg in DOPPLER_CLASSES:
        fd_min = calculate_doppler_hz_from_velocity(cfg["velocity_min_kmh"], fc_hz)
        fd_max = calculate_doppler_hz_from_velocity(cfg["velocity_max_kmh"], fc_hz)
        fd_mean = calculate_doppler_hz_from_velocity(cfg["velocity_mean_kmh"], fc_hz)
        fd_std = calculate_doppler_hz_from_velocity(cfg["velocity_std_kmh"], fc_hz)

        rows.append({
            **cfg,
            "fd_min_hz": float(fd_min),
            "fd_max_hz": float(fd_max),
            "fd_mean_hz": float(fd_mean),
            "fd_std_hz": float(fd_std),
        })

    df = pd.DataFrame(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plan_path = OUTPUT_DIR / "doppler_class_plan_normal_distribution.csv"
    df.to_csv(plan_path, index=False)

    print("\n====================================================")
    print(" Doppler Class Plan With Normal Distribution")
    print("====================================================")
    print(df[[
        "class_id",
        "class_name",
        "velocity_min_kmh",
        "velocity_max_kmh",
        "velocity_mean_kmh",
        "velocity_std_kmh",
        "fd_min_hz",
        "fd_max_hz",
        "fd_mean_hz",
        "fd_std_hz",
    ]].to_string(index=False))

    print("\nSaved class plan:")
    print(plan_path)

    return df


def create_class_iq_csvs(
    h5_path,
    fs_hz,
    fc_hz,
    packets_per_device_per_class,
    direction_mode,
    remove_dc,
    normalize,
    shuffle_output,
    write_batch_packets,
    random_seed,
):
    rng = np.random.default_rng(random_seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_metadata_paths = []
    all_summary_rows = []

    with h5py.File(h5_path, "r") as f:
        data = f["data"]
        labels = load_vector_dataset(f, "label").astype(int)
        rss = load_vector_dataset(f, "RSS")
        cfo = load_vector_dataset(f, "CFO")

        number_of_frames, values_per_frame = data.shape

        if values_per_frame % 2 != 0:
            raise RuntimeError("values_per_frame must be even for interleaved IQ output.")

        selected_indices = select_frame_indices(
            labels=labels,
            packets_per_device=packets_per_device_per_class,
            rng=rng,
            shuffle_output=shuffle_output,
        )

        packets_per_class = len(selected_indices)
        iq_header = make_iq_header(values_per_frame)

        print("\n====================================================")
        print(" Output Settings")
        print("====================================================")
        print("Packets per device per class:", packets_per_device_per_class)
        print("Packets per class:", packets_per_class)
        print("Number of Doppler classes:", len(DOPPLER_CLASSES))
        print("Total output packets:", packets_per_class * len(DOPPLER_CLASSES))
        print("Values per IQ row:", values_per_frame)
        print("Direction mode:", direction_mode)
        print("Output IQ format: one row per packet, interleaved I0,Q0,I1,Q1,...")
        print("\nWARNING:")
        print("Full CSV output can be very large.")
        print("If using 1000 packets/device/class, each class CSV has 10000 rows x 16384 IQ columns.")

        for class_cfg in DOPPLER_CLASSES:
            class_name = class_cfg["class_name"]
            class_id = class_cfg["class_id"]

            print("\n====================================================")
            print(f"Creating IQ CSV for class: {class_name}")
            print("====================================================")

            class_dir = OUTPUT_DIR / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            iq_csv_path = class_dir / f"{class_name}_iq_interleaved.csv"
            metadata_csv_path = class_dir / f"{class_name}_metadata.csv"
            summary_json_path = class_dir / f"{class_name}_summary.json"

            for old_path in [iq_csv_path, metadata_csv_path]:
                if old_path.exists():
                    old_path.unlink()

            doppler_table = build_class_doppler_table(
                class_cfg=class_cfg,
                number_of_packets=packets_per_class,
                rng=rng,
                fc_hz=fc_hz,
                direction_mode=direction_mode,
            )

            metadata_rows = []
            iq_rows_buffer = []
            write_header = True
            start_time = time.time()

            for output_row_index, frame_index in enumerate(selected_indices):
                row = np.asarray(data[frame_index, :], dtype=np.float32).reshape(-1)

                iq_before = h5_row_to_complex_iq(row)
                iq_before = clean_iq_optional(
                    iq_before,
                    remove_dc=remove_dc,
                    normalize=normalize,
                )

                fd_signed_hz = float(doppler_table.loc[output_row_index, "fd_signed_hz"])

                iq_after = apply_doppler(
                    iq=iq_before,
                    fs_hz=fs_hz,
                    fd_hz=fd_signed_hz,
                )

                out_interleaved = complex_iq_to_interleaved_row(iq_after)

                if len(out_interleaved) != values_per_frame:
                    raise RuntimeError(
                        f"Output IQ row length mismatch. Expected {values_per_frame}, got {len(out_interleaved)}."
                    )

                iq_rows_buffer.append(out_interleaved)

                meta_row = {
                    "output_row_index": int(output_row_index),
                    "original_frame_index": int(frame_index),
                    "original_device_label": int(labels[frame_index]),
                    "RSS": None if rss is None else float(rss[frame_index]),
                    "CFO": None if cfo is None else float(cfo[frame_index]),
                    "fs_hz": float(fs_hz),
                    "fc_hz": float(fc_hz),
                    "fc_mhz": float(fc_hz / 1e6),
                    "class_id": int(class_id),
                    "class_name": class_name,
                    "velocity_min_kmh": float(class_cfg["velocity_min_kmh"]),
                    "velocity_max_kmh": float(class_cfg["velocity_max_kmh"]),
                    "velocity_mean_kmh": float(class_cfg["velocity_mean_kmh"]),
                    "velocity_std_kmh": float(class_cfg["velocity_std_kmh"]),
                    "sampled_velocity_kmh": float(doppler_table.loc[output_row_index, "sampled_velocity_kmh"]),
                    "sampled_velocity_mps": float(doppler_table.loc[output_row_index, "sampled_velocity_mps"]),
                    "direction": str(doppler_table.loc[output_row_index, "direction"]),
                    "direction_sign": int(doppler_table.loc[output_row_index, "direction_sign"]),
                    "fd_abs_hz": float(doppler_table.loc[output_row_index, "fd_abs_hz"]),
                    "fd_signed_hz": fd_signed_hz,
                }

                metadata_rows.append(meta_row)

                if len(iq_rows_buffer) >= write_batch_packets:
                    write_iq_batch(
                        csv_path=iq_csv_path,
                        rows=np.asarray(iq_rows_buffer, dtype=np.float32),
                        header=iq_header,
                        write_header=write_header,
                    )
                    write_header = False
                    iq_rows_buffer = []

                if (output_row_index + 1) % 250 == 0:
                    elapsed = time.time() - start_time
                    print(
                        f"Processed {output_row_index + 1}/{packets_per_class} packets "
                        f"for {class_name} in {elapsed:.1f} s"
                    )

            if iq_rows_buffer:
                write_iq_batch(
                    csv_path=iq_csv_path,
                    rows=np.asarray(iq_rows_buffer, dtype=np.float32),
                    header=iq_header,
                    write_header=write_header,
                )

            metadata_df = pd.DataFrame(metadata_rows)
            metadata_df.to_csv(metadata_csv_path, index=False)
            all_metadata_paths.append(metadata_csv_path)

            velocity_stats = {
                "class_id": int(class_id),
                "class_name": class_name,
                "packets": int(packets_per_class),
                "iq_csv": str(iq_csv_path),
                "metadata_csv": str(metadata_csv_path),
                "velocity_min_sampled_kmh": float(metadata_df["sampled_velocity_kmh"].min()),
                "velocity_max_sampled_kmh": float(metadata_df["sampled_velocity_kmh"].max()),
                "velocity_mean_sampled_kmh": float(metadata_df["sampled_velocity_kmh"].mean()),
                "velocity_std_sampled_kmh": float(metadata_df["sampled_velocity_kmh"].std(ddof=0)),
                "fd_min_sampled_hz": float(metadata_df["fd_signed_hz"].min()),
                "fd_max_sampled_hz": float(metadata_df["fd_signed_hz"].max()),
                "fd_abs_mean_sampled_hz": float(metadata_df["fd_abs_hz"].mean()),
                "direction_counts": metadata_df["direction"].value_counts().to_dict(),
                "iq_rows": int(packets_per_class),
                "iq_columns": int(values_per_frame),
                "iq_format": "interleaved I0,Q0,I1,Q1,...",
            }

            with open(summary_json_path, "w", encoding="utf-8") as fp:
                json.dump(velocity_stats, fp, indent=4)

            all_summary_rows.append(velocity_stats)

            print("\nSaved IQ CSV:")
            print(iq_csv_path)
            print("Saved metadata CSV:")
            print(metadata_csv_path)
            print("Saved class summary:")
            print(summary_json_path)

        combined_metadata_path = OUTPUT_DIR / "all_classes_metadata.csv"
        first = True

        for path in all_metadata_paths:
            df = pd.read_csv(path)
            df.to_csv(combined_metadata_path, mode="a", header=first, index=False)
            first = False

        summary_df = pd.DataFrame(all_summary_rows)
        summary_csv_path = OUTPUT_DIR / "all_classes_summary.csv"
        summary_df.to_csv(summary_csv_path, index=False)

        print("\n====================================================")
        print(" Dataset Creation Complete")
        print("====================================================")
        print("Combined metadata:")
        print(combined_metadata_path)
        print("All class summary:")
        print(summary_csv_path)
        print("Main output folder:")
        print(OUTPUT_DIR)


def main():
    print("\n====================================================")
    print(" Normal-Distribution Doppler IQ CSV Generator")
    print("====================================================")

    print("\nProject folder:")
    print(SCRIPT_DIR)

    h5_path = find_h5_file()
    print_h5_structure(h5_path)
    verify_dataset(h5_path)

    fs_hz = ask_float("Enter sample rate fs in Hz", DEFAULT_FS_HZ)
    fc_mhz = ask_float("Enter carrier frequency fc in MHz", DEFAULT_FC_MHZ)
    fc_hz = fc_mhz * 1e6

    describe_doppler_classes(fc_hz)

    print("\n====================================================")
    print(" Packet Count Settings")
    print("====================================================")
    print("Use 1000 to use all original packets from each device.")
    print("That will create 10000 packets per class.")
    print("For a fast test run, use 10 or 20 first.")

    packets_per_device_per_class = ask_int(
        "Packets per device per Doppler class",
        EXPECTED_PACKETS_PER_DEVICE,
    )

    print("\nDirection mode options:")
    print("mixed     = random towards/away")
    print("balanced  = equal towards/away approximately")
    print("towards   = positive Doppler only")
    print("away      = negative Doppler only")

    direction_mode = input("Direction mode [default balanced]: ").strip().lower()
    if direction_mode == "":
        direction_mode = "balanced"

    if direction_mode not in ["mixed", "balanced", "towards", "away"]:
        raise ValueError("Invalid direction mode.")

    print("\nCleaning options:")
    print("Default is no cleaning because the output should preserve original IQ style.")
    print("Use DC removal/normalization only if you intentionally want cleaned IQ outputs.")

    remove_dc = ask_yes_no("Remove DC offset before applying Doppler?", "n")
    normalize = ask_yes_no("Normalize IQ RMS magnitude before applying Doppler?", "n")
    shuffle_output = ask_yes_no("Shuffle packet order in each output CSV?", "n")

    write_batch_packets = ask_int("CSV write batch size in packets", DEFAULT_WRITE_BATCH_PACKETS)
    random_seed = ask_int("Random seed", 42)

    create_class_iq_csvs(
        h5_path=h5_path,
        fs_hz=fs_hz,
        fc_hz=fc_hz,
        packets_per_device_per_class=packets_per_device_per_class,
        direction_mode=direction_mode,
        remove_dc=remove_dc,
        normalize=normalize,
        shuffle_output=shuffle_output,
        write_batch_packets=write_batch_packets,
        random_seed=random_seed,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\nERROR:")
        print(e)

        print("\nTroubleshooting:")
        print("1. Put this script beside Dataset_Original.h5.")
        print("2. Expected datasets: /data, /CFO, /RSS, /label.")
        print("3. Expected /data shape: (10000, 16384).")
        print("4. Output IQ CSVs can be very large if you use all packets.")
        print("5. Install dependencies: pip install numpy pandas h5py")
