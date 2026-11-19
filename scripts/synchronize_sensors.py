#!/usr/bin/env python3

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# -----//----- 1. Пути и параметры -----//-----
ROOT = Path(__file__).resolve().parents[1]
IMU_PATH = ROOT / "results" / "IMU" / "imu_raw.csv"
OUTPUT_DIR = ROOT / "results" / "IMU"
GNSS_PATHS = {
    "GNSS1": ROOT / "results" / "GNSS" / "gnss_one.csv",
    "GNSS2": ROOT / "results" / "GNSS" / "gnss_two.csv",
}
VO_PATHS = {
    "ORB": ROOT / "results" / "VO" / "ORB" / "orb_tum.txt",
    "DSO": ROOT / "results" / "VO" / "DSO" / "dso_tum.txt",
}
CAMERA_TIMES_PATH = ROOT / "calib" / "times.txt"
MAX_NEAREST_OFFSET = 0.11  # Немного больше половины периода камеры/ГНСС (0,1 с).

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 18,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
})


def load_csv(path):
    """Читает числовой CSV и сохраняет имена столбцов."""
    return np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def normalize_quaternion(quaternion):
    """Нормирует кватернионы и выбирает единый знак для устранения скачков q/-q."""
    quaternion = np.asarray(quaternion, dtype=float)
    quaternion = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if quaternion.ndim == 1:
        return -quaternion if quaternion[-1] < 0 else quaternion
    quaternion[quaternion[:, -1] < 0] *= -1
    return quaternion


def slerp(q0, q1, alpha):
    """Сферическая интерполяция ориентации между двумя кватернионами."""
    q0 = normalize_quaternion(q0)
    q1 = normalize_quaternion(q1)
    dot = np.clip(np.sum(q0 * q1, axis=-1), -1.0, 1.0)
    q1 = np.where((dot < 0.0)[:, None], -q1, q1)
    dot = np.abs(dot)
    linear = dot > 0.9995
    angle = np.arccos(np.clip(dot, 0.0, 1.0))
    sine = np.sin(angle)
    safe_sine = np.where(sine > 1e-12, sine, 1.0)
    left = np.sin((1.0 - alpha) * angle) / safe_sine
    right = np.sin(alpha * angle) / safe_sine
    result = left[:, None] * q0 + right[:, None] * q1
    result[linear] = (1.0 - alpha[linear, None]) * q0[linear] + alpha[linear, None] * q1[linear]
    return normalize_quaternion(result)


def nearest_indices(reference_times, source_times):
    """Индекс ближайшего измерения и его смещение относительно опорной метки."""
    right = np.searchsorted(source_times, reference_times)
    right = np.clip(right, 1, len(source_times) - 1)
    left = right - 1
    choose_left = np.abs(source_times[left] - reference_times) <= np.abs(source_times[right] - reference_times)
    indices = np.where(choose_left, left, right)
    return indices, source_times[indices] - reference_times


# -----//----- 2. IMU на опорной сетке ГНСС -----//-----
def interpolate_imu_at_gnss(imu, reference_times, receiver, output_dir):
    """Интерполирует непрерывные поля IMU между двумя соседними отсчётами."""
    imu_times = imu["timestamp"]
    mask = (reference_times >= imu_times[0]) & (reference_times <= imu_times[-1])
    selected_times = reference_times[mask]
    right = np.searchsorted(imu_times, selected_times)
    right = np.clip(right, 1, len(imu_times) - 1)
    left = right - 1
    t0, t1 = imu_times[left], imu_times[right]
    alpha = (selected_times - t0) / (t1 - t0)

    gyro_columns = ["angular_velocity_x", "angular_velocity_y", "angular_velocity_z"]
    accel_columns = ["linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z"]
    quaternion_columns = ["orientation_x", "orientation_y", "orientation_z", "orientation_w"]
    gyro0 = np.column_stack([imu[name][left] for name in gyro_columns])
    gyro1 = np.column_stack([imu[name][right] for name in gyro_columns])
    accel0 = np.column_stack([imu[name][left] for name in accel_columns])
    accel1 = np.column_stack([imu[name][right] for name in accel_columns])
    q0 = np.column_stack([imu[name][left] for name in quaternion_columns])
    q1 = np.column_stack([imu[name][right] for name in quaternion_columns])
    gyro = (1.0 - alpha[:, None]) * gyro0 + alpha[:, None] * gyro1
    accel = (1.0 - alpha[:, None]) * accel0 + alpha[:, None] * accel1
    quaternion = slerp(q0, q1, alpha)

    path = output_dir / f"imu_at_{receiver.lower()}.csv"
    fields = [
        "gnss_timestamp", "imu_timestamp_left", "imu_timestamp_right",
        "interpolation_gap", "interpolation_alpha",
        *quaternion_columns, *gyro_columns, *accel_columns,
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, timestamp in enumerate(selected_times):
            row = {
                "gnss_timestamp": f"{timestamp:.9f}",
                "imu_timestamp_left": f"{t0[index]:.9f}",
                "imu_timestamp_right": f"{t1[index]:.9f}",
                "interpolation_gap": f"{t1[index] - t0[index]:.9f}",
                "interpolation_alpha": alpha[index],
            }
            for name, value in zip(quaternion_columns, quaternion[index]):
                row[name] = f"{value:.12f}"
            for name, value in zip(gyro_columns + accel_columns, np.r_[gyro[index], accel[index]]):
                row[name] = f"{value:.12f}"
            writer.writerow(row)

    print(
        f"{receiver}: {len(selected_times)} опорных меток, "
        f"интервал IMU max={np.max(t1 - t0) * 1000:.3f} мс; сохранено {path.name}"
    )
    return selected_times, t1 - t0


# -----//----- 3. Камера и VO без интерполяции -----//-----
def save_nearest_alignment(reference_sets, camera_times, vo_sets, output_dir):
    """Сохраняет ближайшие кадры/позы и фактическую ошибку синхронизации."""
    camera_path = output_dir / "camera_at_gnss.csv"
    with camera_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["receiver", "gnss_timestamp", "camera_index", "camera_timestamp", "camera_minus_gnss"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for receiver, times in reference_sets.items():
            indices, offsets = nearest_indices(times, camera_times)
            accepted = np.abs(offsets) <= MAX_NEAREST_OFFSET
            for time, index, offset, valid in zip(times, indices, offsets, accepted):
                if not valid:
                    continue
                writer.writerow({
                    "receiver": receiver,
                    "gnss_timestamp": f"{time:.9f}",
                    "camera_index": index,
                    "camera_timestamp": f"{camera_times[index]:.9f}",
                    "camera_minus_gnss": f"{offset:.9f}",
                })
            print(
                f"{receiver}–камера: {accepted.sum()}/{len(times)} пар, "
                f"|dt| median={np.median(np.abs(offsets)) * 1000:.3f} мс, "
                f"max={np.max(np.abs(offsets)) * 1000:.3f} мс"
            )

    vo_path = output_dir / "vo_at_gnss.csv"
    with vo_path.open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "method", "receiver", "gnss_timestamp", "vo_timestamp", "vo_minus_gnss",
            "tx", "ty", "tz", "qx", "qy", "qz", "qw",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method, samples in vo_sets.items():
            vo_times = samples[:, 0]
            for receiver, times in reference_sets.items():
                indices, offsets = nearest_indices(times, vo_times)
                accepted = np.abs(offsets) <= MAX_NEAREST_OFFSET
                for time, index, offset, valid in zip(times, indices, offsets, accepted):
                    if not valid:
                        continue
                    row = dict(zip(fields[5:], samples[index, 1:]))
                    row.update({
                        "method": method,
                        "receiver": receiver,
                        "gnss_timestamp": f"{time:.9f}",
                        "vo_timestamp": f"{vo_times[index]:.9f}",
                        "vo_minus_gnss": f"{offset:.9f}",
                    })
                    writer.writerow(row)
                print(
                    f"{receiver}–{method}: {accepted.sum()}/{len(times)} пар, "
                    f"|dt| median={np.median(np.abs(offsets)) * 1000:.3f} мс, "
                    f"max={np.max(np.abs(offsets)) * 1000:.3f} мс"
                )


# -----//----- 4. Диагностические графики -----//-----
def save_time_plot(imu, reference_sets, interpolation_gaps, output_dir):
    """Показывает реальные периоды IMU и временные смещения кадров."""
    imu_times = imu["timestamp"]
    relative_imu = imu_times - imu_times[0]
    camera_times = np.loadtxt(CAMERA_TIMES_PATH)
    figure, axes = plt.subplots(3, 1, figsize=(14, 13))
    axes[0].plot(relative_imu[1:], np.diff(imu_times) * 1000, linewidth=0.6)
    axes[0].set(title="Период измерений БИНС", xlabel="Время от первого измерения БИНС, с", ylabel="Период, мс")

    for receiver, times in reference_sets.items():
        gaps_ms = interpolation_gaps[receiver] * 1000
        axes[1].plot(times - imu_times[0], gaps_ms, linewidth=0.7, label=receiver)
    axes[1].set(title="Интервал интерполяции БИНС на метках ГНСС", xlabel="Время от первого измерения БИНС, с", ylabel="Интервал, мс")
    axes[1].legend()

    for receiver, times in reference_sets.items():
        _, offsets = nearest_indices(times, camera_times)
        axes[2].plot(times - imu_times[0], offsets * 1000, ".", markersize=2, label=receiver)
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set(title="Смещение ближайшего кадра относительно ГНСС", xlabel="Время от первого измерения БИНС, с", ylabel="Камера − ГНСС, мс")
    axes[2].legend()
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    path = output_dir / "time_alignment.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    print(f"Сохранено: {path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    imu = load_csv(IMU_PATH)
    camera_times = np.loadtxt(CAMERA_TIMES_PATH)
    vo_sets = {method: np.loadtxt(path) for method, path in VO_PATHS.items()}
    if not np.all(np.diff(imu["timestamp"]) > 0):
        raise RuntimeError("Временные метки IMU не отсортированы")

    reference_sets = {}
    interpolation_gaps = {}
    for receiver, path in GNSS_PATHS.items():
        gnss = load_csv(path)
        times, gaps = interpolate_imu_at_gnss(imu, gnss["timestamp"], receiver, OUTPUT_DIR)
        reference_sets[receiver] = times
        interpolation_gaps[receiver] = gaps

    save_nearest_alignment(reference_sets, camera_times, vo_sets, OUTPUT_DIR)
    save_time_plot(imu, reference_sets, interpolation_gaps, OUTPUT_DIR)

    print("\nОбщие интервалы по header.stamp, Unix seconds:")
    print(f"IMU:    {imu['timestamp'][0]:.9f} ... {imu['timestamp'][-1]:.9f}")
    print(f"Камера: {camera_times[0]:.9f} ... {camera_times[-1]:.9f}")
    for method, samples in vo_sets.items():
        print(f"{method}:    {samples[0, 0]:.9f} ... {samples[-1, 0]:.9f}")


if __name__ == "__main__":
    main()
