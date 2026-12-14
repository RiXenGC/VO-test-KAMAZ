#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
from sensor_msgs.msg import Imu


# -----//----- Названия столбцов CSV -----//-----
COVARIANCE_NAMES = [
    f"{group}_covariance_{index}"
    for group in ("orientation", "angular_velocity", "linear_acceleration")
    for index in range(9)
]
FIELDNAMES = [
    "timestamp_ns", "timestamp", "bag_timestamp_ns", "frame_id",
    "orientation_x", "orientation_y", "orientation_z", "orientation_w",
    *COVARIANCE_NAMES[:9],
    "angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
    *COVARIANCE_NAMES[9:18],
    "linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z",
    *COVARIANCE_NAMES[18:],
]


def vector_values(vector):
    """Возвращает три компоненты geometry_msgs/Vector3."""
    return [vector.x, vector.y, vector.z]


def main():
    # -----//----- 1. Параметры запуска -----//-----
    parser = argparse.ArgumentParser(
        description="Экспорт sensor_msgs/Imu из ROS 2 bag в CSV без фильтрации"
    )
    parser.add_argument("bag", type=Path, help="Каталог bag с metadata.yaml")
    parser.add_argument("--topic", default="/imu/data")
    parser.add_argument("--output", type=Path, default=Path("results/IMU/imu_raw.csv"))
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Файл уже существует: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # -----//----- 2. Читаем только топик БИНС -----//-----
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(args.bag), storage_id="sqlite3"),
        ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    reader.set_filter(StorageFilter(topics=[args.topic]))

    timestamps_ns = []
    bag_timestamps_ns = []
    frame_ids = set()
    zero_orientation_covariance = 0
    zero_gyro_covariance = 0
    zero_accel_covariance = 0

    # -----//----- 3. Сохраняем исходные измерения -----//-----
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()

        while reader.has_next():
            _, serialized, bag_timestamp_ns = reader.read_next()
            message = deserialize_message(serialized, Imu)
            timestamp_ns = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
            if timestamp_ns == 0:
                raise RuntimeError("Обнаружена нулевая метка header.stamp")
            if timestamps_ns and timestamp_ns <= timestamps_ns[-1]:
                raise RuntimeError("Метки header.stamp не образуют строго возрастающую последовательность")

            orientation = message.orientation
            gyro = message.angular_velocity
            accel = message.linear_acceleration
            orientation_covariance = list(message.orientation_covariance)
            gyro_covariance = list(message.angular_velocity_covariance)
            accel_covariance = list(message.linear_acceleration_covariance)
            values = [
                orientation.x, orientation.y, orientation.z, orientation.w,
                *vector_values(gyro), *vector_values(accel),
                *orientation_covariance, *gyro_covariance, *accel_covariance,
            ]
            if not np.isfinite(values).all():
                raise RuntimeError(f"Нечисленное измерение при t={timestamp_ns / 1e9:.9f}")

            row = {
                "timestamp_ns": timestamp_ns,
                "timestamp": f"{timestamp_ns / 1e9:.9f}",
                "bag_timestamp_ns": bag_timestamp_ns,
                "frame_id": message.header.frame_id,
                "orientation_x": orientation.x,
                "orientation_y": orientation.y,
                "orientation_z": orientation.z,
                "orientation_w": orientation.w,
                "angular_velocity_x": gyro.x,
                "angular_velocity_y": gyro.y,
                "angular_velocity_z": gyro.z,
                "linear_acceleration_x": accel.x,
                "linear_acceleration_y": accel.y,
                "linear_acceleration_z": accel.z,
            }
            for group, covariance in zip(
                ("orientation", "angular_velocity", "linear_acceleration"),
                (orientation_covariance, gyro_covariance, accel_covariance),
            ):
                for index, value in enumerate(covariance):
                    row[f"{group}_covariance_{index}"] = value
            writer.writerow(row)

            timestamps_ns.append(timestamp_ns)
            bag_timestamps_ns.append(bag_timestamp_ns)
            frame_ids.add(message.header.frame_id)
            zero_orientation_covariance += not any(orientation_covariance)
            zero_gyro_covariance += not any(gyro_covariance)
            zero_accel_covariance += not any(accel_covariance)

    if not timestamps_ns:
        args.output.unlink()
        raise RuntimeError(f"Сообщения не найдены: {args.topic}")

    # -----//----- 4. Диагностика времени и ковариаций -----//-----
    timestamps = np.asarray(timestamps_ns, dtype=np.int64) / 1e9
    intervals_ms = np.diff(timestamps) * 1000.0
    duration = timestamps[-1] - timestamps[0]
    mean_rate = (len(timestamps) - 1) / duration if duration > 0 else 0.0
    bag_offset_s = (bag_timestamps_ns[0] - timestamps_ns[0]) / 1e9
    print(f"Сохранено: {args.output}")
    print(f"Сообщений: {len(timestamps)}; frame_id: {sorted(frame_ids)}")
    print(f"Интервал: {timestamps[0]:.9f} ... {timestamps[-1]:.9f} с")
    print(f"Длительность: {duration:.6f} с; средняя частота: {mean_rate:.3f} Гц")
    print(
        f"dt, мс: min={intervals_ms.min():.3f}, "
        f"median={median(intervals_ms):.3f}, max={intervals_ms.max():.3f}"
    )
    print(f"bag_time - header.stamp в первом сообщении: {bag_offset_s:.6f} с")
    print(
        "Полностью нулевые ковариации: "
        f"orientation={zero_orientation_covariance}/{len(timestamps)}, "
        f"gyro={zero_gyro_covariance}/{len(timestamps)}, "
        f"accel={zero_accel_covariance}/{len(timestamps)}"
    )
    print("Нулевая ковариация означает 'неизвестно': её нельзя считать нулевой погрешностью.")


if __name__ == "__main__":
    main()
