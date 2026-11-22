from pathlib import Path
import csv
import re
import matplotlib.pyplot as plt
import numpy as np

# -----//----- Setup -----//-----

ROOT = Path(__file__).resolve().parents[1]
GNSS_PATHS = {
    "GNSS 1": ROOT / "calib" / "GNSS" / "fixOne.txt",
    "GNSS 2": ROOT / "calib" / "GNSS" / "fixTwo.txt",
}

OUTPUT_NAMES = {"GNSS 1": "gnss_one.csv", "GNSS 2": "gnss_two.csv"}
RESULTS_DIR = ROOT / "results" / "GNSS"
TIMES_PATH = ROOT / "calib" / "times.txt"

# Коды качества из поля 6 сообщения GGA.
QUALITY_NAMES = {
    0: "invalid", 1: "single", 2: "dgps",
    4: "rtk_fixed", 5: "rtk_float", 6: "estimated",
}
QUALITY_COLORS = {2: "#3182bd", 4: "#d7301f", 5: "#fd8d3c"}
RECEIVER_COLORS = {"GNSS 1": "#1565c0", "GNSS 2": "#8e24aa"}
RECEIVER_NAMES_RU = {"GNSS 1": "ГНСС 1", "GNSS 2": "ГНСС 2"}
QUALITY_NAMES_RU = {
    0: "недействительно", 1: "single, без RTK", 2: "DGPS",
    4: "RTK fixed", 5: "RTK float", 6: "оценённое",
}

# Единое оформление графиков для отчёта.
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 18, "axes.titlesize": 18, "axes.labelsize": 18,
})

LOG_PATTERN = re.compile(r"\[(\d+\.\d+)\].*Received sentence: (\$[^\s]+)")

# -----//----- Read GGA -----//-----

def nmea_checksum_valid(sentence):
    """Проверяет XOR-контрольную сумму после символа $."""
    body, checksum = sentence[1:].split("*", 1)
    value = 0
    for character in body:
        value ^= ord(character)
    return value == int(checksum, 16)


def nmea_angle(value, hemisphere):
    """Переводит градусы и минуты NMEA в десятичные градусы."""
    degree_digits = 2 if hemisphere in "NS" else 3
    degrees = float(value[:degree_digits])
    minutes = float(value[degree_digits:])
    angle = degrees + minutes / 60.0
    return -angle if hemisphere in "SW" else angle


def parse_gga(path):
    """Читает лог ROS и возвращает только корректные записи GGA."""
    records = []
    rejected_lines = 0

    with path.open(encoding="utf-8") as stream:
        for line in stream:
            match = LOG_PATTERN.search(line)
            if match is None or "GGA," not in match.group(2):
                continue

            timestamp = float(match.group(1))
            sentence = match.group(2)
            try:
                if not nmea_checksum_valid(sentence):
                    rejected_lines += 1
                    continue

                # Убираем $ и checksum, затем разделяем поля по запятой.
                fields = sentence[1:].split("*", 1)[0].split(",")
                quality = int(fields[6])
                if quality == 0 or not fields[2] or not fields[4]:
                    continue

                records.append({
                    "timestamp": timestamp,
                    "latitude": nmea_angle(fields[2], fields[3]),
                    "longitude": nmea_angle(fields[4], fields[5]),
                    "altitude": float(fields[9]),
                    "quality": quality,
                    "satellites": int(fields[7]),
                    "hdop": float(fields[8]),
                })
            except (ValueError, IndexError):
                rejected_lines += 1

    records.sort(key=lambda record: record["timestamp"])
    print(f"{path.name}: {len(records)} valid GGA fixes; rejected lines: {rejected_lines}")
    return records


# -----//----- КООРДИНАТЫ ENU -----//-----

def geodetic_to_ecef(latitude, longitude, altitude):
    """Переводит широту, долготу и высоту WGS84 в геоцентрические XYZ."""
    lat = np.radians(np.asarray(latitude))
    lon = np.radians(np.asarray(longitude))
    a, e2 = 6378137.0, 6.69437999014e-3
    n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)

    return np.stack((
        (n + altitude) * np.cos(lat) * np.cos(lon),
        (n + altitude) * np.cos(lat) * np.sin(lon),
        (n * (1 - e2) + altitude) * np.sin(lat),
    ), axis=-1)


def add_common_enu(datasets):
    """Переводит оба приёмника в общие локальные East/North/Up."""
    first_name = min(datasets, key=lambda name: datasets[name][0]["timestamp"])
    first = datasets[first_name][0]
    origin = geodetic_to_ecef(first["latitude"], first["longitude"], first["altitude"])
    lat0, lon0 = np.radians(first["latitude"]), np.radians(first["longitude"])

    # Матрица поворота из геоцентрической системы в ENU.
    rotation = np.array([
        [-np.sin(lon0), np.cos(lon0), 0],
        [-np.sin(lat0) * np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0)],
        [np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)],
    ])

    for records in datasets.values():
        coordinates = np.array([
            [r["latitude"], r["longitude"], r["altitude"]] for r in records
        ])
        ecef = geodetic_to_ecef(coordinates[:, 0], coordinates[:, 1], coordinates[:, 2])
        enu = (rotation @ (ecef - origin).T).T
        for record, position in zip(records, enu):
            record["east"], record["north"], record["up"] = position

    print(f"Common ENU origin: {first_name}, t={first['timestamp']:.9f}, "
          f"lat={first['latitude']:.10f}, lon={first['longitude']:.10f}")


# -----//----- СОХРАНЕНИЕ CSV -----//-----

def save_csv(name, records):
    """Сохраняет координаты, качество fix и признак RTK."""
    path = RESULTS_DIR / OUTPUT_NAMES[name]
    fields = [
        "timestamp", "latitude", "longitude", "altitude", "quality",
        "quality_name", "rtk", "satellites", "hdop", "east", "north", "up",
    ]

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["quality_name"] = QUALITY_NAMES.get(record["quality"], "other")
            row["rtk"] = int(record["quality"] in (4, 5))
            writer.writerow({key: row[key] for key in fields})
            
    print(f"Saved: {path}")


# -----//----- ГРАФИКИ И СВЕРКА -----//-----

def plot_trajectory(axis, records, receiver_name):
    """Рисует траекторию приёмника; RTK fixed/float выделяется отдельно."""
    x = np.array([record["east"] for record in records])
    y = np.array([record["north"] for record in records])
    quality = np.array([record["quality"] for record in records])
    receiver_ru = RECEIVER_NAMES_RU[receiver_name]

    # Обычные точки двух приёмников имеют разные цвета, RTK — красный/оранжевый.
    ordinary = ~np.isin(quality, [4, 5])
    if ordinary.any():
        axis.plot(x[ordinary], y[ordinary], ".", markersize=2,
                  color=RECEIVER_COLORS[receiver_name],
                  label=f"{receiver_ru}: {QUALITY_NAMES_RU.get(1, 'без RTK')}")
    for code in (4, 5):
        mask = quality == code
        if mask.any():
            axis.scatter(x[mask], y[mask], s=5, color=QUALITY_COLORS[code],
                         label=f"{receiver_ru}: {QUALITY_NAMES_RU[code]}")

    axis.scatter(x[0], y[0], s=55, color=RECEIVER_COLORS[receiver_name],
                 edgecolor="white", linewidth=0.6, zorder=5,
                 label=f"Начало записи {receiver_ru}")


def nearest_receiver_distances(datasets):
    """Оценивает расстояние между антеннами по ближайшим меткам времени."""
    first = datasets["GNSS 1"]
    second = datasets["GNSS 2"]
    second_times = np.array([record["timestamp"] for record in second])
    second_xyz = np.array([[r["east"], r["north"], r["up"]] for r in second])
    distances = []

    for record in first:
        index = int(np.argmin(np.abs(second_times - record["timestamp"])))
        if abs(second_times[index] - record["timestamp"]) <= 0.06:
            position = np.array([record["east"], record["north"], record["up"]])
            distances.append(np.linalg.norm(position - second_xyz[index]))

    if distances:
        print(f"GNSS antenna separation (3D): median={np.median(distances):.3f} m, "
              f"mean={np.mean(distances):.3f} m, std={np.std(distances):.3f} m")


# -----//----- ОСНОВНОЙ БЛОК -----//-----

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {}

    for name, path in GNSS_PATHS.items():
        datasets[name] = parse_gga(path)
        if not datasets[name]:
            raise RuntimeError(f"No valid GGA fixes: {path}")

    add_common_enu(datasets)
    for name, records in datasets.items():
        save_csv(name, records)
        quality_counts = {
            code: sum(r["quality"] == code for r in records)
            for code in sorted({r["quality"] for r in records})
        }
        print(f"{name}: {records[0]['timestamp']:.6f} ... {records[-1]['timestamp']:.6f}; "
              f"quality={quality_counts}")

    nearest_receiver_distances(datasets)

    # Для правого графика оставляем только время записи камеры.
    camera_times = np.loadtxt(TIMES_PATH)
    start, end = camera_times[0], camera_times[-1]
    camera_data = {
        name: [r for r in records if start - 0.1 <= r["timestamp"] <= end + 0.1]
        for name, records in datasets.items()
    }

    figure, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    for name, records in datasets.items():
        plot_trajectory(axes[0], records, name)
        
    axes[0].set_title("Траектории двух ГНСС за весь проезд")
    axes[0].set_xlabel("Восток в общей системе ENU, м")
    axes[0].set_ylabel("Север в общей системе ENU, м")

    for name, records in camera_data.items():
        if records:
            plot_trajectory(axes[1], records, name)
            
    axes[1].set_title(f"Траектории ГНСС за интервал камеры: {end - start:.1f} с")
    axes[1].set_xlabel("Восток в общей системе ENU, м")
    axes[1].set_ylabel("Север в общей системе ENU, м")

    for axis in axes:
        axis.axis("equal")
        axis.grid(alpha=0.25)
        handles, labels = axis.get_legend_handles_labels()
        axis.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(),
                    loc="best")

    all_quality = {record["quality"] for records in datasets.values() for record in records}
    has_rtk = bool(all_quality.intersection({4, 5}))
    if not has_rtk:
        figure.suptitle("В исходных GGA отсутствуют RTK fixed/float; используется ГНСС single",
                        fontsize=18, y=0.995)
    figure.tight_layout(rect=[0, 0, 1, 0.94] if not has_rtk else None)
    output = RESULTS_DIR / "gnss_trajectories.png"
    figure.savefig(output, dpi=180)
    print(f"Saved: {output}")

    for name, records in camera_data.items():
        if records:
            xyz = np.array([[r["east"], r["north"], r["up"]] for r in records])
            length = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
            print(f"{name}, camera interval: {len(records)} fixes; 3D path length={length:.2f} m")


if __name__ == "__main__":
    main()
