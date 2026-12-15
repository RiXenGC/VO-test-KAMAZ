#!/usr/bin/env python3

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from trajectory_metrics import align_similarity, position_increment_metrics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEEDS = [35.0]
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = METRICS_DIR / "figures"
COLORS = {
    25.0: "#1f77b4",
    30.0: "#2ca02c",
    34.0: "#17becf",
    35.0: "#9467bd",
    40.0: "#ff7f0e",
    45.0: "#d62728",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 20,
    "axes.titlesize": 24,
})


def arguments():
    parser = argparse.ArgumentParser(
        description="Запуск ORB/DSO с постоянной скоростью и сравнение с ГНСС 1"
    )
    parser.add_argument("--methods", nargs="+", choices=["ORB", "DSO"], default=["ORB", "DSO"])
    parser.add_argument("--speeds", nargs="+", type=float, default=DEFAULT_SPEEDS)
    parser.add_argument("--skip-run", action="store_true", help="Только метрики по сохранённым NPZ/TUM")
    parser.add_argument("--force", action="store_true", help="Повторить вычисления даже при наличии NPZ/TUM")
    return parser.parse_args()


def run_notebook(method, speed, force=False):
    """Запускает ноутбук в режиме постоянной скорости в отдельную папку."""
    output_dir = ROOT / "results" / "VO" / "speed_sweep" / f"{method}_speed_{speed:g}"
    tum_path = output_dir / f"{method.lower()}_tum.txt"
    matrix_path = output_dir / f"{method.lower()}_matrix.npz"
    summary_path = output_dir / f"{method.lower()}_summary.json"

    current = False
    if (tum_path.is_file() or matrix_path.is_file()) and summary_path.is_file() and not force:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        current = (
            summary.get("motion_scale_mode") == "constant_speed"
            and summary.get("speed_kmh") == speed
        )
    if current:
        print(f"{method} {speed:g} км/ч: используется сохранённый результат", flush=True)
        return

    notebook = ROOT / "scripts" / f"VO_{method}.ipynb"
    environment = os.environ.copy()
    environment["VO_MOTION_SCALE_MODE"] = "constant_speed"
    environment["VO_SPEED_KMH"] = str(speed)
    environment["VO_ENABLE_SKY_MASK"] = "1"
    environment["VO_RESULTS_ROOT"] = str(ROOT / "results" / "VO" / "speed_sweep")
    environment["MPLBACKEND"] = "Agg"
    print(f"Запуск {notebook.name}: {speed:g} км/ч", flush=True)
    subprocess.run(
        [
            "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
            str(notebook), "--ExecutePreprocessor.timeout=900",
        ],
        cwd=ROOT,
        env=environment,
        check=True,
    )


def nearest_pairs(source_times, source_xyz, reference_times, reference_xyz, tolerance=0.06):
    """Сопоставляет ближайшие метки без повторного использования опорной позы."""
    source_indices, reference_indices = [], []
    used = set()
    for source_index, timestamp in enumerate(source_times):
        insertion = np.searchsorted(reference_times, timestamp)
        candidates = [i for i in (insertion - 1, insertion) if 0 <= i < len(reference_times)]
        candidates = [i for i in candidates if i not in used]
        if not candidates:
            continue
        nearest = min(candidates, key=lambda i: abs(reference_times[i] - timestamp))
        if abs(reference_times[nearest] - timestamp) <= tolerance:
            source_indices.append(source_index)
            reference_indices.append(nearest)
            used.add(nearest)
    if len(source_indices) < 3:
        raise RuntimeError("Недостаточно сопоставленных поз VO и ГНСС")
    source_indices = np.asarray(source_indices)
    reference_indices = np.asarray(reference_indices)
    return (
        source_xyz[source_indices],
        reference_xyz[reference_indices],
        reference_times[reference_indices],
    )


def evaluate(method, speed, gnss, camera_count):
    """Вычисляет Sim(3) после завершения VO, не возвращая его в алгоритм."""
    directory = ROOT / "results" / "VO" / "speed_sweep" / f"{method}_speed_{speed:g}"
    matrix_path = directory / f"{method.lower()}_matrix.npz"
    tum_path = directory / f"{method.lower()}_tum.txt"
    if matrix_path.is_file():
        with np.load(matrix_path) as data:
            trajectory = np.column_stack((data["timestamp"], data["position"]))
    elif tum_path.is_file():
        trajectory = np.loadtxt(tum_path)
    else:
        raise FileNotFoundError(f"Нет результата: {matrix_path} или {tum_path}")
    source, reference, times = nearest_pairs(
        trajectory[:, 0], trajectory[:, 1:4], gnss["timestamp"], gnss["xyz"]
    )
    aligned, scale, rotation, translation = align_similarity(
        source, reference, anchor_origin=True
    )
    reference_centered = reference - reference[0]
    metrics, _, _ = position_increment_metrics(aligned, reference_centered, times)
    metrics.update({
        "method": method,
        "speed_kmh": speed,
        "full_poses": len(trajectory),
        "completeness_percent": 100 * len(trajectory) / camera_count,
        "sim3_scale": scale,
        "sim3_rotation": rotation.tolist(),
        "sim3_translation": translation.tolist(),
        "reference_timestamp": float(times[0]),
        "reference_origin": reference[0].tolist(),
    })
    aligned_dir = ROOT / "results" / "metrics" / "speed_sweep"
    aligned_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        aligned_dir / f"{method.lower()}_speed_{speed:g}_gnss1_aligned.csv",
        np.column_stack((times, aligned, reference_centered)),
        header="timestamp,aligned_east,aligned_north,aligned_up,gnss_east,gnss_north,gnss_up",
        comments="", fmt="%.17g", delimiter=",",
    )
    return metrics, aligned, reference_centered


def save_metrics(rows):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / "vo_speed_sweep_metrics.csv"
    fields = [
        "method", "speed_kmh", "full_poses", "completeness_percent", "sim3_scale",
        "associated_poses", "ATE_RMSE", "ATE_median", "ATE_p95", "ATE_max",
        "final_error", "RPE_RMSE_1s", "RPE_median_1s", "local_scale_median",
        "path_length_error_percent",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    (METRICS_DIR / "vo_speed_sweep_metrics.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def common_reference(evaluations, gnss):
    first_metrics = next(iter(evaluations.values()))[0]
    start = first_metrics["reference_timestamp"]
    mask = gnss["timestamp"] >= start
    return gnss["xyz"][mask] - first_metrics["reference_origin"]


def plot_evaluations(method, evaluations, gnss, output_path):
    """Строит все варианты VO и полный опорный трек без title."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(13, 8))
    reference = common_reference(evaluations, gnss)
    for speed, (metrics, aligned, _) in evaluations.items():
        axis.plot(
            aligned[:, 0], aligned[:, 1], color=COLORS[speed], linewidth=1.5,
            label=f"{speed:g} км/ч",
        )
    axis.plot(reference[:, 0], reference[:, 1], "k--", linewidth=2.5, label="ГНСС 1", zorder=10)
    axis.scatter(0, 0, color="black", s=45, zorder=11)
    axis.set_xlabel(f"Восток ENU, м ({method})")
    axis.set_ylabel("Север ENU, м")
    axis.axis("equal")
    axis.margins(x=0)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def main():
    args = arguments()
    methods = args.methods
    speeds = [float(speed) for speed in args.speeds]
    if any(speed not in COLORS for speed in speeds):
        raise ValueError(f"Допустимые скорости: {list(COLORS)}")

    if not args.skip_run:
        for method in methods:
            for speed in speeds:
                run_notebook(method, speed, force=args.force)

    camera_times = np.loadtxt(ROOT / "calib" / "times.txt")
    gnss_data = np.genfromtxt(
        ROOT / "results" / "GNSS" / "gnss_one.csv", delimiter=",", names=True
    )
    camera_mask = (
        (gnss_data["timestamp"] >= camera_times[0])
        & (gnss_data["timestamp"] <= camera_times[-1])
    )
    gnss_data = gnss_data[camera_mask]
    if len(gnss_data) < 3:
        raise RuntimeError("ГНСС не перекрывает полный интервал камеры")
    gnss = {
        "timestamp": gnss_data["timestamp"],
        "xyz": np.column_stack([gnss_data[name] for name in ["east", "north", "up"]]),
    }
    camera_count = len(camera_times)

    all_rows = []
    all_evaluations = {}
    best = {}
    for method in methods:
        evaluations = {}
        for speed in speeds:
            metrics, aligned, reference = evaluate(method, speed, gnss, camera_count)
            evaluations[speed] = (metrics, aligned, reference)
            all_rows.append(metrics)
            print(
                f"{method} {speed:g} км/ч: ATE={metrics['ATE_RMSE']:.3f} м, "
                f"RPE={metrics['RPE_RMSE_1s']:.3f} м, "
                f"полнота={metrics['completeness_percent']:.2f}%",
                flush=True,
            )
        all_evaluations[method] = evaluations
        best[method] = min(
            (metrics for metrics, _, _ in evaluations.values()),
            key=lambda metrics: metrics["ATE_RMSE"],
        )
        print(
            f"Минимум {method}: {best[method]['speed_kmh']:g} км/ч, "
            f"ATE={best[method]['ATE_RMSE']:.3f} м",
            flush=True,
        )
        suffix = method.lower()
        plot_evaluations(
            method, evaluations, gnss,
            FIGURES_DIR / f"speed_sweep_full_trajectories_{suffix}.png",
        )

    save_metrics(all_rows)
    (METRICS_DIR / "vo_speed_sweep_summary.json").write_text(
        json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if len(methods) == 2:
        figure, axes = plt.subplots(1, 2, figsize=(22, 8))
        for axis, method in zip(axes, methods):
            evaluations = all_evaluations[method]
            reference = common_reference(evaluations, gnss)
            for speed, (metrics, aligned, _) in evaluations.items():
                axis.plot(
                    aligned[:, 0], aligned[:, 1], color=COLORS[speed], linewidth=1.4,
                    label=f"{speed:g} км/ч",
                )
            axis.plot(reference[:, 0], reference[:, 1], "k--", linewidth=2.5, label="ГНСС 1", zorder=10)
            axis.scatter(0, 0, color="black", s=40, zorder=11)
            axis.set_xlabel(f"Восток ENU, м ({method})")
            axis.set_ylabel("Север ENU, м")
            axis.axis("equal")
            axis.margins(x=0)
            axis.grid(alpha=0.25)
            axis.legend()
        figure.tight_layout()
        figure.savefig(FIGURES_DIR / "speed_sweep_full_trajectories.png", dpi=200, bbox_inches="tight")
        plt.close(figure)

    print(f"Метрики: {METRICS_DIR / 'vo_speed_sweep_metrics.csv'}")
    print(f"Рисунки: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
