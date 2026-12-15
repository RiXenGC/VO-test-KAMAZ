#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from VO_speed_sweep import nearest_pairs


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("ORB", "DSO")


def estimate_scale(source, reference, times):
    source = np.asarray(source, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if len(source) < 3 or source.shape != reference.shape:
        raise ValueError("Недостаточно сопоставленных поз для оценки масштаба")
    visual_steps = np.linalg.norm(np.diff(source, axis=0), axis=1)
    gnss_steps = np.linalg.norm(np.diff(reference, axis=0), axis=1)
    valid = visual_steps > 1e-9
    visual_steps = visual_steps[valid]
    gnss_steps = gnss_steps[valid]
    if len(visual_steps) < 2 or not np.isfinite(gnss_steps).all():
        raise ValueError("Вырожденные приращения для оценки масштаба")

    least_squares_scale = float(visual_steps @ gnss_steps / (visual_steps @ visual_steps))
    fit = least_squares(
        lambda value: value[0] * visual_steps - gnss_steps,
        [least_squares_scale], loss="huber", f_scale=1.0, max_nfev=100,
    )
    scale = float(fit.x[0])
    if not fit.success or not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("Не удалось оценить положительный масштаб")

    return {
        "samples": int(len(visual_steps)),
        "duration_s": float(times[-1] - times[0]),
        "scale": scale,
        "log_scale": float(np.log(scale)),
        "path_ratio": float(gnss_steps.sum() / visual_steps.sum()),
        "least_squares_scale": least_squares_scale,
        "median_step_ratio": float(np.median(gnss_steps / visual_steps)),
        "residual_rmse_m": float(np.sqrt(np.mean((scale * visual_steps - gnss_steps) ** 2))),
        "model": "robust Huber on position increments",
    }


def calibrate(window_s):
    gnss = np.genfromtxt(ROOT / "results" / "GNSS" / "gnss_one.csv", delimiter=",", names=True)
    gnss_xyz = np.column_stack([gnss[name] for name in ("east", "north", "up")])
    results = {}
    for method in METHODS:
        with np.load(ROOT / "results" / "VO" / method / f"{method.lower()}_matrix.npz") as data:
            times = data["timestamp"].copy()
            positions = data["position"].copy()
        selected = times <= times[0] + window_s + 1e-9
        source, reference, associated_times = nearest_pairs(
            times[selected], positions[selected], gnss["timestamp"], gnss_xyz,
        )
        results[method] = estimate_scale(source, reference, associated_times)
    return results


def main():
    parser = argparse.ArgumentParser(description="Калибровка масштаба VO по приращениям ГНСС")
    parser.add_argument("--window", type=float, default=10.0, help="Основное окно, с")
    parser.add_argument("--sensitivity-window", type=float, default=5.0, help="Контрольное окно, с")
    args = parser.parse_args()
    if not 0 < args.sensitivity_window < args.window:
        raise ValueError("Контрольное окно должно быть положительным и меньше основного")

    selected = calibrate(args.window)
    sensitivity = calibrate(args.sensitivity_window)
    output = {
        "reference": "ГНСС 1",
        "selected_window_s": args.window,
        "sensitivity_window_s": args.sensitivity_window,
        "gnss_used_only_for_initial_calibration": True,
        "methods": {
            method: {
                "scale": selected[method]["scale"],
                "log_scale": selected[method]["log_scale"],
                "calibration": selected[method],
                "sensitivity": sensitivity[method],
            }
            for method in METHODS
        },
    }

    output_dir = ROOT / "results" / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "gnss_scale_calibration.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    with (output_dir / "gnss_scale_sensitivity.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = [
            "method", "window_s", "samples", "duration_s", "scale", "log_scale",
            "path_ratio", "least_squares_scale", "median_step_ratio", "residual_rmse_m", "model",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for window, results in ((args.window, selected), (args.sensitivity_window, sensitivity)):
            for method, metrics in results.items():
                writer.writerow({"method": method, "window_s": window, **metrics})

    for method in METHODS:
        current = selected[method]
        other = sensitivity[method]
        print(
            f"{method}: {args.window:g} с, масштаб={current['scale']:.9f}, "
            f"контроль {args.sensitivity_window:g} с={other['scale']:.9f}, "
            f"N={current['samples']}, RMSE={current['residual_rmse_m']:.4f} м",
            flush=True,
        )
    print(f"Калибровка: {output_dir / 'gnss_scale_calibration.json'}")


if __name__ == "__main__":
    main()
