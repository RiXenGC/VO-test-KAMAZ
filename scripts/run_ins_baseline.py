#!/usr/bin/env python3

import argparse
import csv
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ins_vo_fusion import run_filter, save_filter_csv
from run_fusion import evaluate_result, metric_row, save_events, save_json
from run_trajectory_report import REPORT_DIR, ReportExperiment, plot_all_cases, plot_evaluation


def main():
    parser = argparse.ArgumentParser(description="БИНС без визуальных коррекций, оценка по ГНСС 1")
    parser.add_argument("--scenario", default="16_INS_ONLY")
    parser.add_argument("--cutoff", type=float, default=7.0, help="Частота среза ФНЧ, Гц")
    parser.add_argument("--mount-x", type=float, default=-16.5, help="Монтажный поворот вокруг OX, град")
    parser.add_argument("--mount-z", type=float, default=0.5, help="Монтажный поворот вокруг OZ, град")
    args = parser.parse_args()
    if not 0 < args.cutoff < 200:
        raise ValueError("Частота среза должна быть в диапазоне (0; 200) Гц")

    directory = REPORT_DIR / args.scenario
    workspace = REPORT_DIR / f"_{args.scenario.lower()}_workspace"
    directory.mkdir(parents=True, exist_ok=True)
    experiment = ReportExperiment(
        "ins_baseline", initial_speed_kmh=35.0, use_vo_rotation=False,
        cutoff=args.cutoff, mount_x_deg=args.mount_x, mount_z_deg=args.mount_z,
        output_dir=workspace,
    )
    experiment.raw_imu = np.genfromtxt(
        REPORT_DIR.parent / "IMU" / "imu_raw.csv", delimiter=",", names=True,
    )
    experiment.imu = experiment.preprocess_imu()
    reference = np.genfromtxt(
        REPORT_DIR.parent / "GNSS" / "gnss_one.csv", delimiter=",", names=True,
    )
    config = replace(
        experiment.base_config(), use_orientation_updates=False,
        use_imu_orientation_message=True,
        gravity_W=np.array([0.0, 0.0, -9.80665]),
        use_vo_updates=False, use_vo_orientation_updates=False,
        use_vo_increment_updates=False, scenario=args.scenario,
    )
    result = run_filter(experiment.imu, vo=None, config=config, method="ESKF")

    event_keys = {
        "diagnostics", "orientation_events", "visual_events",
        "visual_orientation_events", "increment_events", "constant_speed_events",
    }
    arrays = {key: value for key, value in result.items() if key not in event_keys}
    np.savez_compressed(directory / "state.npz", **arrays)
    save_filter_csv(result, directory / "state.csv")
    for key in event_keys - {"diagnostics"}:
        save_events(directory / f"{key}.csv", result[key])
    save_json(directory / "diagnostics.json", result["diagnostics"])
    save_json(directory / "config.json", asdict(config))

    evaluation = evaluate_result(result, reference)
    row = {
        "vo": "INS", "mode": "inertial_only", "filter": "ESKF",
        **metric_row(args.scenario, "ГНСС 1", evaluation),
    }
    np.savez_compressed(
        directory / "aligned_gnss1.npz", timestamp=evaluation["time"],
        reference=evaluation["reference"], aligned=evaluation["aligned"],
        sim3_aligned=evaluation["sim3_aligned"], errors=evaluation["errors"],
        nees_values=evaluation["nees_values"],
    )
    plot_evaluation(
        directory / "trajectory.png", evaluation,
        f"Только БИНС без VO, ФНЧ {args.cutoff:g} Гц",
        f"БИНС без VO, {args.cutoff:g} Гц", "#333333",
    )
    figure, axis = plt.subplots(figsize=(12, 6))
    time = evaluation["time"] - evaluation["time"][0]
    axis.plot(time, np.linalg.norm(evaluation["errors"], axis=1), color="#333333")
    axis.set(xlabel="Время, с", ylabel="Ошибка положения, м", xlim=(0, time[-1]))
    axis.margins(x=0)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(directory / "position_error.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    save_json(directory / "metrics.json", [row])

    metrics_path = REPORT_DIR / "fusion_metrics.csv"
    if metrics_path.is_file():
        with metrics_path.open(encoding="utf-8", newline="") as stream:
            metric_rows = [
                item for item in csv.DictReader(stream)
                if item["scenario"] != args.scenario and item["reference"] == "ГНСС 1"
            ]
    else:
        metric_rows = []
    metric_rows.append(row)
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    save_json(REPORT_DIR / "fusion_metrics.json", metric_rows)

    manifest_path = REPORT_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else []
    manifest = [item for item in manifest if item["scenario"] != args.scenario]
    manifest.append({
        "id": args.scenario.split("_")[0], "scenario": args.scenario,
        "directory": args.scenario, "type": "inertial_baseline",
        "vo": None, "mode": "inertial_only", "filter": "ESKF",
        "matrix_input": False, "state_error_dimension": 16,
        "constant_speed_constraint": False, "cutoff_hz": args.cutoff,
        "mount_x_deg": args.mount_x, "mount_z_deg": args.mount_z,
    })
    save_json(manifest_path, manifest)

    summary_path = REPORT_DIR / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    summary["scenarios"] = len(manifest)
    summary["initial_speed_kmh"] = 35.0
    summary["constant_speed_in_fusion"] = False
    summary.setdefault("inertial_baselines", {})[args.scenario] = row
    summary["inertial_baseline"] = summary["inertial_baselines"].get("16_INS_ONLY", row)
    save_json(summary_path, summary)
    save_json(REPORT_DIR / "status.json", {
        "status": "completed", "scenarios": len(manifest),
        "directories": [item["directory"] for item in manifest],
    })
    for filename in ["preprocessed_imu.csv", "imu_preprocessing.png", "mount_alignment.png", "mount_residual.png"]:
        shutil.copy2(workspace / filename, directory / filename)
    shutil.rmtree(workspace)

    has_fusion_cases = any(item["type"] == "fusion" for item in manifest)
    if has_fusion_cases and (REPORT_DIR / "constant_speed" / "summary.json").is_file():
        from run_constant_fusion import activate_best_speed
        activate_best_speed()
    elif has_fusion_cases:
        plot_all_cases(manifest, metric_rows)
    print(f"Сценарий: {directory}")
    print(f"ГНСС 1: ATE={row['primary_ATE_RMSE']:.6f} м, RPE 1 с={row['primary_RPE_RMSE_1s']:.6f} м")


if __name__ == "__main__":
    main()
