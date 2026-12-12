#!/usr/bin/env python3

import argparse
import csv
import json
import shutil
from pathlib import Path

import run_trajectory_report as report


ROOT = report.ROOT
MAIN_REPORT = ROOT / "results" / "trajectory_report"
CONSTANT_DIR = MAIN_REPORT / "constant_speed"
WORKSPACE = MAIN_REPORT / "_constant_workspace"


def activate_best_speed():
    """Связывает основной отчёт с лучшей скоростной серией, сохраняя все журналы."""
    selection = json.loads((CONSTANT_DIR / "summary.json").read_text(encoding="utf-8"))
    selection["selection"] = "Минимум средней ATE 12 сочетаний: три схемы × ORB/DSO × ESKF/UKF; опора — ГНСС 1"
    report.save_json(CONSTANT_DIR / "summary.json", selection)
    speed = f"{selection['best_speed_kmh']:g}"
    directory = CONSTANT_DIR / speed
    manifest = json.loads((MAIN_REPORT / "manifest.json").read_text(encoding="utf-8"))
    old_fusion_scenarios = {item["scenario"] for item in manifest if item["type"] == "fusion"}
    manifest = [item for item in manifest if item["type"] != "fusion"]

    constant_manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for item in constant_manifest:
        item["directory"] = f"constant_speed/{speed}/{item['directory']}"
    manifest.extend(constant_manifest)
    report.save_json(MAIN_REPORT / "manifest.json", manifest)

    with (MAIN_REPORT / "fusion_metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["scenario"] not in old_fusion_scenarios]
    constant_rows = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    rows.extend(constant_rows)
    with (MAIN_REPORT / "fusion_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report.save_json(MAIN_REPORT / "fusion_metrics.json", rows)

    summary = json.loads((MAIN_REPORT / "summary.json").read_text(encoding="utf-8"))
    if not summary.get("constant_speed_in_fusion"):
        summary["unconstrained_best_by_mode"] = summary.get("best_by_mode")
    summary["scenarios"] = len(manifest)
    summary["constant_speed_in_fusion"] = True
    summary["active_fusion_speed_kmh"] = selection["best_speed_kmh"]
    summary["active_fusion_metrics"] = constant_rows
    summary["best_by_mode"] = {
        mode: min(
            (row for row in constant_rows if row["mode"] == mode),
            key=lambda row: row["primary_ATE_RMSE"],
        )
        for mode in report.MODES
    }
    report.save_json(MAIN_REPORT / "summary.json", summary)
    report.save_json(MAIN_REPORT / "status.json", {
        "status": "completed", "scenarios": len(manifest),
        "directories": [item["directory"] for item in manifest],
    })
    report.REPORT_DIR = MAIN_REPORT
    report.plot_all_cases(manifest, rows)
    return selection["best_speed_kmh"]


def main():
    parser = argparse.ArgumentParser(
        description="ESKF/UKF с ограничением квадрата скорости для ORB и DSO"
    )
    parser.add_argument(
        "--speeds", type=float, nargs="+", default=[34.0, 35.0],
        help="Скорости в км/ч",
    )
    args = parser.parse_args()
    if any(speed <= 0 for speed in args.speeds):
        raise ValueError("Скорости должны быть положительными")

    experiment = report.ReportExperiment(
        "constant_speed",
        initial_speed_kmh=args.speeds[0],
        use_vo_rotation=False,
        output_dir=WORKSPACE,
    )
    experiment.load_inputs()

    summaries = {}
    for speed in args.speeds:
        directory = CONSTANT_DIR / f"{speed:g}"
        directory.mkdir(parents=True, exist_ok=True)
        report.REPORT_DIR = directory
        experiment.initial_speed_kmh = speed
        experiment.initialize_visual_maps()

        manifest = []
        metric_rows = []
        index = 4
        for mode in report.MODES:
            for method in report.METHODS:
                for filter_name in report.FILTERS:
                    report.run_filter_case(
                        experiment, index, method, mode, filter_name,
                        manifest, metric_rows, constant_speed_mps=speed / 3.6,
                    )
                    index += 1

        with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
            writer.writeheader()
            writer.writerows(metric_rows)
        report.save_json(directory / "metrics.json", metric_rows)
        report.save_json(directory / "manifest.json", manifest)
        report.plot_all_cases(manifest, metric_rows)

        best = min(metric_rows, key=lambda row: row["primary_ATE_RMSE"])
        mean_ate = sum(row["primary_ATE_RMSE"] for row in metric_rows) / len(metric_rows)
        summaries[f"{speed:g}"] = {
            "speed_kmh": speed,
            "scenarios": len(manifest),
            "mean_ATE_RMSE": mean_ate,
            "best_scenario": best,
            "metric_rows": metric_rows,
        }
        report.save_json(directory / "summary.json", summaries[f"{speed:g}"])

    best_speed = min(summaries, key=lambda speed: summaries[speed]["mean_ATE_RMSE"])
    report.save_json(CONSTANT_DIR / "summary.json", {
        "best_speed_kmh": float(best_speed),
        "selection": "Минимум средней ATE 12 сочетаний: три схемы × ORB/DSO × ESKF/UKF; опора — ГНСС 1",
        "constraint": "v^T v - v0^2, направление скорости свободно",
        "series": summaries,
    })
    report.REPORT_DIR = MAIN_REPORT
    shutil.rmtree(WORKSPACE)
    activate_best_speed()
    print(f"Лучшая скорость: {best_speed} км/ч; результаты: {CONSTANT_DIR / best_speed}")


if __name__ == "__main__":
    main()
