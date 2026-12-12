#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
METHODS = ["ORB_ESKF_ROTATION_ONLY", "ORB_UKF_ROTATION_ONLY", "DSO_ESKF_ROTATION_ONLY", "DSO_UKF_ROTATION_ONLY"]
BASELINES = ["INS_ONLY", "INS_ORIENTATION"]
PREVIOUS = [
    ("Полный поворот, 45", "rotation_only_45_s005"),
    ("Курс VO, 45", "rotation_only_45_s005_vertical"),
    ("Наклон БИНС + курс VO, 45", "rotation_only_45_s005_split"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 20,
    "axes.titlesize": 24,
})


def metrics(run_dir):
    with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def metric(run_dir, scenario, reference="ГНСС 1"):
    row = next(row for row in metrics(run_dir) if row["scenario"] == scenario and row["reference"] == reference)
    return {
        "run": run_dir.name,
        "scenario": scenario,
        "reference": reference,
        "ATE_RMSE": float(row["primary_ATE_RMSE"]),
        "RPE_RMSE_1s": float(row["primary_RPE_RMSE_1s"]),
        "Sim3_ATE_RMSE": float(row["secondary_ATE_RMSE"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Сравнение вариантов БИНС и поворота VO без положения")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results" / "fusion" / "rotation_only_35_s005_vertical")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "fusion")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for scenario in BASELINES + METHODS:
        for reference in ("ГНСС 1",):
            rows.append(metric(run_dir, scenario, reference))
    for label, previous_run in PREVIOUS:
        previous_dir = ROOT / "results" / "fusion" / previous_run
        for scenario in METHODS:
            row = metric(previous_dir, scenario)
            row["mode"] = label
            rows.append(row)
    for row in rows:
        row.setdefault("mode", "Курс VO, 35")

    with (args.output_dir / "rotation_only_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    figure, axes = plt.subplots(1, 2, figsize=(19, 8))
    scenarios = BASELINES + METHODS
    values = [metric(run_dir, scenario)["ATE_RMSE"] for scenario in scenarios]
    labels = ["БИНС\nгироскоп", "БИНС\nориентация", "ORB\nESKF", "ORB\nUKF", "DSO\nESKF", "DSO\nUKF"]
    bars = axes[0].bar(labels, values, color=["#777777", "#333333", "#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"])
    axes[0].bar_label(bars, fmt="%.3f", padding=3, fontsize=14)
    axes[0].set(ylabel="ATE RMSE, м", title=f"Только поворот VO, {round(json.loads((run_dir / 'config.json').read_text())['initial_speed_kmh'])} км/ч")

    previous_values = [metric(ROOT / "results" / "fusion" / run, "DSO_ESKF_ROTATION_ONLY")["ATE_RMSE"] for _, run in PREVIOUS]
    previous_values.append(metric(run_dir, "DSO_ESKF_ROTATION_ONLY")["ATE_RMSE"])
    labels = [label.replace(" + ", "+\n").replace(", ", ",\n") for label, _ in PREVIOUS] + ["Курс VO,\n35 км/ч"]
    bars = axes[1].bar(labels, previous_values, color="#2ca02c")
    axes[1].bar_label(bars, fmt="%.3f", padding=3, fontsize=14)
    axes[1].set(ylabel="ATE RMSE, м", title="DSO_ESKF: влияние модели и начальной скорости")
    for axis in axes:
        axis.axhline(100, color="black", linestyle="--", label="100 м")
        axis.grid(axis="y", alpha=0.25)
        axis.set_ylim(0, max(values + previous_values) * 1.18)
        axis.tick_params(axis="x", labelsize=14)
        axis.legend()
    figure.tight_layout()
    figure.savefig(args.output_dir / "rotation_only_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    summary = {
        "run": run_dir.name,
        "rotation_only": config["rotation_only"],
        "vo_position_used": config["vo_position_used"],
        "vo_vertical_only": config.get("vo_vertical_only", False),
        "imu_tilt_only": config.get("imu_tilt_only", False),
        "initial_speed_kmh": config["initial_speed_kmh"],
        "rows": rows,
    }
    (args.output_dir / "rotation_only_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for scenario in BASELINES + METHODS:
        print(scenario, f"ATE={metric(run_dir, scenario)['ATE_RMSE']:.3f} м")


if __name__ == "__main__":
    main()
