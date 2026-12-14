#!/usr/bin/env python3

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FUSION_DIR = ROOT / "results" / "fusion"
METHODS = ["ORB_ESKF", "ORB_UKF", "DSO_ESKF", "DSO_UKF"]
COLORS = {
    "ORB_ESKF": "#d62728",
    "ORB_UKF": "#ff7f0e",
    "DSO_ESKF": "#2ca02c",
    "DSO_UKF": "#1f77b4",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 18,
})


def arguments():
    parser = argparse.ArgumentParser(description="Сравнение начальной скорости от 35 до 45 км/ч")
    parser.add_argument("--skip-run", action="store_true", help="Только собрать имеющиеся результаты")
    parser.add_argument("--force", action="store_true", help="Повторить существующие серии")
    return parser.parse_args()


def run_missing(force):
    for speed in range(35, 46):
        directory = FUSION_DIR / f"sweep_{speed}"
        if directory.joinpath("metrics.csv").is_file() and not force:
            continue
        print(f"Запуск начальной скорости {speed} км/ч", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "run_fusion.py"),
                "--run-id", f"sweep_{speed}",
                "--speed", str(speed),
            ],
            cwd=ROOT,
            check=True,
        )


def collect():
    rows = []
    for speed in range(35, 46):
        path = FUSION_DIR / f"sweep_{speed}" / "metrics.csv"
        if not path.is_file():
            summary_path = FUSION_DIR / "speed_sweep_metrics.csv"
            if not summary_path.is_file():
                raise FileNotFoundError(f"Нет результатов: {path}")
            with summary_path.open(encoding="utf-8") as stream:
                return [
                    {
                        **row,
                        "speed_kmh": int(row["speed_kmh"]),
                        "ATE_RMSE": float(row["ATE_RMSE"]),
                        "RPE_RMSE_1s": float(row["RPE_RMSE_1s"]),
                        "Sim3_ATE_RMSE": float(row["Sim3_ATE_RMSE"]),
                    }
                    for row in csv.DictReader(stream)
                ]
        with path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["scenario"] not in METHODS or row["reference"] != "ГНСС 1":
                    continue
                rows.append({
                    "speed_kmh": speed,
                    "method": row["scenario"],
                    "ATE_RMSE": float(row["primary_ATE_RMSE"]),
                    "RPE_RMSE_1s": float(row["primary_RPE_RMSE_1s"]),
                    "Sim3_ATE_RMSE": float(row["secondary_ATE_RMSE"]),
                })
    return rows


def main():
    args = arguments()
    if not args.skip_run:
        run_missing(args.force)
    rows = collect()

    csv_path = FUSION_DIR / "speed_sweep_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best_by_method = {}
    for method in METHODS:
        best_by_method[method] = min(
            (row for row in rows if row["method"] == method),
            key=lambda row: row["ATE_RMSE"],
        )

    mean_rows = []
    for speed in range(35, 46):
        values = [row["ATE_RMSE"] for row in rows if row["speed_kmh"] == speed]
        mean_rows.append({"speed_kmh": speed, "mean_ATE_RMSE": float(np.mean(values))})
    best_overall = min(mean_rows, key=lambda row: row["mean_ATE_RMSE"])
    summary = {
        "best_overall_mean": best_overall,
        "best_by_method": best_by_method,
        "mean_by_speed": mean_rows,
    }
    (FUSION_DIR / "speed_sweep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    figure, axis = plt.subplots(figsize=(15, 8))
    for method in METHODS:
        method_rows = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: row["speed_kmh"],
        )
        axis.plot(
            [row["speed_kmh"] for row in method_rows],
            [row["ATE_RMSE"] for row in method_rows],
            "o-", color=COLORS[method], label=method,
        )
    axis.axvline(
        best_overall["speed_kmh"], color="black", linestyle="--",
        label=f"Минимум средней ATE: {best_overall['speed_kmh']} км/ч",
    )
    axis.set(
        xlabel="Начальная скорость, км/ч",
        ylabel="ATE RMSE для ГНСС 1, м",
        title="Влияние начальной скорости на комплексирование",
        xticks=range(35, 46),
        xlim=(35, 45),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(FUSION_DIR / "speed_sweep_ate.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    print(f"Минимум средней ATE: {best_overall['speed_kmh']} км/ч, "
          f"{best_overall['mean_ATE_RMSE']:.3f} м")
    for method, best in best_by_method.items():
        print(f"{method}: {best['speed_kmh']} км/ч, ATE={best['ATE_RMSE']:.3f} м")
    print(f"Таблица: {csv_path}")


if __name__ == "__main__":
    main()
