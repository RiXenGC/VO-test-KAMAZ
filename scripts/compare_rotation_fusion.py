#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_fusion import COLORS, METHODS, evaluate_result, json_safe


ROOT = Path(__file__).resolve().parents[1]
LABELS = ("Без ориентации VO", "С ориентацией VO")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 18,
})


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_variant(directory):
    rows = read_rows(directory / "metrics.csv")
    result = {}
    for method in METHODS:
        row = next(row for row in rows if row["scenario"] == method and row["reference"] == "ГНСС 1")
        diagnostics = json.loads((directory / method / "diagnostics.json").read_text(encoding="utf-8"))
        config = json.loads((directory / method / "config.json").read_text(encoding="utf-8"))
        result[method] = {"metrics": row, "diagnostics": diagnostics, "config": config}
    return result


def raw_visual_metrics(name):
    trajectory = np.loadtxt(ROOT / "results" / "VO" / name / f"{name.lower()}_tum.txt")
    reference = np.genfromtxt(ROOT / "results" / "GNSS" / "gnss_one.csv", delimiter=",", names=True)
    result = {
        "timestamp": trajectory[:, 0],
        "p": trajectory[:, 1:4],
        "position_covariance": np.tile(np.eye(3), (len(trajectory), 1, 1)),
    }
    evaluation = evaluate_result(result, reference)
    return {
        "method": name,
        "variant": "Исходная VO",
        "sigma_rad": np.nan,
        "ATE_RMSE": evaluation["primary"]["ATE_RMSE"],
        "RPE_RMSE_1s": evaluation["primary"]["RPE_RMSE_1s"],
        "Sim3_ATE_RMSE": evaluation["secondary"]["ATE_RMSE"],
        "NEES_mean": np.nan,
        "final_scale": np.nan,
        "orientation_accepted": np.nan,
        "orientation_rejected": np.nan,
        "orientation_NIS_median": np.nan,
        "orientation_NIS_p95": np.nan,
        "associated_poses": evaluation["primary"]["associated_poses"],
    }


def variant_rows(variants):
    rows = []
    for label, variant in zip(LABELS, variants.values()):
        for method in METHODS:
            metrics = variant[method]["metrics"]
            diagnostics = variant[method]["diagnostics"]
            config = variant[method]["config"]
            events = diagnostics["counts"]
            with np.load(ROOT / "results" / "fusion" / variant[method]["run_id"] / method / "state.npz") as state:
                nis = state["vo_orientation_nis"] if "vo_orientation_nis" in state.files else np.array([])
            rows.append({
                "method": method,
                "variant": label,
                "sigma_rad": config["vo_orientation_std"] if config.get("use_vo_orientation_updates", False) else np.nan,
                "ATE_RMSE": float(metrics["primary_ATE_RMSE"]),
                "RPE_RMSE_1s": float(metrics["primary_RPE_RMSE_1s"]),
                "Sim3_ATE_RMSE": float(metrics["secondary_ATE_RMSE"]),
                "NEES_mean": float(metrics["NEES_mean"]),
                "final_scale": diagnostics["final_scale"],
                "orientation_accepted": events.get("vo_orientation_accepted", 0),
                "orientation_rejected": events.get("vo_orientation_rejected", 0),
                "orientation_NIS_median": float(np.median(nis)) if len(nis) else np.nan,
                "orientation_NIS_p95": float(np.percentile(nis, 95)) if len(nis) else np.nan,
                "associated_poses": int(metrics["primary_associated_poses"]),
            })
    return rows


def save_figure(path, rows, runs):
    x = np.arange(len(METHODS))
    figure, axes = plt.subplots(2, 2, figsize=(18, 12))
    quantities = [
        ("ATE_RMSE", "ATE без изменения масштаба, м"),
        ("RPE_RMSE_1s", "Ошибка приращения за 1 с, м"),
        ("final_scale", "Итоговый масштаб VO"),
        ("orientation_NIS_median", "Медиана NIS визуальной ориентации"),
    ]
    for axis, (field, ylabel) in zip(axes.flat, quantities):
        labels = LABELS[1:] if field == "orientation_NIS_median" else LABELS
        for index, label in enumerate(labels):
            offset = (index - (len(labels) - 1) / 2) * 0.36
            values = [next(row[field] for row in rows if row["method"] == method and row["variant"] == label) for method in METHODS]
            bars = axis.bar(x + offset, values, width=0.36, label=label, alpha=0.85)
            number_format = "%.3f" if field in ("ATE_RMSE", "RPE_RMSE_1s") else "%.3g"
            axis.bar_label(bars, fmt=number_format, padding=2, fontsize=13)
        finite_values = [row[field] for row in rows if np.isfinite(row[field])]
        axis.set_ylim(0, max(finite_values) * 1.15)
        axis.set_xticks(x, METHODS)
        axis.set(ylabel=ylabel)
        axis.grid(axis="y", alpha=0.25)
        if field == "ATE_RMSE":
            for name, color in (("ORB", COLORS["ORB_ESKF"]), ("DSO", COLORS["DSO_ESKF"])):
                value = next(row[field] for row in rows if row["method"] == name)
                axis.axhline(value, color=color, linestyle="--", linewidth=1.2, label=f"Исходная {name}")
        axis.legend(fontsize=14)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Сравнение фильтров с визуальной ориентацией и без неё")
    parser.add_argument("--baseline", type=Path, default=ROOT / "results" / "fusion" / "sweep_45")
    parser.add_argument("--candidate", type=Path, default=ROOT / "results" / "fusion" / "sweep_45_vo_rotation_005")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "fusion")
    args = parser.parse_args()
    runs = [args.baseline.resolve(), args.candidate.resolve()]
    variants = {label: load_variant(run) for label, run in zip(LABELS, runs)}
    for label, run in zip(LABELS, runs):
        for method in METHODS:
            variants[label][method]["run_id"] = run.name

    rows = variant_rows(variants) + [raw_visual_metrics(name) for name in ("ORB", "DSO")]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "rotation_ablation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "reference": "ГНСС 1",
        "primary_protocol": "Общее начало, горизонтальный поворот, без масштабирования",
        "secondary_protocol": "Sim(3) только для анализа формы",
        "baseline": runs[0].name,
        "candidate": runs[1].name,
        "rows": rows,
        "comparison": {},
    }
    for method in METHODS:
        off, on = (next(row for row in rows if row["method"] == method and row["variant"] == label) for label in LABELS)
        summary["comparison"][method] = {
            "ATE_delta_m": on["ATE_RMSE"] - off["ATE_RMSE"],
            "ATE_change_percent": 100 * (on["ATE_RMSE"] - off["ATE_RMSE"]) / off["ATE_RMSE"],
            "RPE_delta_m": on["RPE_RMSE_1s"] - off["RPE_RMSE_1s"],
        }
        print(
            f"{method}: ATE {off['ATE_RMSE']:.3f} → {on['ATE_RMSE']:.3f} м; "
            f"RPE {off['RPE_RMSE_1s']:.3f} → {on['RPE_RMSE_1s']:.3f} м"
        )
    (args.output_dir / "rotation_summary.json").write_text(
        json.dumps(json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_figure(args.output_dir / "rotation_comparison.png", rows, runs)
    print("Результаты:", args.output_dir / "rotation_ablation.csv")


if __name__ == "__main__":
    main()
