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

from imu_preprocessing import filter_imu_signals
from ins_vo_fusion import (
    ERROR_SIZE,
    quat_to_rotation,
    run_filter,
    save_filter_csv,
)
from run_fusion import (
    PREPROCESSING,
    FusionExperiment,
    evaluate_result,
    metric_row,
    save_events,
    save_json,
)
from trajectory_metrics import (
    align_similarity,
    position_increment_metrics,
    runtime_summary,
)
from VO_speed_sweep import nearest_pairs, run_notebook


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "results" / "trajectory_report"
METHODS = ["ORB", "DSO"]
FILTERS = ["ESKF", "UKF"]
MODES = ["position", "increment", "position_increment"]
MODE_LABELS = {
    "position": "p",
    "increment": "ΔR",
    "position_increment": "p + ΔR",
}
COLORS = {
    "ORB_ESKF": "#d62728",
    "ORB_UKF": "#ff7f0e",
    "DSO_ESKF": "#2ca02c",
    "DSO_UKF": "#1f77b4",
}
GNSS_COLOR = "#111111"
CAMERA_COUNT = len(np.loadtxt(ROOT / "calib" / "times.txt"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 20,
    "axes.titlesize": 24,
})


def matrix_log(source_dir, method):
    """Читает прямой матричный экспорт; старый TUM преобразует один раз при сборке."""
    source_dir = Path(source_dir)
    prefix = method.lower()
    matrix_path = source_dir / f"{prefix}_matrix.npz"
    if matrix_path.is_file():
        with np.load(matrix_path) as data:
            times = data["timestamp"].copy()
            positions = data["position"].copy()
            rotations = data["rotation"].copy()
    else:
        trajectory = np.loadtxt(source_dir / f"{prefix}_tum.txt")
        times = trajectory[:, 0]
        positions = trajectory[:, 1:4]
        rotations = quat_to_rotation(trajectory[:, 4:8])
        np.savez(matrix_path, timestamp=times, position=positions, rotation=rotations)
    matrix = np.column_stack((times, positions, rotations.reshape(-1, 9)))
    np.savetxt(
        source_dir / f"{prefix}_matrix.txt", matrix,
        header="timestamp tx ty tz r00 r01 r02 r10 r11 r12 r20 r21 r22",
        comments="", fmt="%.17g",
    )
    return matrix


def copy_logs(source_dir, destination, method):
    destination.mkdir(parents=True, exist_ok=True)
    prefix = method.lower()
    for suffix in ["tum.txt", "matrix.txt", "matrix.npz", "summary.json", "metrics.csv"]:
        path = source_dir / f"{prefix}_{suffix}"
        if path.is_file():
            shutil.copy2(path, destination / path.name)


def plot_evaluation(path, evaluation, title, label, color):
    figure, axis = plt.subplots(figsize=(11, 8))
    reference = evaluation["reference"] - evaluation["reference"][0]
    estimated = evaluation["aligned"] - evaluation["reference"][0]
    axis.plot(reference[:, 0], reference[:, 1], "--", color=GNSS_COLOR, linewidth=2, label="ГНСС 1")
    axis.plot(estimated[:, 0], estimated[:, 1], color=color, linewidth=1.5, label=label)
    axis.scatter(0, 0, color="black", s=40)
    axis.set(xlabel="Восток от начала, м", ylabel="Север от начала, м", title=title)
    axis.axis("equal"); axis.margins(x=0)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def raw_vo_report(method, directory):
    source_dir = ROOT / "results" / "VO" / method
    matrix_log(source_dir, method)
    copy_logs(source_dir, directory, method)
    trajectory = np.loadtxt(source_dir / f"{method.lower()}_tum.txt")
    gnss = np.genfromtxt(ROOT / "results" / "GNSS" / "gnss_one.csv", delimiter=",", names=True)
    reference_xyz = np.column_stack([gnss[name] for name in ["east", "north", "up"]])
    source, reference, times = nearest_pairs(
        trajectory[:, 0], trajectory[:, 1:4], gnss["timestamp"], reference_xyz
    )
    aligned, scale, _, _ = align_similarity(source, reference, anchor_origin=True)
    reference = reference - reference[0]
    metrics, _, _ = position_increment_metrics(aligned, reference, times)
    metrics.update({
        "method": method, "alignment": "Sim(3) только для оценки формы",
        "sim3_scale": scale, "poses": len(trajectory),
        "completeness_percent": 100 * len(trajectory) / CAMERA_COUNT,
    })
    save_json(directory / "evaluation.json", metrics)
    evaluation = {"reference": reference, "aligned": aligned}
    plot_evaluation(
        directory / "trajectory_sim3.png", evaluation,
        f"{method}: визуальная одометрия, Sim(3)", method, COLORS[f"{method}_ESKF"],
    )
    return {
        "id": f"0{1 if method == 'ORB' else 2}", "scenario": f"VO_{method}",
        "directory": directory.name, "type": "VO", "alignment": "Sim(3)",
    }


def constant_speed_report(skip_vo_run=False):
    from VO_speed_sweep import evaluate as evaluate_speed

    directory = REPORT_DIR / "03_VO_constant_speed"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    evaluations = {}
    gnss_data = np.genfromtxt(
        ROOT / "results" / "GNSS" / "gnss_one.csv", delimiter=",", names=True,
    )
    gnss = {
        "timestamp": gnss_data["timestamp"],
        "xyz": np.column_stack([gnss_data[name] for name in ["east", "north", "up"]]),
    }

    for method in METHODS:
        if not skip_vo_run:
            run_notebook(method, 34.0, force=True)
            run_notebook(method, 35.0, force=True)
        for speed in [34.0, 35.0]:
            source_dir = ROOT / "results" / "VO" / "speed_sweep" / f"{method}_speed_{speed:g}"
            matrix = matrix_log(source_dir, method)
            copy_logs(source_dir, directory / f"{method}_speed_{speed:g}", method)

            # Единый протокол VO: Sim(3) после расчёта, без возврата поправки в алгоритм.
            metrics, aligned, reference = evaluate_speed(method, speed, gnss, CAMERA_COUNT)
            result = {
                "timestamp": matrix[:, 0], "p": matrix[:, 1:4],
                "position_covariance": np.tile(np.eye(3), (len(matrix), 1, 1)),
            }
            unscaled = evaluate_result(result, gnss_data)["primary"]
            row = {
                "method": method, "speed_kmh": speed,
                "poses": len(matrix), "completeness_percent": metrics["completeness_percent"],
                "ATE_RMSE": metrics["ATE_RMSE"], "RPE_RMSE_1s": metrics["RPE_RMSE_1s"],
                "Sim3_scale": metrics["sim3_scale"],
                "unscaled_ATE_RMSE": unscaled["ATE_RMSE"],
                "alignment": "Sim(3), общее начало; только для оценки после VO",
            }
            rows.append(row)
            evaluations[(method, speed)] = (aligned, reference)
            print(
                f"{method}, {speed:g} км/ч: ATE Sim(3)={row['ATE_RMSE']:.3f} м, "
                f"полнота={row['completeness_percent']:.2f}%", flush=True,
            )

    with (directory / "constant_speed_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best_by_method = {}
    for method in METHODS:
        candidates = [row for row in rows if row["method"] == method]
        complete = [row for row in candidates if row["completeness_percent"] >= 95.0]
        best_by_method[method] = min(complete or candidates, key=lambda row: row["ATE_RMSE"])

    complete = [row for row in rows if row["completeness_percent"] >= 95.0]
    best_overall = min(complete or rows, key=lambda row: row["ATE_RMSE"])
    save_json(directory / "constant_speed_summary.json", {
        "selection": "Сначала полнота не менее 95%, затем минимум ATE после Sim(3)",
        "best_by_method": best_by_method, "best_overall": best_overall,
        "speed_constraint": "В VO задаёт длину шага; в ESKF/UKF применяется отдельное ограничение квадрата скорости",
    })

    for method in METHODS:
        figure, axis = plt.subplots(figsize=(12, 8))
        for speed, color in [(34.0, "#1f77b4"), (35.0, "#d62728")]:
            estimated, reference = evaluations[(method, speed)]
            axis.plot(
                estimated[:, 0], estimated[:, 1], color=color, linewidth=1.4,
                label=f"{speed:g} км/ч",
            )
            axis.plot(
                reference[:, 0], reference[:, 1], "--", color=GNSS_COLOR, linewidth=2,
                label="ГНСС 1" if speed == 34.0 else "_nolegend_",
            )
        axis.scatter(reference[0, 0], reference[0, 1], color="black", s=40)
        axis.set(
            xlabel="Восток ENU, м", ylabel="Север ENU, м",
            title=f"{method}: постоянная скорость, оценка после Sim(3)",
        )
        axis.axis("equal")
        axis.margins(x=0)
        axis.grid(alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(directory / f"constant_speed_{method.lower()}.png", dpi=180, bbox_inches="tight")
        plt.close(figure)

    return {
        "id": "03", "scenario": "VO_constant_speed", "directory": directory.name,
        "type": "VO_speed_comparison", "speeds_kmh": [34.0, 35.0],
        "separate_figures": ["constant_speed_orb.png", "constant_speed_dso.png"],
    }


class ReportExperiment(FusionExperiment):
    def __init__(self, *args, cutoff=7.0, mount_x_deg=-16.5, mount_z_deg=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.cutoff = cutoff
        self.mount_x_deg = mount_x_deg
        self.mount_z_deg = mount_z_deg

    def load_raw_inputs(self):
        self.raw_imu = np.genfromtxt(ROOT / "results" / "IMU" / "imu_raw.csv", delimiter=",", names=True)
        self.vo = {
            method: matrix_log(ROOT / "results" / "VO" / method, method)
            for method in METHODS
        }
        self.gnss = {
            name: np.genfromtxt(ROOT / "results" / "GNSS" / f"gnss_{suffix}.csv", delimiter=",", names=True)
            for name, suffix in [("ГНСС 1", "one")]
        }

    def preprocess_imu(self):
        from imu_preprocessing import plot_imu_diagnostics, save_numeric_csv
        from ins_vo_fusion import prepare_imu

        self.imu = filter_imu_signals(
            self.raw_imu, cutoff=self.cutoff,
            taps=PREPROCESSING["taps"], target_rate=PREPROCESSING["target_rate"],
        )
        save_numeric_csv(self.imu, self.directory / "preprocessed_imu.csv")
        prepared = prepare_imu(self.imu, self.base_config())
        plot_imu_diagnostics(
            self.raw_imu, self.imu, prepared, self.cutoff, self.directory,
        )
        return self.imu

    def base_config(self):
        return replace(
            super().base_config(),
            mount_x_deg=self.mount_x_deg,
            mount_z_deg=self.mount_z_deg,
        )


def case_name(index, method, mode, filter_name):
    return f"{index:02d}_{method}_{mode}_{filter_name}"


def scenario_label(scenario):
    """Короткая подпись без числового индекса сценария."""
    parts = scenario.split("_")
    mode = "_".join(parts[2:-1])
    return f"{parts[1]}_{parts[-1]}: {MODE_LABELS[mode]}"


def run_filter_case(
    experiment, index, method, mode, filter_name, manifest, metric_rows,
    constant_speed_mps=None,
):
    scenario = case_name(index, method, mode, filter_name)
    directory = REPORT_DIR / scenario
    directory.mkdir(parents=True, exist_ok=True)
    initialization = experiment.visual_initialization[method]
    if not initialization["alignment"]["quality_pass"]:
        raise RuntimeError(f"Согласование карты не прошло проверку: {method}")

    config = replace(
        experiment.base_config(),
        initial_log_scale=initialization["initial_log_scale"],
        R_WV=initialization["R_WV"].copy(),
        t_WV=initialization["t_WV"].copy(),
        calibration_status=initialization["calibration_status"],
        use_vo_updates=mode in ("position", "position_increment"),
        use_vo_increment_updates=mode in ("increment", "position_increment"),
        use_vo_orientation_updates=False,
        constant_speed_mps=constant_speed_mps,
        scenario=scenario,
    )
    result = run_filter(experiment.imu, experiment.vo[method], config, filter_name)
    arrays = {
        key: value for key, value in result.items()
        if key not in ["diagnostics", "orientation_events", "visual_events", "visual_orientation_events", "increment_events", "constant_speed_events"]
    }
    np.savez_compressed(directory / "state.npz", **arrays)
    save_filter_csv(result, directory / "state.csv")
    save_events(directory / "orientation_events.csv", result["orientation_events"])
    save_events(directory / "visual_events.csv", result["visual_events"])
    save_events(directory / "visual_orientation_events.csv", result["visual_orientation_events"])
    save_events(directory / "increment_events.csv", result["increment_events"])
    save_events(directory / "constant_speed_events.csv", result["constant_speed_events"])
    save_json(directory / "diagnostics.json", result["diagnostics"])
    save_json(directory / "config.json", asdict(config))

    matrix = experiment.vo[method]
    np.savez(
        directory / "vo_matrix.npz",
        timestamp=matrix[:, 0], position=matrix[:, 1:4], rotation=matrix[:, 4:13].reshape(-1, 3, 3),
    )
    for reference_name, reference in experiment.gnss.items():
        evaluation = evaluate_result(result, reference)
        metric_rows.append({
            "scenario": scenario, "vo": method, "mode": mode, "filter": filter_name,
            **metric_row(scenario, reference_name, evaluation),
        })
        if reference_name == "ГНСС 1":
            np.savez_compressed(
                directory / "aligned_gnss1.npz",
                timestamp=evaluation["time"], reference=evaluation["reference"],
                aligned=evaluation["aligned"], sim3_aligned=evaluation["sim3_aligned"],
                errors=evaluation["errors"], nees_values=evaluation["nees_values"],
            )
            plot_evaluation(
                directory / "trajectory.png", evaluation,
                scenario_label(scenario), scenario_label(scenario),
                COLORS[f"{method}_{filter_name}"],
            )
            figure, axis = plt.subplots(figsize=(12, 6))
            axis.plot(
                evaluation["time"] - evaluation["time"][0],
                np.linalg.norm(evaluation["errors"], axis=1),
                color=COLORS[f"{method}_{filter_name}"],
            )
            axis.set(xlabel="Время, с", ylabel="Ошибка положения, м", xlim=(0, evaluation["time"][-1] - evaluation["time"][0]))
            axis.grid(alpha=0.25)
            figure.tight_layout()
            figure.savefig(directory / "position_error.png", dpi=180, bbox_inches="tight")
            plt.close(figure)

    counts = result["diagnostics"]["counts"]
    print(
        f"{scenario}: ATE={metric_rows[-1]['primary_ATE_RMSE']:.3f} м, "
        f"ΔR принято={counts['vo_increment_rotation_accepted']}", flush=True,
    )
    manifest.append({
        "id": f"{index:02d}", "scenario": scenario, "directory": directory.name,
        "type": "fusion", "vo": method, "mode": mode, "filter": filter_name,
        "matrix_input": True, "state_error_dimension": ERROR_SIZE,
        "constant_speed_constraint": constant_speed_mps is not None,
    })
    return result


def plot_all_cases(manifest, metric_rows):
    figure, axes = plt.subplots(3, 4, figsize=(23, 17))
    for row_index, mode in enumerate(MODES):
        for column_index, (method, filter_name) in enumerate((method, filter_name) for method in METHODS for filter_name in FILTERS):
            scenario = case_name(4 + row_index * 4 + column_index, method, mode, filter_name)
            item = next(item for item in manifest if item.get("scenario") == scenario)
            with np.load(REPORT_DIR / item["directory"] / "aligned_gnss1.npz") as data:
                reference = data["reference"] - data["reference"][0]
                aligned = data["aligned"] - data["reference"][0]
            axis = axes[row_index, column_index]
            axis.plot(reference[:, 0], reference[:, 1], "--", color=GNSS_COLOR, label="ГНСС 1")
            axis.plot(aligned[:, 0], aligned[:, 1], color=COLORS[f"{method}_{filter_name}"], label=f"{method}_{filter_name}")
            axis.set(title=scenario_label(scenario), xlabel="Восток, м", ylabel="Север, м")
            axis.axis("equal"); axis.margins(x=0)
            axis.grid(alpha=0.25)
            axis.legend(fontsize=20)
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "all_trajectories.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(17, 8))
    x = np.arange(len(MODES))
    width = 0.18
    for index, (method, filter_name) in enumerate((method, filter_name) for method in METHODS for filter_name in FILTERS):
        values = []
        for mode in MODES:
            scenario = next(item["scenario"] for item in manifest if item["type"] == "fusion" and item["mode"] == mode and item["vo"] == method and item["filter"] == filter_name)
            row = next(row for row in metric_rows if row["scenario"] == scenario and row["reference"] == "ГНСС 1")
            values.append(float(row["primary_ATE_RMSE"]))
        axis.bar(x + (index - 1.5) * width, values, width, label=f"{method}_{filter_name}", color=COLORS[f"{method}_{filter_name}"])
    for scenario, color, style in [
        ("16_INS_ONLY", "black", "--"),
        ("17_INS_ONLY_8HZ", "#9467bd", ":"),
    ]:
        baseline = next(
            (row for row in metric_rows if row["scenario"] == scenario and row["reference"] == "ГНСС 1"),
            None,
        )
        if baseline is not None:
            ate = float(baseline["primary_ATE_RMSE"])
            cutoff = 7 if scenario == "16_INS_ONLY" else 8
            axis.axhline(
                ate, color=color, linestyle=style, linewidth=2,
                label=f"БИНС без VO, {cutoff} Гц: {ate:.3f} м",
            )
    axis.set_xticks(x, [MODE_LABELS[mode] for mode in MODES])
    axis.set(ylabel="ATE RMSE для ГНСС 1, м", title="Сравнение трёх схем комплексирования")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(REPORT_DIR / "fusion_metrics_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Единый отчёт: 15 журналов VO и ESKF/UKF")
    parser.add_argument("--skip-vo-run", action="store_true", help="Не запускать VO при 34 км/ч повторно")
    parser.add_argument("--force", action="store_true", help="Удалить прежний каталог trajectory_report")
    args = parser.parse_args()
    if args.force and REPORT_DIR.exists():
        shutil.rmtree(REPORT_DIR)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = [raw_vo_report("ORB", REPORT_DIR / "01_VO_ORB")]
    manifest.append(raw_vo_report("DSO", REPORT_DIR / "02_VO_DSO"))
    manifest.append(constant_speed_report(skip_vo_run=args.skip_vo_run))

    workspace = REPORT_DIR / "_workspace"
    experiment = ReportExperiment(
        "trajectory_report",
        initial_speed_kmh=35.0,
        use_vo_rotation=False,
        output_dir=workspace,
    )
    experiment.load_inputs()

    metric_rows = []
    index = 4
    for mode in MODES:
        for method in METHODS:
            for filter_name in FILTERS:
                run_filter_case(experiment, index, method, mode, filter_name, manifest, metric_rows)
                index += 1

    with (REPORT_DIR / "fusion_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    save_json(REPORT_DIR / "fusion_metrics.json", metric_rows)
    plot_all_cases(manifest, metric_rows)

    best_by_mode = {}
    for mode in MODES:
        candidates = [row for row in metric_rows if row["mode"] == mode and row["reference"] == "ГНСС 1"]
        best_by_mode[mode] = min(candidates, key=lambda row: row["primary_ATE_RMSE"])
    save_json(REPORT_DIR / "summary.json", {
        "scenarios": len(manifest),
        "state_error_dimension": ERROR_SIZE,
        "nominal_state": "p,v,R,b_g,b_a,λ; минимальная ошибка имеет 16 компонент",
        "initial_speed_kmh": 35.0,
        "constant_speed_in_fusion": False,
        "best_by_mode": best_by_mode,
    })
    save_json(REPORT_DIR / "manifest.json", manifest)
    save_json(REPORT_DIR / "status.json", {
        "status": "completed", "scenarios": len(manifest),
        "directories": [item["directory"] for item in manifest],
    })
    shutil.rmtree(workspace)
    assert len(manifest) == 15
    print(f"Готово: {REPORT_DIR}; сценариев: {len(manifest)}")


if __name__ == "__main__":
    main()
