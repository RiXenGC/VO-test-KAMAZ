#!/usr/bin/env python3

import csv
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.spatial.transform import Rotation

from imu_preprocessing import filter_imu_signals, plot_imu_diagnostics, save_numeric_csv
from ins_vo_fusion import (
    FilterConfig,
    motion_map_alignment,
    prepare_imu,
    quat_to_rotation,
    run_filter,
    save_filter_csv,
    visual_relative_rotations,
)
from run_fusion import PREPROCESSING, evaluate_result, metric_row, save_events, save_json
from trajectory_metrics import runtime_summary


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "orientation_report"
INITIAL_SPEED = 35.0 / 3.6
SEGMENT_S = 10.0
SCENARIOS = {
    "01_INS_ONLY": {"label": "БИНС без VO", "visual": False, "reset": False},
    "02_ORB_R": {"label": "БИНС + прямая ORB R", "visual": True, "reset": False},
    "03_ORB_R_RESET": {"label": "БИНС + ORB R с переопорой", "visual": True, "reset": True},
}
COLORS = {"01_INS_ONLY": "#333333", "02_ORB_R": "#2ca02c", "03_ORB_R_RESET": "#d62728"}
EVENT_KEYS = [
    "orientation_events", "visual_events", "visual_orientation_events",
    "orientation_anchor_events", "increment_events", "constant_speed_events",
]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 20,
    "axes.titlesize": 24,
})


def config_for(name, rotation_wv):
    definition = SCENARIOS[name]
    return FilterConfig(
        initial_velocity=np.array([0.0, INITIAL_SPEED, 0.0]),
        initial_log_scale=0.0,
        mount_x_deg=-16.5,
        mount_z_deg=0.5,
        scale_mode="frozen",
        use_orientation_updates=False,
        use_imu_orientation_message=True,
        gravity_W=np.array([0.0, 0.0, -9.80665]),
        use_vo_updates=False,
        use_vo_increment_updates=False,
        use_vo_rotation_increment_updates=False,
        use_vo_orientation_updates=definition["visual"],
        vo_orientation_vertical_only=False,
        vo_orientation_segment_s=SEGMENT_S if definition["reset"] else None,
        constant_speed_mps=None,
        R_WV=rotation_wv.copy(),
        t_WV=np.zeros(3),
        t_BC=np.zeros(3),
        scenario=name,
        time_policy="skip_duplicates",
    )


def prepare_data():
    """Общие входы, предобработка БИНС и согласование ORB без ГНСС."""
    raw_imu = np.genfromtxt(
        ROOT / "results" / "IMU" / "imu_raw.csv", delimiter=",", names=True,
    )
    imu = filter_imu_signals(
        raw_imu, cutoff=PREPROCESSING["cutoff"], taps=PREPROCESSING["taps"],
        target_rate=PREPROCESSING["target_rate"],
    )
    save_numeric_csv(imu, OUTPUT_DIR / "preprocessed_imu.csv")

    with np.load(ROOT / "results" / "VO" / "ORB" / "orb_matrix.npz") as data:
        times = data["timestamp"].copy()
        positions = data["position"].copy()
        rotations = data["rotation"].copy()
    assert rotations.shape == (len(times), 3, 3)
    assert np.all(np.diff(times) > 0)
    assert np.isfinite(rotations).all() and np.isfinite(positions).all()
    orthogonality = np.linalg.norm(rotations.transpose(0, 2, 1) @ rotations - np.eye(3), axis=(1, 2))
    assert orthogonality.max() < 1e-6
    assert np.allclose(np.linalg.det(rotations), 1.0, atol=1e-6)

    matrix_text = np.loadtxt(
        ROOT / "results" / "VO" / "ORB" / "orb_matrix.txt", skiprows=1,
    )
    assert matrix_text.shape == (len(times), 13)
    position_error = float(np.max(np.abs(matrix_text[:, 1:4] - positions)))
    rotation_error = float(np.max(np.abs(matrix_text[:, 4:13].reshape(-1, 3, 3) - rotations)))
    assert position_error < 1e-6 and rotation_error < 1e-6
    save_json(OUTPUT_DIR / "input_validation.json", {
        "orientation_input": "Прямой матричный экспорт ORB",
        "vo_samples": len(times),
        "vo_duration_s": float(times[-1] - times[0]),
        "vo_strictly_increasing": True,
        "max_rotation_orthogonality_error": float(orthogonality.max()),
        "max_matrix_text_position_difference": position_error,
        "max_matrix_text_rotation_difference": rotation_error,
        "position_used_as_filter_measurement": False,
        "scale_estimation": "Не выполняется; λ=0 сохранён только для совместимости",
        "imu_samples": len(imu),
        "gnss_loaded": False,
    })

    base_config = config_for("01_INS_ONLY", np.eye(3))
    prepared = prepare_imu(imu, base_config)
    plot_imu_diagnostics(raw_imu, imu, prepared, PREPROCESSING["cutoff"], OUTPUT_DIR)
    vo = np.column_stack((times, positions, rotations.reshape(-1, 9)))
    rotation_wv, alignment = motion_map_alignment(
        vo, prepared["gravity"], imu["timestamp"],
        prepared["relative_rotations"], window_s=10.0,
    )
    save_json(OUTPUT_DIR / "map_alignment.json", alignment)
    if not alignment["quality_pass"]:
        raise RuntimeError("Согласование визуальной карты не прошло проверку качества")
    return imu, vo, prepared, rotation_wv, alignment


def check_result(result, name):
    """Проверяет состояние и фактически сработавшие каналы после всего проезда."""
    for key in [
        "timestamp", "p", "v", "q", "bg", "ba", "log_scale", "scale",
        "position_std", "velocity_std", "orientation_std", "position_covariance",
        "covariance_min_eig", "covariance_negative_eigs",
        "orientation_nis", "vo_orientation_nis", "constant_speed_nis",
    ]:
        assert np.isfinite(result[key]).all(), f"{name}: NaN/Inf в {key}"

    rotations = quat_to_rotation(result["q"])
    orthogonality = np.linalg.norm(
        rotations.transpose(0, 2, 1) @ rotations - np.eye(3), axis=(1, 2),
    )
    assert orthogonality.max() < 1e-6
    assert np.allclose(np.linalg.det(rotations), 1.0, atol=1e-6)
    assert not np.any(result["covariance_negative_eigs"] > 0)
    assert np.all(result["log_scale"] == 0.0)
    assert np.all(result["scale"] == 1.0)

    counts = result["diagnostics"]["counts"]
    assert counts["vo_accepted"] == 0
    assert counts["vo_increment_translation_accepted"] == 0
    assert counts["vo_increment_rotation_accepted"] == 0
    assert counts["constant_speed_accepted"] == 0
    assert counts["orientation_accepted"] == 0
    assert counts["orientation_rejected"] == 0
    assert not result["orientation_events"]
    assert not result["visual_events"]
    assert not result["increment_events"]
    assert not result["constant_speed_events"]
    assert not result["diagnostics"]["scale_clamp_events"]
    assert all(event["policy"] != "clamp" for event in result["diagnostics"]["time_events"])

    visual = SCENARIOS[name]["visual"]
    reset = SCENARIOS[name]["reset"]
    assert bool(result["visual_orientation_events"]) == visual
    assert bool(result["orientation_anchor_events"]) == reset
    if visual:
        assert counts["vo_orientation_accepted"] > 0
    if reset:
        assert counts["vo_orientation_anchor"] >= 2

    return {
        "finite_state_and_covariance": True,
        "max_rotation_orthogonality_error": float(orthogonality.max()),
        "covariance_min_eigenvalue": float(result["covariance_min_eig"].min()),
        "covariance_negative_eigenvalue_samples": int(np.sum(result["covariance_negative_eigs"] > 0)),
        "scale_clamp_events": 0,
        "counts": counts,
        "orientation_segment_s": SEGMENT_S if reset else None,
    }


def save_figure(figure, path):
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_case(imu, vo, rotation_wv, name, gnss):
    """ГНСС используется только после полного завершения фильтра."""
    directory = OUTPUT_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    config = config_for(name, rotation_wv)
    visual_input = vo if SCENARIOS[name]["visual"] else None
    result = run_filter(imu, visual_input, config=config, method="ESKF")
    health = check_result(result, name)

    arrays = {
        key: value for key, value in result.items()
        if key not in ["diagnostics", *EVENT_KEYS]
    }
    np.savez_compressed(directory / "state.npz", **arrays)
    save_filter_csv(result, directory / "state.csv")
    for key in EVENT_KEYS:
        save_events(directory / f"{key}.csv", result[key])
    save_json(directory / "orientation_anchor_events.json", result["orientation_anchor_events"])
    save_json(directory / "diagnostics.json", result["diagnostics"])
    save_json(directory / "config.json", asdict(config))
    save_json(directory / "health.json", health)

    evaluation = evaluate_result(result, gnss)
    runtime = runtime_summary(result)
    row = {
        "name": name, "label": SCENARIOS[name]["label"], "filter": "ESKF",
        **metric_row(name, "ГНСС 1", evaluation),
        "step_mean_ms": runtime["step_s"]["mean"] * 1000,
        "step_p95_ms": runtime["step_s"]["p95"] * 1000,
        "T_seq_over_T_cpu": runtime["sequence_over_cpu"],
    }
    with (directory / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    save_json(directory / "metrics.json", [row])
    np.savez_compressed(
        directory / "aligned_gnss1.npz", timestamp=evaluation["time"],
        reference=evaluation["reference"], aligned=evaluation["aligned"],
        errors=evaluation["errors"], nees_values=evaluation["nees_values"],
    )

    reference = evaluation["reference"] - evaluation["reference"][0]
    estimated = evaluation["aligned"] - evaluation["reference"][0]
    figure, axis = plt.subplots(figsize=(11, 8))
    axis.plot(reference[:, 0], reference[:, 1], "k--", linewidth=2, label="ГНСС 1")
    axis.plot(estimated[:, 0], estimated[:, 1], color=COLORS[name], label=SCENARIOS[name]["label"])
    axis.scatter(0, 0, color="black", s=40)
    axis.set(xlabel="Восток от начала, м", ylabel="Север от начала, м", title=SCENARIOS[name]["label"])
    axis.axis("equal")
    axis.margins(x=0)
    axis.grid(alpha=0.25)
    axis.legend()
    save_figure(figure, directory / "trajectory.png")

    figure, axis = plt.subplots(figsize=(12, 6))
    time = evaluation["time"] - evaluation["time"][0]
    axis.plot(time, np.linalg.norm(evaluation["errors"], axis=1), color=COLORS[name])
    axis.set(xlabel="Время, с", ylabel="Ошибка положения, м", xlim=(0, time[-1]))
    axis.margins(x=0)
    axis.grid(alpha=0.25)
    save_figure(figure, directory / "position_error.png")

    print(
        f"{name}: ATE={row['primary_ATE_RMSE']:.6f} м, "
        f"RPE 1 с={row['primary_RPE_RMSE_1s']:.6f} м, "
        f"R принято={health['counts']['vo_orientation_accepted']}, "
        f"опор={health['counts']['vo_orientation_anchor']}",
        flush=True,
    )
    return {"result": result, "evaluation": evaluation, "metrics": row, "health": health}


def plot_trajectories_and_errors(cases):
    figure, axis = plt.subplots(figsize=(13, 9))
    for name, case in cases.items():
        evaluation = case["evaluation"]
        reference = evaluation["reference"] - evaluation["reference"][0]
        estimated = evaluation["aligned"] - evaluation["reference"][0]
        if name == "01_INS_ONLY":
            axis.plot(reference[:, 0], reference[:, 1], "k--", linewidth=2.4, label="ГНСС 1")
        axis.plot(estimated[:, 0], estimated[:, 1], color=COLORS[name], linewidth=1.7, label=SCENARIOS[name]["label"])
    axis.scatter(0, 0, color="black", s=45)
    axis.set(xlabel="Восток от начала, м", ylabel="Север от начала, м")
    axis.axis("equal")
    axis.margins(x=0)
    axis.grid(alpha=0.25)
    axis.legend()
    save_figure(figure, OUTPUT_DIR / "trajectories_comparison.png")

    figure, axis = plt.subplots(figsize=(13, 7))
    for name, case in cases.items():
        evaluation = case["evaluation"]
        time = evaluation["time"] - evaluation["time"][0]
        axis.plot(time, np.linalg.norm(evaluation["errors"], axis=1), color=COLORS[name], label=SCENARIOS[name]["label"])
    axis.set(xlabel="Время, с", ylabel="Ошибка положения, м")
    axis.margins(x=0)
    axis.grid(alpha=0.25)
    axis.legend()
    save_figure(figure, OUTPUT_DIR / "position_errors_comparison.png")


def euler_degrees(rotations):
    """Углы Эйлера используются только для отображения, не внутри фильтра."""
    angles = Rotation.from_matrix(rotations).as_euler("xyz", degrees=True)
    angles[:, 2] = np.degrees(np.unwrap(np.radians(angles[:, 2])))
    return angles


def plot_orientation(cases, vo, prepared, rotation_wv):
    imu_angles = euler_degrees(quat_to_rotation(cases["01_INS_ONLY"]["result"]["q"]))
    vo_angles = euler_degrees(visual_relative_rotations(vo, rotation_wv))
    direct_angles = euler_degrees(quat_to_rotation(cases["02_ORB_R"]["result"]["q"]))
    reset_angles = euler_degrees(quat_to_rotation(cases["03_ORB_R_RESET"]["result"]["q"]))
    time_imu = cases["01_INS_ONLY"]["result"]["timestamp"].copy()
    time_imu -= time_imu[0]
    time_vo = vo[:, 0] - vo[0, 0]

    figure, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
    for index, label in enumerate(["Крен", "Тангаж", "Курс"]):
        axis = axes[index]
        axis.plot(time_imu, imu_angles[:, index], color="#333333", linewidth=1.1, label="БИНС: интегрирование ω")
        axis.plot(time_vo, vo_angles[:, index], color="#2ca02c", linewidth=1.1, label="ORB R от начального кадра")
        axis.plot(time_imu, direct_angles[:, index], color="#1f77b4", linewidth=1.1, label="ESKF: прямая ORB R")
        axis.plot(time_imu, reset_angles[:, index], color="#d62728", linewidth=1.1, label="ESKF: переопора 10 с")
        for boundary in np.arange(SEGMENT_S, time_imu[-1], SEGMENT_S):
            axis.axvline(boundary, color="#999999", linestyle=":", linewidth=1.0)
        axis.set(ylabel=f"{label}, °")
        axis.grid(alpha=0.25)
        axis.margins(x=0)
    axes[0].legend()
    axes[-1].set_xlabel("Время, с")
    save_figure(figure, OUTPUT_DIR / "orientation_timeseries.png")


def plot_orientation_diagnostics(cases):
    figure, axes = plt.subplots(2, 1, figsize=(16, 11), sharex=True)
    for name in ["02_ORB_R", "03_ORB_R_RESET"]:
        result = cases[name]["result"]
        events = result["visual_orientation_events"]
        time = np.array([event["imu_timestamp"] for event in events]) - result["timestamp"][0]
        residual = np.array([np.linalg.norm(event["innovation"]) for event in events])
        nis = np.array([event["NIS"] for event in events])
        accepted = np.array([event["accepted"] for event in events], dtype=bool)
        axes[0].plot(time, residual, color=COLORS[name], linewidth=1.2, label=SCENARIOS[name]["label"])
        axes[1].scatter(time[accepted], nis[accepted], s=20, color=COLORS[name], label=f"{SCENARIOS[name]['label']}: принято")
        axes[1].scatter(time[~accepted], nis[~accepted], s=60, marker="x", color=COLORS[name], label=f"{SCENARIOS[name]['label']}: отклонено")
    for event in cases["03_ORB_R_RESET"]["result"]["orientation_anchor_events"]:
        boundary = event["imu_timestamp"] - cases["03_ORB_R_RESET"]["result"]["timestamp"][0]
        axes[0].axvline(boundary, color="#999999", linestyle=":", linewidth=1.2)
    axes[0].set(ylabel="||e_R||, рад", title="Ориентационная невязка; вертикальные линии — новые опоры")
    axes[1].axhline(30.0, color="black", linestyle="--", label="NIS-порог 30")
    axes[1].set(xlabel="Время, с", ylabel="NIS", yscale="log", title="Принятие и отбраковка; опоры не считаются измерениями")
    for axis in axes:
        axis.margins(x=0)
        axis.grid(alpha=0.25)
        axis.legend()
    save_figure(figure, OUTPUT_DIR / "orientation_diagnostics.png")


def box(axis, center, text, width=0.20, height=0.12, color="#f4f4f4"):
    patch = FancyBboxPatch(
        (center[0] - width / 2, center[1] - height / 2), width, height,
        boxstyle="round,pad=0.012", facecolor=color, edgecolor="black", linewidth=1.3,
    )
    axis.add_patch(patch)
    axis.text(*center, text, ha="center", va="center", fontsize=16)


def arrow(axis, start, end):
    axis.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "linewidth": 1.5})


def plot_scheme():
    figure, axis = plt.subplots(figsize=(18, 9))
    axis.set(xlim=(-0.05, 1.08), ylim=(0, 1))
    axis.axis("off")
    for center, text in [
        ((0.08, 0.70), "БИНС"),
        ((0.30, 0.70), "Монтажное\nпреобразование"),
        ((0.53, 0.70), "Инерциальный\nпрогноз"),
        ((0.75, 0.70), "ESKF"),
        ((0.95, 0.70), "Траектория"),
    ]:
        box(axis, center, text)
    for start, end in [(0.17, 0.21), (0.39, 0.44), (0.62, 0.66), (0.84, 0.86)]:
        arrow(axis, (start, 0.70), (end, 0.70))

    box(axis, (0.25, 0.34), "Начальная ориентация\nиз кватерниона БИНС", color="#e8f0fb")
    box(axis, (0.55, 0.42), "Прямая ORB R\nот кадра 0", color="#eaf5e8")
    box(axis, (0.55, 0.15), "ORB R с переопорой\nот текущей оценки ESKF", color="#fff0e5")
    box(axis, (0.10, 0.12), "ГНСС 1", color="#eeeeee")
    box(axis, (0.90, 0.18), "Внешняя оценка\nATE / RPE", color="#eeeeee")
    arrow(axis, (0.34, 0.39), (0.69, 0.64))
    arrow(axis, (0.62, 0.47), (0.72, 0.64))
    arrow(axis, (0.62, 0.20), (0.72, 0.64))
    arrow(axis, (0.95, 0.64), (0.90, 0.25))
    arrow(axis, (0.19, 0.12), (0.81, 0.17))
    axis.text(0.5, 0.94, "Два варианта визуальной ориентационной коррекции", ha="center", fontsize=24)
    save_figure(figure, OUTPUT_DIR / "fusion_scheme.png")


def save_tables(cases):
    rows = [case["metrics"] for case in cases.values()]
    with (OUTPUT_DIR / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(OUTPUT_DIR / "metrics.json", rows)

    diagnostic_rows = []
    for name, case in cases.items():
        result = case["result"]
        counts = result["diagnostics"]["counts"]
        orientation_nis = result["vo_orientation_nis"]
        total = counts["vo_orientation_accepted"] + counts["vo_orientation_rejected"]
        diagnostic_rows.append({
            "scenario": name,
            "visual_orientation_accepted": counts["vo_orientation_accepted"],
            "visual_orientation_rejected": counts["vo_orientation_rejected"],
            "visual_orientation_acceptance_percent": 100 * counts["vo_orientation_accepted"] / max(total, 1),
            "visual_orientation_NIS_median": float(np.median(orientation_nis)) if len(orientation_nis) else np.nan,
            "visual_orientation_NIS_p95": float(np.percentile(orientation_nis, 95)) if len(orientation_nis) else np.nan,
            "orientation_anchors": counts["vo_orientation_anchor"],
            "NEES_mean": case["evaluation"]["nees"]["NEES_mean"],
            "NEES_p95": case["evaluation"]["nees"]["NEES_p95"],
            "NEES_exceed_ratio": case["evaluation"]["nees"]["NEES_exceed_ratio"],
            "covariance_negative_eigenvalue_samples": case["health"]["covariance_negative_eigenvalue_samples"],
        })
    with (OUTPUT_DIR / "diagnostic_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diagnostic_rows[0]))
        writer.writeheader()
        writer.writerows(diagnostic_rows)
    save_json(OUTPUT_DIR / "diagnostic_metrics.json", diagnostic_rows)

    flags = []
    for name in cases:
        config = asdict(config_for(name, np.eye(3)))
        flags.append({
            "scenario": name,
            "use_imu_orientation_message": config["use_imu_orientation_message"],
            "use_imu_orientation_update": config["use_orientation_updates"],
            "gravity_W": config["gravity_W"].tolist(),
            "t_WV": config["t_WV"].tolist(),
            "t_BC": config["t_BC"].tolist(),
            "vo_position": config["use_vo_updates"],
            "vo_translation_increment": config["use_vo_increment_updates"],
            "vo_rotation_increment": config["use_vo_rotation_increment_updates"],
            "vo_orientation": config["use_vo_orientation_updates"],
            "orientation_segment_s": config["vo_orientation_segment_s"],
            "constant_speed_mps": config["constant_speed_mps"],
            "scale_mode": config["scale_mode"],
        })
    with (OUTPUT_DIR / "scenario_flags.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flags[0]))
        writer.writeheader()
        writer.writerows(flags)

    base = asdict(config_for("01_INS_ONLY", np.eye(3)))
    keys = [
        "gyro_noise", "accel_noise", "gyro_bias_walk", "accel_bias_walk",
        "initial_position_std", "initial_velocity_std", "initial_orientation_std",
        "initial_gyro_bias_std", "initial_accel_bias_std", "orientation_std",
        "orientation_stride", "orientation_nis_gate", "vo_orientation_std",
        "vo_orientation_stride", "vo_orientation_nis_gate", "scale_mode",
        "use_orientation_updates", "use_imu_orientation_message", "gravity_W",
        "initial_velocity", "t_WV", "t_BC",
    ]
    with (OUTPUT_DIR / "filter_parameters.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["parameter", "value"])
        writer.writeheader()
        writer.writerows({"parameter": key, "value": base[key]} for key in keys)

    figure, axes = plt.subplots(1, 2, figsize=(15, 6))
    labels = ["БИНС", "Прямая\nORB R", "ORB R\nпереопора 10 с"]
    for axis, metric, title in [
        (axes[0], "primary_ATE_RMSE", "ATE RMSE относительно ГНСС 1"),
        (axes[1], "primary_RPE_RMSE_1s", "RPE RMSE за 1 с"),
    ]:
        axis.bar(labels, [case["metrics"][metric] for case in cases.values()], color=list(COLORS.values()))
        axis.set(ylabel="м", title=title)
        axis.grid(axis="y", alpha=0.25)
    save_figure(figure, OUTPUT_DIR / "metrics_comparison.png")

    base_metrics = cases["01_INS_ONLY"]["metrics"]
    direct_metrics = cases["02_ORB_R"]["metrics"]
    reset_metrics = cases["03_ORB_R_RESET"]["metrics"]
    reset_diagnostics = diagnostic_rows[-1]
    candidate = {
        "ATE_below_INS": reset_metrics["primary_ATE_RMSE"] < base_metrics["primary_ATE_RMSE"],
        "RPE_not_above_INS": reset_metrics["primary_RPE_RMSE_1s"] <= base_metrics["primary_RPE_RMSE_1s"],
        "visual_acceptance_at_least_50_percent": reset_diagnostics["visual_orientation_acceptance_percent"] >= 50.0,
        "NEES_not_predominantly_above_threshold": reset_diagnostics["NEES_exceed_ratio"] <= 0.5,
        "numerical_checks_pass": True,
    }
    candidate["accepted_as_improvement"] = all(candidate.values())

    def difference(first, second):
        return {
            "ATE_change_m": first["primary_ATE_RMSE"] - second["primary_ATE_RMSE"],
            "RPE_change_m": first["primary_RPE_RMSE_1s"] - second["primary_RPE_RMSE_1s"],
        }

    return {
        "reference": "ГНСС 1", "filter": "ESKF", "initial_speed_kmh": 35.0,
        "speed_constraint_used": False, "orientation_segment_s": SEGMENT_S,
        "noise_model": "Прежняя постоянная модель шума и случайного блуждания смещений",
        "scale": "Заморожен для совместимости, не оценивается",
        "direct_orientation_vs_INS": difference(direct_metrics, base_metrics),
        "reset_orientation_vs_INS": difference(reset_metrics, base_metrics),
        "reset_orientation_vs_direct": difference(reset_metrics, direct_metrics),
        "candidate": candidate,
        "selected_variant": "03_ORB_R_RESET" if candidate["accepted_as_improvement"] else None,
        "selection_rule": "ATE ниже БИНС, RPE не выше БИНС, принятие R не менее 50%, NEES выше порога не более чем в 50% точек, численные проверки пройдены",
        "gnss_used_only_after_filter": True,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    imu, vo, prepared, rotation_wv, alignment = prepare_data()
    gnss = np.genfromtxt(
        ROOT / "results" / "GNSS" / "gnss_one.csv", delimiter=",", names=True,
    )
    cases = {
        name: run_case(imu, vo, rotation_wv, name, gnss)
        for name in SCENARIOS
    }
    plot_trajectories_and_errors(cases)
    plot_orientation(cases, vo, prepared, rotation_wv)
    plot_orientation_diagnostics(cases)
    plot_scheme()
    summary = save_tables(cases)
    summary["alignment"] = alignment
    save_json(OUTPUT_DIR / "summary.json", summary)
    save_json(OUTPUT_DIR / "manifest.json", [
        {
            "scenario": name, "directory": name, "filter": "ESKF",
            "config": asdict(config_for(name, rotation_wv)),
            "health": cases[name]["health"],
        }
        for name in SCENARIOS
    ])
    save_json(OUTPUT_DIR / "status.json", {
        "status": "completed", "scenarios": list(SCENARIOS),
        "gnss_reference": "ГНСС 1", "only_orientation_models": True,
    })
    print(f"Готово: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
