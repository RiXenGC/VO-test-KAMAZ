#!/usr/bin/env python3

import argparse
import csv
import json
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imu_preprocessing import filter_imu_signals, plot_imu_diagnostics, save_numeric_csv
from ins_vo_fusion import (
    FilterConfig,
    interpolate_samples,
    motion_map_alignment,
    prepare_imu,
    run_filter,
    save_filter_csv,
    speed_scale_initialization,
)
from trajectory_metrics import (
    align_similarity,
    align_yaw_translation,
    nees_position,
    nis_summary,
    position_increment_metrics,
    runtime_summary,
)


ROOT = Path(__file__).resolve().parents[1]
PREPROCESSING = {"target_rate": 400.0, "cutoff": 7.0, "taps": 101, "window": "Hamming"}
INITIAL_SPEED_KMH = 35.0
SCALE_WINDOW_S = 1.5
ALIGNMENT_WINDOW_S = 10.0
METHODS = ["ORB_ESKF", "ORB_UKF", "DSO_ESKF", "DSO_UKF"]
ROTATION_METHODS = [f"{method}_ROTATION_ONLY" for method in METHODS]
COLORS = {
    "ORB_ESKF": "#d62728",
    "ORB_UKF": "#ff7f0e",
    "DSO_ESKF": "#2ca02c",
    "DSO_UKF": "#1f77b4",
}
GNSS_COLOR = "#111111"
VO_VARIANTS = {
    "ORB": {
        "path": "results/VO/ORB/orb_matrix.npz",
        "tracking_mode": "descriptor",
        "enable_sky_mask": True,
    },
    "DSO": {
        "path": "results/VO/DSO/dso_matrix.npz",
        "tracking_mode": "direct_photometric",
        "enable_sky_mask": True,
    },
}
DEGRADATIONS = {
    "dropout": {"dropout_intervals": ((20.0, 25.0), (45.0, 50.0))},
    "noise": {"vo_extra_std": 2.0, "random_seed": 42},
    "outliers": {"vo_outlier_amplitude": 50.0, "vo_outlier_stride": 100, "random_seed": 42},
    "time_shift": {"vo_time_shift": 0.25},
}

plt.rcParams.update({
    "figure.figsize": (16, 8),
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 20,
    "axes.titlesize": 24,
})


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2), encoding="utf-8")


def save_events(path, events):
    fields = [
        "kind", "vo_start_timestamp", "vo_timestamp", "source_vo_timestamp",
        "imu_timestamp", "time_offset", "dt", "vo_index", "imu_index", "timestamp",
        "NIS", "accepted", "delta_norm",
        "delta_theta_norm", "scale_clamped", "log_scale_before", "log_scale_after",
        "reset", "large_update", "sync_position_bound", "sync_lever_bound",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + ["innovation", "S_diag", "R_diag", "gyro_mean"])
        writer.writeheader()
        for event in events:
            row = {key: event.get(key, "") for key in fields}
            for key in ["innovation", "S_diag", "R_diag", "gyro_mean"]:
                row[key] = json.dumps(json_safe(event.get(key, [])), ensure_ascii=False)
            writer.writerow(row)


def evaluate_result(result, gnss):
    """Сравнивает готовый фильтр с ГНСС, не меняя его масштаб."""
    mask = (gnss["timestamp"] >= result["timestamp"][0]) & (
        gnss["timestamp"] <= result["timestamp"][-1]
    )
    times = gnss["timestamp"][mask]
    reference = np.column_stack([gnss[name][mask] for name in ("east", "north", "up")])
    estimated = interpolate_samples(result["timestamp"], result["p"], times)

    aligned, rotation, translation, yaw = align_yaw_translation(
        estimated, reference, anchor_origin=True
    )
    primary, _, _ = position_increment_metrics(aligned, reference, times)
    primary.update(
        alignment="yaw_translation", yaw_rad=float(yaw), translation=translation.tolist()
    )

    covariance_flat = interpolate_samples(
        result["timestamp"], result["position_covariance"].reshape(-1, 9), times
    )
    covariances = np.array([
        rotation @ covariance @ rotation.T
        for covariance in covariance_flat.reshape(-1, 3, 3)
    ])
    nees, nees_values = nees_position(aligned - reference, covariances)

    sim3_aligned, scale, sim3_rotation, sim3_translation = align_similarity(estimated, reference)
    secondary, _, _ = position_increment_metrics(sim3_aligned, reference, times)
    secondary.update(
        alignment="sim3_secondary", sim3_scale=scale,
        sim3_translation=sim3_translation.tolist(),
    )
    return {
        "primary": primary,
        "secondary": secondary,
        "nees": nees,
        "time": times,
        "reference": reference,
        "aligned": aligned,
        "sim3_aligned": sim3_aligned,
        "errors": aligned - reference,
        "nees_values": nees_values,
    }


def metric_row(scenario, gnss_name, evaluation):
    row = {"scenario": scenario, "reference": gnss_name}
    fields = [
        "ATE_RMSE", "ATE_median", "ATE_p95", "ATE_max", "final_error",
        "RPE_RMSE_1s", "RPE_median_1s", "path_length_error_percent",
        "local_scale_median", "associated_poses",
    ]
    for protocol in ["primary", "secondary"]:
        for key in fields:
            row[f"{protocol}_{key}"] = evaluation[protocol].get(key, np.nan)
        row[f"{protocol}_alignment"] = evaluation[protocol]["alignment"]
    row.update(evaluation["nees"])
    return row


def scenario_names(include_degradation, rotation_only=False):
    if rotation_only:
        return ["INS_ONLY", "INS_ORIENTATION", *ROTATION_METHODS]
    names = ["INS_ONLY", "INS_ORIENTATION", *METHODS]
    if include_degradation:
        names += [f"DSO_{method}_{effect}" for effect in DEGRADATIONS for method in ["ESKF", "UKF"]]
    return names


class FusionExperiment:
    def __init__(
        self,
        run_id=None,
        include_degradation=False,
        initial_speed_kmh=INITIAL_SPEED_KMH,
        use_motion_alignment=True,
        use_vo_rotation=False,
        vo_orientation_std=0.10,
        rotation_only=False,
        vo_vertical_only=False,
        imu_tilt_only=False,
        output_dir=None,
        freeze_scale=False,
        scale_calibration=None,
    ):
        if initial_speed_kmh <= 0:
            raise ValueError("Начальная скорость должна быть положительной")
        if vo_orientation_std <= 0:
            raise ValueError("Среднеквадратическая ошибка ориентации VO должна быть положительной")
        if rotation_only and include_degradation:
            raise ValueError("Деградационные сценарии не относятся к режиму только поворота")
        if scale_calibration is not None and not freeze_scale:
            raise ValueError("Файл калибровки масштаба требует --freeze-scale")
        self.run_id = run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
        self.directory = Path(output_dir) if output_dir is not None else ROOT / "results" / "fusion" / self.run_id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.include_degradation = include_degradation
        self.initial_speed_kmh = float(initial_speed_kmh)
        self.use_motion_alignment = bool(use_motion_alignment)
        self.use_vo_rotation = bool(use_vo_rotation)
        self.vo_orientation_std = float(vo_orientation_std)
        self.rotation_only = bool(rotation_only)
        self.vo_vertical_only = bool(vo_vertical_only)
        self.imu_tilt_only = bool(imu_tilt_only)
        self.freeze_scale = bool(freeze_scale)
        self.scale_calibration = Path(scale_calibration) if scale_calibration is not None else None
        self.methods = ROTATION_METHODS if self.rotation_only else METHODS
        self.colors = {
            scenario: COLORS[scenario.removesuffix("_ROTATION_ONLY")]
            for scenario in self.methods
        }
        self.results = {}
        self.evaluations = {}
        self.metric_rows = []
        self.visual_initialization = {}

    def load_raw_inputs(self):
        self.raw_imu = np.genfromtxt(
            ROOT / "results" / "IMU" / "imu_raw.csv", delimiter=",", names=True
        )
        self.vo = {}
        for name, variant in VO_VARIANTS.items():
            path = ROOT / variant["path"]
            if path.suffix == ".npz":
                with np.load(path) as data:
                    self.vo[name] = np.column_stack((
                        data["timestamp"], data["position"],
                        data["rotation"].reshape(-1, 9),
                    ))
            else:
                self.vo[name] = np.loadtxt(path)
        self.gnss = {
            name: np.genfromtxt(ROOT / "results" / "GNSS" / f"gnss_{suffix}.csv", delimiter=",", names=True)
            for name, suffix in [("ГНСС 1", "one")]
        }

    def preprocess_imu(self):
        self.imu = filter_imu_signals(
            self.raw_imu,
            cutoff=PREPROCESSING["cutoff"],
            taps=PREPROCESSING["taps"],
            target_rate=PREPROCESSING["target_rate"],
        )
        save_numeric_csv(self.imu, self.directory / "preprocessed_imu.csv")
        prepared = prepare_imu(self.imu, self.base_config())
        plot_imu_diagnostics(
            self.raw_imu, self.imu, prepared, PREPROCESSING["cutoff"], self.directory
        )
        return self.imu

    def base_config(self):
        return FilterConfig(
            initial_velocity=np.array([0.0, self.initial_speed_kmh / 3.6, 0.0]),
            mount_x_deg=-16.5,
            mount_z_deg=0.5,
            use_orientation_updates=False,
            use_imu_orientation_message=True,
            gravity_W=np.array([0.0, 0.0, -9.80665]),
            t_WV=np.zeros(3),
            t_BC=np.zeros(3),
            initialization_mode="programmatic",
            visual_model="aligned_position_no_lever",
            vo_orientation_std=self.vo_orientation_std,
            vo_orientation_vertical_only=self.vo_vertical_only,
            orientation_tilt_only=self.imu_tilt_only,
            time_policy="skip_duplicates",
        )

    def initialize_visual_maps(self):
        """Инициализирует карту по VO и БИНС; допускается готовая калибровка масштаба."""
        prepared = prepare_imu(self.imu, self.base_config())
        gnss_calibration = (
            json.loads(self.scale_calibration.read_text(encoding="utf-8"))
            if self.scale_calibration is not None else None
        )
        for name, trajectory in self.vo.items():
            if self.use_motion_alignment:
                rotation, alignment = motion_map_alignment(
                    trajectory,
                    prepared["gravity"],
                    self.imu["timestamp"],
                    prepared["relative_rotations"],
                    window_s=ALIGNMENT_WINDOW_S,
                )
                accepted = alignment["quality_pass"]
            else:
                rotation, alignment = np.eye(3), {
                    "mode": "identity_map_assumption",
                    "quality_pass": False,
                    "gnss_used": False,
                }
                accepted = False

            if not accepted:
                rotation = np.eye(3)
            if gnss_calibration is None:
                log_scale, scale_diagnostics = speed_scale_initialization(
                    trajectory, self.initial_speed_kmh / 3.6, window_s=SCALE_WINDOW_S
                )
                scale_source = "initial_speed_path"
            else:
                scale = float(gnss_calibration["methods"][name]["scale"])
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError(f"Некорректный масштаб в калибровке: {name}={scale}")
                log_scale = float(np.log(scale))
                scale_diagnostics = gnss_calibration["methods"][name]["calibration"]
                scale_source = f"gnss_{gnss_calibration['selected_window_s']:g}s"
            scale = float(np.exp(log_scale))
            self.visual_initialization[name] = {
                "R_WV": rotation,
                "t_WV": np.zeros(3),
                "initial_log_scale": log_scale,
                "initial_scale": scale,
                "scale_source": scale_source,
                "calibration_status": alignment.get(
                    "calibration_status", "identity_map_assumption_unverified"
                ),
                "alignment": alignment,
                "scale_initialization": scale_diagnostics,
            }

        save_json(self.directory / "visual_initialization.json", self.visual_initialization)
        return self.visual_initialization

    def load_inputs(self):
        self.load_raw_inputs()
        self.preprocess_imu()
        self.initialize_visual_maps()

    def run_scenario(self, scenario):
        config = self.base_config()
        vo = None
        method = "ESKF"

        if scenario == "INS_ONLY":
            config = replace(
                config,
                use_orientation_updates=False,
                use_vo_updates=False,
                use_vo_orientation_updates=False,
            )
        elif scenario == "INS_ORIENTATION":
            config = replace(
                config, use_vo_updates=False, use_vo_orientation_updates=False
            )
        elif scenario in ROTATION_METHODS:
            vo_name, method = scenario.split("_")[:2]
            vo = self.vo[vo_name]
            initialization = self.visual_initialization[vo_name]
            config = replace(
                config,
                R_WV=initialization["R_WV"].copy(),
                calibration_status=initialization["calibration_status"],
                use_vo_updates=False,
                use_vo_orientation_updates=initialization["alignment"]["quality_pass"],
                scale_mode="estimate_log",
                initial_log_scale=0.0,
            )
        else:
            parts = scenario.split("_")
            if len(parts) < 2 or parts[0] not in self.vo or parts[1] not in ("ESKF", "UKF"):
                raise ValueError(f"Неизвестный сценарий: {scenario}")
            vo_name, method = parts[:2]
            effect = "_".join(parts[2:])
            if effect and effect not in DEGRADATIONS:
                raise ValueError(f"Неизвестная деградация: {effect}")

            vo = self.vo[vo_name]
            initialization = self.visual_initialization[vo_name]
            config = replace(
                config,
                initial_log_scale=initialization["initial_log_scale"],
                scale_mode="frozen" if self.freeze_scale else "estimate_log",
                R_WV=initialization["R_WV"].copy(),
                t_WV=initialization["t_WV"].copy(),
                calibration_status=initialization["calibration_status"],
                use_vo_orientation_updates=(
                    self.use_vo_rotation and initialization["alignment"]["quality_pass"]
                ),
                **DEGRADATIONS.get(effect, {}),
            )

        config = replace(config, scenario=scenario)
        started = time.perf_counter()
        result = run_filter(self.imu, vo, config=config, method=method)
        result["diagnostics"]["wall_total_s"] = time.perf_counter() - started
        self.results[scenario] = result

        scenario_dir = self.directory / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)
        arrays = {
            key: value for key, value in result.items()
            if key not in ["diagnostics", "orientation_events", "visual_events", "visual_orientation_events", "increment_events", "constant_speed_events"]
        }
        np.savez_compressed(scenario_dir / "state.npz", **arrays)
        save_filter_csv(result, scenario_dir / "state.csv")
        save_events(scenario_dir / "orientation_events.csv", result["orientation_events"])
        save_events(scenario_dir / "visual_events.csv", result["visual_events"])
        save_events(scenario_dir / "visual_orientation_events.csv", result["visual_orientation_events"])
        save_events(scenario_dir / "increment_events.csv", result["increment_events"])
        save_events(scenario_dir / "constant_speed_events.csv", result["constant_speed_events"])
        save_json(scenario_dir / "diagnostics.json", result["diagnostics"])
        save_json(scenario_dir / "config.json", asdict(config))

        for gnss_name, reference in self.gnss.items():
            evaluation = evaluate_result(result, reference)
            self.evaluations[(scenario, gnss_name)] = evaluation
            self.metric_rows.append(metric_row(scenario, gnss_name, evaluation))
            if gnss_name == "ГНСС 1":
                np.savez_compressed(
                    scenario_dir / "aligned_gnss1.npz",
                    timestamp=evaluation["time"],
                    reference=evaluation["reference"],
                    aligned=evaluation["aligned"],
                    sim3_aligned=evaluation["sim3_aligned"],
                    errors=evaluation["errors"],
                    nees_values=evaluation["nees_values"],
                )
        print(
            f"{scenario}: поз={len(result['p'])}, "
            f"VO={result['diagnostics']['counts']['vo_accepted']}, "
            f"scale={result['scale'][-1, 0]:.4g}",
            flush=True,
        )

    def save_metadata(self):
        save_json(self.directory / "config.json", {
            "run_id": self.run_id,
            "created": datetime.now().isoformat(),
            "preprocessing": PREPROCESSING,
            "initial_speed_kmh": self.initial_speed_kmh,
            "freeze_scale": self.freeze_scale,
            "scale_calibration": self.scale_calibration,
            "use_motion_alignment": self.use_motion_alignment,
            "use_vo_rotation": self.use_vo_rotation,
            "rotation_only": self.rotation_only,
            "vo_vertical_only": self.vo_vertical_only,
            "imu_tilt_only": self.imu_tilt_only,
            "vo_position_used": not self.rotation_only,
            "vo_orientation_std": self.vo_orientation_std,
            "scale_window_s": SCALE_WINDOW_S,
            "alignment_window_s": ALIGNMENT_WINDOW_S,
            "vo_variants": VO_VARIANTS,
            "scenario_configs": {
                scenario: asdict(result["diagnostics"]["config"])
                for scenario, result in self.results.items()
            },
            "metrics": {
                "primary": "yaw_translation_without_scale",
                "secondary": "sim3_form_only",
                "gnss_used_only_after_filter": self.scale_calibration is None,
                "reference_orientation_available": False,
            },
        })

    def save_metrics(self):
        with (self.directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.metric_rows[0]))
            writer.writeheader()
            writer.writerows(self.metric_rows)
        save_json(self.directory / "metrics.json", self.metric_rows)

        summary = {}
        for scenario, result in self.results.items():
            diagnostics = result["diagnostics"]
            summary[scenario] = {
                "counts": diagnostics["counts"],
                "vo_nis": nis_summary(result["vo_nis"], 30.0),
                "orientation_nis": nis_summary(
                    result["orientation_nis"], 1e4,
                    m=2 if diagnostics["config"].orientation_tilt_only else 3,
                ),
                "vo_orientation_nis": nis_summary(
                    result["vo_orientation_nis"], 30.0,
                    m=1 if diagnostics["config"].vo_orientation_vertical_only else 3,
                ),
                "vo_increment_translation_nis": nis_summary(
                    result["vo_increment_translation_nis"], 30.0
                ),
                "vo_increment_rotation_nis": nis_summary(
                    result["vo_increment_rotation_nis"], 30.0
                ),
                "constant_speed_nis": nis_summary(
                    result["constant_speed_nis"], 30.0, m=1
                ),
                "runtime": runtime_summary(result),
                "final_scale": diagnostics["final_scale"],
                "scale_clamp_events": len(diagnostics["scale_clamp_events"]),
                "ukf_regularization_events": len(diagnostics["ukf_regularization_events"]),
                "covariance_min_eigenvalue": diagnostics["covariance_min_eigenvalue"],
                "covariance_negative_eigenvalues": diagnostics["covariance_negative_eigenvalues"],
                "dropout_events": diagnostics["dropout_events"],
            }
        save_json(self.directory / "diagnostics_summary.json", summary)

    def method_grid(self, filename, draw, figsize=(18, 11), sharex=False, time_axis=False):
        figure, axes = plt.subplots(2, 2, figsize=figsize, sharex=sharex)
        for axis, scenario in zip(axes.flat, self.methods):
            draw(axis, scenario, self.results[scenario], self.evaluations[(scenario, "ГНСС 1")])
            if time_axis:
                axis.set_xlim(0, axis.dataLim.xmax)
            axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(self.directory / filename, dpi=180, bbox_inches="tight")
        plt.close(figure)

    def plot_main_results(self):
        time_zero = self.imu["timestamp"][0]

        def trajectories(axis, scenario, result, evaluation):
            axis.plot(evaluation["reference"][:, 0], evaluation["reference"][:, 1], "--", color=GNSS_COLOR, label="ГНСС 1")
            axis.plot(evaluation["aligned"][:, 0], evaluation["aligned"][:, 1], color=self.colors[scenario], label=scenario)
            axis.set(xlabel="Восток, м", ylabel="Север, м", title=scenario)
            axis.axis("equal"); axis.margins(x=0)
            axis.legend()

        self.method_grid("trajectories.png", trajectories, figsize=(18, 13))

        def trajectories_start(axis, scenario, result, evaluation):
            origin = evaluation["reference"][0]
            reference = evaluation["reference"] - origin
            estimated = evaluation["aligned"] - origin
            axis.plot(reference[:, 0], reference[:, 1], "--", color=GNSS_COLOR, label="ГНСС 1")
            axis.plot(estimated[:, 0], estimated[:, 1], color=self.colors[scenario], label=scenario)
            axis.scatter(0, 0, color="black", s=40)
            axis.set(xlabel="Восток от начала, м", ylabel="Север от начала, м", title=scenario)
            axis.set_aspect("equal", adjustable="box")
            axis.set_xlim(-30, 30)
            axis.set_ylim(-30, 30)
            axis.legend()

        self.method_grid("trajectory_start.png", trajectories_start, figsize=(18, 13))

        def errors(axis, scenario, result, evaluation):
            axis.plot(evaluation["time"] - time_zero, np.linalg.norm(evaluation["errors"], axis=1), color=self.colors[scenario])
            axis.set(xlabel="Время, с", ylabel="Ошибка позиции, м", title=scenario)

        self.method_grid("position_errors.png", errors, sharex=True, time_axis=True)

        def scale(axis, scenario, result, evaluation):
            times = result["timestamp"] - time_zero
            log_scale = result["log_scale"][:, 0]
            std = result["log_scale_std"][:, 0]
            axis.plot(times, log_scale, color=self.colors[scenario], label="λ = log(s)")
            axis.fill_between(times, log_scale - std, log_scale + std, alpha=0.2, color=self.colors[scenario], label="λ ± σ_λ")
            axis.set(xlabel="Время, с", ylabel="λ", title=f"{scenario}; s={result['scale'][-1, 0]:.3g}")
            axis.legend()

        self.method_grid("scale_estimates.png", scale, sharex=True, time_axis=True)

        def nees(axis, scenario, result, evaluation):
            axis.plot(evaluation["time"] - time_zero, evaluation["nees_values"], color=self.colors[scenario])
            axis.axhline(evaluation["nees"]["NEES_threshold"], color="black", linestyle="--", label="χ²(3), 95%")
            axis.set(xlabel="Время, с", ylabel="NEES позиции", title=scenario)
            axis.legend()

        self.method_grid("position_nees.png", nees, sharex=True, time_axis=True)

        def biases(axis, scenario, result, evaluation):
            times = result["timestamp"] - time_zero
            for component, color in enumerate(("#1f77b4", "#d62728", "#2ca02c")):
                axis.plot(times, result["ba"][:, component], color=color, label=f"b_a,{'xyz'[component]}")
            axis.set(xlabel="Время, с", ylabel="Смещение, м/с²", title=scenario)
            axis.legend()

        self.method_grid("accel_biases.png", biases, sharex=True, time_axis=True)

        figure, axes = plt.subplots(1, 3, figsize=(21, 7), sharex=True)
        channels = [
            ("vo", 30.0, "Положение VO", 7.8147),
            (
                "orientation", 1e4,
                "Наклон БИНС" if self.imu_tilt_only else "Ориентация БИНС",
                5.9915 if self.imu_tilt_only else 7.8147,
            ),
            (
                "vo_orientation", 30.0,
                "Поворот VO вокруг вертикали" if self.vo_vertical_only else "Относительная ориентация VO",
                3.8415 if self.vo_vertical_only else 7.8147,
            ),
        ]
        for scenario in self.methods:
            result = self.results[scenario]
            for axis, (prefix, gate, title, chi_threshold) in zip(axes, channels):
                times = result[f"{prefix}_nis_timestamp"] - time_zero
                values = result[f"{prefix}_nis"]
                accepted = result[f"{prefix}_nis_accepted"]
                axis.semilogy(times[accepted], np.maximum(values[accepted], 1e-8), ".", color=self.colors[scenario], alpha=0.3)
                axis.semilogy(times[~accepted], np.maximum(values[~accepted], 1e-8), "x", color=self.colors[scenario], alpha=0.7)
                axis.axhline(gate, color="black", linestyle="--")
                axis.axhline(chi_threshold, color="#555555", linestyle=":")
                axis.set(xlabel="Время, с", ylabel="NIS", title=title)
                axis.grid(alpha=0.25)
        for axis in axes:
            axis.set_xlim(0, self.imu["timestamp"][-1] - time_zero)
        figure.tight_layout()
        figure.savefig(self.directory / "nis_updates.png", dpi=180, bbox_inches="tight")
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(15, 7))
        means = [np.mean(self.results[name]["step_s"]) * 1000 for name in self.methods]
        p95 = [np.percentile(self.results[name]["step_s"], 95) * 1000 for name in self.methods]
        x = np.arange(len(self.methods))
        axis.bar(x - 0.18, means, width=0.36, label="Среднее")
        axis.bar(x + 0.18, p95, width=0.36, label="p95")
        axis.set_xticks(x, self.methods)
        axis.set(ylabel="Время шага, мс", title="Вычислительная стоимость", yscale="log")
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(self.directory / "runtime.png", dpi=180, bbox_inches="tight")
        plt.close(figure)

    def plot_degradation(self):
        scenarios = [name for name in self.results if name.startswith("DSO_")]
        figure, axis = plt.subplots(figsize=(15, 7))
        values = [self.evaluations[(name, "ГНСС 1")]["primary"]["ATE_RMSE"] for name in scenarios]
        axis.bar([name.replace("DSO_", "") for name in scenarios], values)
        axis.set(ylabel="ATE RMSE, м", title="Сценарии деградации DSO")
        axis.tick_params(axis="x", rotation=15)
        axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        figure.savefig(self.directory / "dropout_scenarios.png", dpi=180, bbox_inches="tight")
        plt.close(figure)

        figure, axes = plt.subplots(2, 1, figsize=(16, 11), sharex=True)
        for scenario in ("DSO_ESKF_dropout", "DSO_UKF_dropout"):
            result = self.results[scenario]
            evaluation = self.evaluations[(scenario, "ГНСС 1")]
            valid = np.isfinite(result["vo_age"][:, 0])
            age = result["vo_age"][valid, 0]
            order = np.argsort(age)
            errors = np.interp(
                result["timestamp"][valid], evaluation["time"],
                np.linalg.norm(evaluation["errors"], axis=1),
            )[order]
            position_std = np.linalg.norm(result["position_std"][valid], axis=1)[order]
            color = COLORS[scenario.removesuffix("_dropout")]
            label = scenario.replace("DSO_", "")
            axes[0].plot(age[order], errors, ".", markersize=2, color=color, label=label)
            axes[1].plot(age[order], position_std, ".", markersize=2, color=color, label=label)
        axes[0].set(ylabel="Ошибка позиции, м", title="Поведение при перерывах VO")
        axes[1].set(xlabel="Время от последней принятой VO, с", ylabel="Корень дисперсий XYZ, м")
        for axis in axes:
            axis.set_xlim(0, axis.dataLim.xmax)
            axis.grid(alpha=0.25)
            axis.legend()
        figure.tight_layout()
        figure.savefig(self.directory / "dropout_error_covariance.png", dpi=180, bbox_inches="tight")
        plt.close(figure)

    def finalize_report(self):
        self.save_metadata()
        self.save_metrics()
        self.plot_main_results()
        if self.include_degradation:
            self.plot_degradation()
        save_json(self.directory / "status.json", {
            "status": "completed",
            "scenarios": list(self.results),
            "include_degradation": self.include_degradation,
            "not_implemented": [
                "Оценка временного сдвига не выполняется",
                "R_WV оценён по движению, а не поверен как внешняя калибровка",
                "t_BC=0 является допущением",
                "Полная pose-RPE недоступна без опорной ориентации",
            ],
        })
        print(f"Результаты: {self.directory}")
        return self.directory

    def run(self):
        if any(self.directory.iterdir()):
            raise FileExistsError(f"Каталог {self.directory} не пуст. Выберите новый --run-id")
        self.load_inputs()
        for scenario in scenario_names(self.include_degradation, self.rotation_only):
            self.run_scenario(scenario)
        return self.finalize_report()


def main():
    parser = argparse.ArgumentParser(description="Запуск ESKF/UKF для ORB и DSO")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--speed", type=float, default=INITIAL_SPEED_KMH, help="Начальная скорость, км/ч")
    parser.add_argument("--degradation", action="store_true")
    parser.add_argument(
        "--vo-rotation", action="store_true",
        help="Дополнительно использовать относительную ориентацию VO",
    )
    parser.add_argument(
        "--vo-rotation-std", type=float, default=0.10,
        help="Среднеквадратическая ошибка визуальной ориентации, рад",
    )
    parser.add_argument(
        "--rotation-only", action="store_true",
        help="Использовать БИНС и только поворот VO, без положения и масштаба VO",
    )
    parser.add_argument(
        "--vo-vertical-only", action="store_true",
        help="Из поворота VO использовать только составляющую вокруг вертикали",
    )
    parser.add_argument(
        "--imu-tilt-only", action="store_true",
        help="Из ориентации БИНС использовать только крен и тангаж",
    )
    parser.add_argument(
        "--freeze-scale", action="store_true",
        help="Не оценивать масштаб VO, сохраняя его начальное значение",
    )
    parser.add_argument(
        "--scale-calibration", type=Path, default=None,
        help="JSON с фиксированным масштабом по ГНСС; требуется --freeze-scale",
    )
    args = parser.parse_args()
    FusionExperiment(
        args.run_id,
        include_degradation=args.degradation,
        initial_speed_kmh=args.speed,
        use_vo_rotation=args.vo_rotation or args.rotation_only,
        vo_orientation_std=args.vo_rotation_std,
        rotation_only=args.rotation_only,
        vo_vertical_only=args.vo_vertical_only,
        imu_tilt_only=args.imu_tilt_only,
        freeze_scale=args.freeze_scale,
        scale_calibration=args.scale_calibration,
    ).run()


if __name__ == "__main__":
    main()
