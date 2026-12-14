"""Сохранение журналов и внешняя оценка готовых траекторий по ГНСС 1."""

import csv
import json
from pathlib import Path

import numpy as np

from ins_vo_fusion import interpolate_samples
from trajectory_metrics import (
    align_similarity,
    align_yaw_translation,
    nees_position,
    position_increment_metrics,
)


PREPROCESSING = {"target_rate": 400.0, "cutoff": 7.0, "taps": 101, "window": "Hamming"}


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
        "kind", "segment", "vo_start_timestamp", "vo_timestamp", "source_vo_timestamp",
        "imu_timestamp", "time_offset", "dt", "vo_index", "visual_rotation_index",
        "imu_index", "timestamp", "NIS", "accepted", "delta_norm",
        "delta_theta_norm", "scale_clamped", "log_scale_before", "log_scale_after",
        "reset", "large_update", "sync_position_bound", "sync_lever_bound",
    ]
    array_fields = [
        "innovation", "S_diag", "R_diag", "gyro_mean", "filter_rotation",
        "visual_rotation", "orientation_covariance_diagonal",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + array_fields)
        writer.writeheader()
        for event in events:
            row = {key: event.get(key, "") for key in fields}
            for key in array_fields:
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
