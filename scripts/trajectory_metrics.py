"""Основные метрики траекторий для визуальной одометрии и комплексирования."""

import numpy as np
from scipy.stats import chi2


def associate_nearest(
    source_time,
    source_xyz,
    reference_time,
    reference_xyz,
    tolerance=0.06,
):
    """Сопоставляет ближайшие фактические метки без интерполяции опоры."""
    source_indices, reference_indices = [], []
    for index, timestamp in enumerate(source_time):
        insertion = np.searchsorted(reference_time, timestamp)
        candidates = [i for i in (insertion - 1, insertion) if 0 <= i < len(reference_time)]
        if not candidates:
            continue
        nearest = min(candidates, key=lambda i: abs(reference_time[i] - timestamp))
        if abs(reference_time[nearest] - timestamp) <= tolerance:
            source_indices.append(index)
            reference_indices.append(nearest)
    if len(source_indices) < 3:
        raise RuntimeError("Недостаточно временно сопоставленных поз")
    source_indices = np.asarray(source_indices, dtype=int)
    reference_indices = np.asarray(reference_indices, dtype=int)
    return (
        source_time[source_indices],
        source_xyz[source_indices],
        reference_time[reference_indices],
        reference_xyz[reference_indices],
        reference_time[reference_indices] - source_time[source_indices],
    )


def align_similarity(source_xyz, reference_xyz, anchor_origin=False):
    """Выравнивание подобия Sim(3): масштаб, поворот и перенос."""
    if anchor_origin:
        source_origin = source_xyz[0].copy()
        reference_origin = reference_xyz[0].copy()
    else:
        source_origin = source_xyz.mean(axis=0)
        reference_origin = reference_xyz.mean(axis=0)

    source_centered = source_xyz - source_origin
    reference_centered = reference_xyz - reference_origin
    u, singular, vt = np.linalg.svd(
        reference_centered.T @ source_centered / len(source_xyz)
    )
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1
    rotation = u @ correction @ vt

    denominator = np.sum(source_centered**2)
    if denominator <= 0:
        raise ValueError("Нулевая вариация исходной траектории")
    scale = len(source_xyz) * np.sum(singular * np.diag(correction)) / denominator
    translation = (
        np.zeros(3) if anchor_origin
        else reference_origin - scale * rotation @ source_origin
    )
    if anchor_origin:
        aligned = (scale * rotation @ source_centered.T).T
    else:
        aligned = (scale * rotation @ source_xyz.T).T + translation
    return aligned, float(scale), rotation, translation


def align_yaw_translation(source_xyz, reference_xyz, anchor_origin=False):
    """Горизонтальный поворот и перенос без изменения масштаба."""
    if anchor_origin:
        source_origin = source_xyz[0].copy()
        reference_origin = reference_xyz[0].copy()
    else:
        source_origin = np.r_[source_xyz[:, :2].mean(axis=0), source_xyz[0, 2]]
        reference_origin = np.r_[reference_xyz[:, :2].mean(axis=0), reference_xyz[0, 2]]

    source_centered = source_xyz - source_origin
    reference_centered = reference_xyz - reference_origin
    u, _, vt = np.linalg.svd(reference_centered[:, :2].T @ source_centered[:, :2])
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rotation2 = u @ vt

    aligned_xy = source_centered[:, :2] @ rotation2.T + reference_origin[:2]
    aligned_z = source_centered[:, 2] + reference_origin[2]
    aligned = np.column_stack((aligned_xy, aligned_z))
    rotation = np.eye(3)
    rotation[:2, :2] = rotation2
    translation = reference_origin - rotation @ source_origin
    yaw = float(np.arctan2(rotation2[1, 0], rotation2[0, 0]))
    return aligned, rotation, translation, yaw


def one_second_pairs(source_time, delta=1.0, tolerance=0.15):
    """Находит пары поз с заданным интервалом по фактическим меткам."""
    pairs = []
    for index, timestamp in enumerate(source_time):
        target = timestamp + delta
        insertion = np.searchsorted(source_time, target)
        candidates = [i for i in (insertion - 1, insertion) if 0 <= i < len(source_time)]
        if not candidates:
            continue
        nearest = min(candidates, key=lambda i: abs(source_time[i] - target))
        if nearest > index and abs(source_time[nearest] - target) <= tolerance:
            pairs.append((index, nearest))
    return pairs


def position_increment_metrics(aligned, reference, source_time, delta=1.0, tolerance=0.15):
    """Вычисляет ATE и ошибку приращений положения, не полной позы."""
    errors = aligned - reference
    ate = np.linalg.norm(errors, axis=1)
    pairs = one_second_pairs(source_time, delta, tolerance)

    if pairs:
        first, second = np.asarray(pairs).T
        source_steps = aligned[second] - aligned[first]
        reference_steps = reference[second] - reference[first]
        rpe = np.linalg.norm(source_steps - reference_steps, axis=1)
        reference_lengths = np.linalg.norm(reference_steps, axis=1)
        valid = reference_lengths > 0.1
        scale_values = np.linalg.norm(source_steps, axis=1)[valid] / reference_lengths[valid]
    else:
        rpe = np.array([])
        scale_values = np.array([])

    estimated_length = np.linalg.norm(np.diff(aligned, axis=0), axis=1).sum()
    reference_length = np.linalg.norm(np.diff(reference, axis=0), axis=1).sum()
    metrics = {
        "associated_poses": int(len(aligned)),
        "ATE_RMSE": float(np.sqrt(np.mean(ate**2))),
        "ATE_median": float(np.median(ate)),
        "ATE_p95": float(np.percentile(ate, 95)),
        "ATE_max": float(np.max(ate)),
        "final_error": float(ate[-1]),
        "path_length_error_percent": float(
            100 * (estimated_length - reference_length) / max(reference_length, 1e-12)
        ),
        "RPE_RMSE_1s": float(np.sqrt(np.mean(rpe**2))) if len(rpe) else np.nan,
        "RPE_median_1s": float(np.median(rpe)) if len(rpe) else np.nan,
        "local_scale_median": float(np.median(scale_values)) if len(scale_values) else np.nan,
        "RPE_pairs": len(pairs),
        "RPE_rotation_available": False,
        "metric_model": "relative_position_increment_not_full_pose_RPE",
    }
    return metrics, ate, pairs


def nees_position(errors, position_covariances, level=0.95):
    """Вычисляет NEES позиции по полному блоку ковариации P_p."""
    values = []
    for error, covariance in zip(errors, position_covariances):
        covariance = (covariance + covariance.T) / 2
        values.append(float(error @ np.linalg.solve(covariance, error)))
    values = np.asarray(values)
    threshold = float(chi2.ppf(level, 3))
    summary = {
        "NEES_mean": float(np.mean(values)),
        "NEES_median": float(np.median(values)),
        "NEES_p95": float(np.percentile(values, 95)),
        "NEES_max": float(np.max(values)),
        "NEES_threshold": threshold,
        "NEES_exceed_ratio": float(np.mean(values > threshold)),
        "NEES_count": len(values),
    }
    return summary, values


def nis_summary(values, heuristic_gate, m=3):
    """Суммирует NIS, отдельно показывая эвристический и χ²-пороги."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {
            "count": 0, "mean": np.nan, "median": np.nan, "p95": np.nan,
            "p99": np.nan, "max": np.nan, "heuristic_exceed": 0,
            "chi2_95_exceed": 0, "chi2_99_exceed": 0,
        }
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
        "heuristic_exceed": int(np.sum(values > heuristic_gate)),
        "chi2_95_exceed": int(np.sum(values > chi2.ppf(0.95, m))),
        "chi2_99_exceed": int(np.sum(values > chi2.ppf(0.99, m))),
    }


def runtime_summary(result):
    """Собирает время этапов фильтра без чтения и записи файлов."""
    summary = {}
    for name in ["predict_s", "orientation_s", "visual_s", "visual_orientation_s", "increment_s", "constant_speed_s", "step_s"]:
        if name not in result:
            continue
        values = np.asarray(result[name], dtype=float)
        summary[name] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }
    summary["cpu_total_s"] = float(result["diagnostics"]["cpu_total_s"])
    summary["sequence_over_cpu"] = float(
        result["diagnostics"]["real_time_factor_sequence_over_cpu"]
    )
    return summary
