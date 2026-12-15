import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from trajectory_metrics import (
    align_similarity,
    align_yaw_translation,
    associate_nearest,
    nees_position,
    nis_summary,
    position_increment_metrics,
    runtime_summary,
)


def test_metrics_zero_similarity_nees_and_irregular_time():
    times = np.array([0.0, 0.2, 0.8, 1.7, 2.4])
    source = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [3.0, 2.0, 0.0],
        [4.0, 3.0, 0.0],
    ])
    aligned, scale, _, _ = align_similarity(source, source)
    metrics, _, pairs = position_increment_metrics(aligned, source, times)
    assert metrics["ATE_RMSE"] == pytest.approx(0, abs=1e-12)
    assert metrics["RPE_RMSE_1s"] == pytest.approx(0, abs=1e-12)
    assert metrics["associated_poses"] == len(source)
    assert len(pairs) > 0
    assert scale == pytest.approx(1)

    reference = 2 * source
    aligned, scale, _, _ = align_similarity(source, reference)
    assert scale == pytest.approx(2)
    assert np.allclose(aligned, reference)

    errors = np.ones((2, 3))
    covariances = np.array([np.eye(3), np.eye(3)])
    summary, values = nees_position(errors, covariances)
    assert np.allclose(values, [3, 3])
    assert summary["NEES_mean"] == pytest.approx(3)
    assert nis_summary([], 30)["count"] == 0


def test_yaw_translation_preserves_scale_and_has_exact_origin():
    source = np.array([[1.0, 2.0, 0.5], [2.0, 2.0, 0.5], [3.0, 3.0, 0.5]])
    yaw = np.pi / 2
    rotation2 = np.array([[0.0, -1.0], [1.0, 0.0]])
    reference = source.copy()
    reference[:, :2] = source[:, :2] @ rotation2.T + np.array([5.0, -2.0])
    reference[:, 2] += 3.0
    aligned, _, _, estimated_yaw = align_yaw_translation(
        source, reference, anchor_origin=True
    )
    assert estimated_yaw == pytest.approx(yaw)
    assert np.allclose(aligned, reference)
    assert np.allclose(aligned[0], reference[0])
    assert np.allclose(aligned[-1], reference[-1])


def test_association_uses_actual_timestamps():
    source_time = np.array([0.0, 0.4, 1.2, 2.5])
    source = np.arange(len(source_time) * 3).reshape(-1, 3)
    reference_time = np.array([0.02, 1.19, 2.45])
    reference = np.ones((3, 3))
    st, sx, rt, rx, offset = associate_nearest(source_time, source, reference_time, reference)
    assert len(st) == 3
    assert np.allclose(offset, [0.02, -0.01, -0.05])


def test_runtime_summary_contains_stage_statistics():
    result = {
        "predict_s": np.array([0.1, 0.2]),
        "orientation_s": np.array([0.0, 0.1]),
        "visual_s": np.array([0.0, 0.1]),
        "step_s": np.array([0.1, 0.3]),
        "diagnostics": {"cpu_total_s": 0.4, "real_time_factor_sequence_over_cpu": 2.0},
    }
    summary = runtime_summary(result)
    assert summary["step_s"]["max"] == pytest.approx(0.3)
    assert summary["sequence_over_cpu"] == pytest.approx(2.0)
