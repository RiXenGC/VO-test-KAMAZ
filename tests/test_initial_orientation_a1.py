import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ins_vo_fusion import (
    FilterConfig,
    prepare_imu,
    quat_to_rotation,
    rotation_exp,
    rotation_log,
    rotation_to_quat,
    run_filter,
    visual_relative_rotations,
)


def imu_with_initial_tilt(count=4):
    initial_imu_rotation = rotation_exp([0.2, 0.0, 0.0])
    quaternion = rotation_to_quat(initial_imu_rotation)[None, :].repeat(count, axis=0)
    return {
        "timestamp": np.arange(count) * 0.01,
        "angular_velocity_x": np.zeros(count),
        "angular_velocity_y": np.zeros(count),
        "angular_velocity_z": np.zeros(count),
        "linear_acceleration_x": np.zeros(count),
        "linear_acceleration_y": np.zeros(count),
        "linear_acceleration_z": np.full(count, 9.80665),
        "orientation_x": quaternion[:, 0],
        "orientation_y": quaternion[:, 1],
        "orientation_z": quaternion[:, 2],
        "orientation_w": quaternion[:, 3],
    }


def test_a1_includes_initial_filter_rotation():
    target = rotation_exp([0.04, -0.03, 0.08])
    initial_filter_rotation = rotation_exp([0.2, 0.0, 0.0])
    vo = np.column_stack((
        np.array([0.0, 0.02]),
        np.zeros((2, 3)),
        np.array([np.eye(3), target]).reshape(2, 9),
    ))
    config = FilterConfig(
        mount_x_deg=0.0,
        mount_z_deg=0.0,
        initial_orientation_std=10.0,
        use_orientation_updates=False,
        use_imu_orientation_message=True,
        use_vo_updates=False,
        use_vo_orientation_updates=True,
        vo_orientation_std=1e-4,
        vo_orientation_nis_gate=1e6,
        scale_mode="frozen",
    )
    prepared = prepare_imu(imu_with_initial_tilt(), config)
    initial_filter_rotation = prepared["initial_rotation"]
    result = run_filter(imu_with_initial_tilt(), vo, config, "ESKF")
    estimated = quat_to_rotation(result["q"][-1])
    expected = initial_filter_rotation @ target
    error = np.linalg.norm(rotation_log(expected.T @ estimated))
    assert error < 1e-3


def test_visual_rotation_composition_with_nonidentity_initial_frame():
    first = rotation_exp([0.1, -0.05, 0.02])
    second = rotation_exp([0.2, -0.1, 0.1])
    initial_filter_rotation = rotation_exp([-0.1, 0.15, -0.05])
    rotation_wv = rotation_exp([0.2, -0.1, 0.05])
    quaternions = np.array([rotation_to_quat(first), rotation_to_quat(second)])
    vo = np.column_stack((
        np.array([0.0, 1.0]),
        np.zeros((2, 3)),
        quaternions,
    ))
    actual = visual_relative_rotations(vo, rotation_wv, initial_filter_rotation)
    expected = initial_filter_rotation @ rotation_wv @ (second @ first.T) @ rotation_wv.T
    np.testing.assert_allclose(actual[0], initial_filter_rotation, atol=1e-12)
    np.testing.assert_allclose(actual[1], expected, atol=1e-12)
