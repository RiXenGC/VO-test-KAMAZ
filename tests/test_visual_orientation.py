import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ins_vo_fusion import (
    FilterConfig,
    State,
    ekf_visual_orientation_update,
    quat_to_rotation,
    rotation_exp,
    rotation_log,
    rotation_to_quat,
    run_filter,
    ukf_visual_orientation_update,
    visual_relative_rotations,
)
from trajectory_metrics import runtime_summary


def sample_state():
    return State(
        np.zeros(3), np.zeros(3), np.eye(3), np.zeros(3), np.zeros(3), 0.0
    )


def synthetic_imu(times):
    return {
        "timestamp": np.asarray(times),
        "angular_velocity_x": np.zeros(len(times)),
        "angular_velocity_y": np.zeros(len(times)),
        "angular_velocity_z": np.zeros(len(times)),
        "linear_acceleration_x": np.zeros(len(times)),
        "linear_acceleration_y": np.zeros(len(times)),
        "linear_acceleration_z": np.full(len(times), 9.80665),
        "orientation_x": np.zeros(len(times)),
        "orientation_y": np.zeros(len(times)),
        "orientation_z": np.zeros(len(times)),
        "orientation_w": np.ones(len(times)),
    }


def synthetic_vo(times, rotation_wv=np.eye(3)):
    rotations = np.array(
        [np.eye(3)]
        + [rotation_exp([0.02, -0.01, 0.03])] * (len(times) - 1)
    )
    quaternions = np.array([rotation_to_quat(rotation) for rotation in rotations])
    return np.column_stack((times, np.zeros((len(times), 3)), quaternions))


def test_relative_rotation_transform_and_quaternion_sign():
    rotation_wv = rotation_exp([0.2, -0.1, 0.05])
    first = rotation_exp([0.1, -0.05, 0.02])
    second = rotation_exp([0.2, -0.1, 0.1])
    vo = np.array([
        [0.0, 0.0, 0.0, 0.0, *rotation_to_quat(first)],
        [1.0, 0.0, 0.0, 0.0, *rotation_to_quat(second)],
    ])
    actual = visual_relative_rotations(vo, rotation_wv)
    expected = rotation_wv @ (second @ first.T) @ rotation_wv.T
    assert np.allclose(actual[0], np.eye(3))
    assert np.allclose(actual[1], expected)

    vo[:, 4:8] *= -1
    assert np.allclose(visual_relative_rotations(vo, rotation_wv), actual)
    vo[0, 4:8] = 0
    with pytest.raises(ValueError):
        visual_relative_rotations(vo, rotation_wv)


def test_eskf_visual_orientation_residual_and_update():
    config = FilterConfig(vo_orientation_std=0.001)
    state = sample_state()
    measured = rotation_exp([0.02, -0.01, 0.03])
    covariance = np.eye(16)
    updated, new_covariance, nis, accepted, info = ekf_visual_orientation_update(
        state, covariance, measured, config
    )
    assert accepted
    assert np.isfinite(nis)
    assert np.linalg.norm(rotation_log(updated.R.T @ measured)) < 1e-3
    assert info["reset"]
    assert np.isfinite(new_covariance).all()


def test_ukf_visual_orientation_uses_same_measurement_model():
    from ins_vo_fusion import UnscentedTransform

    config = FilterConfig(vo_orientation_std=0.001)
    transform = UnscentedTransform(config)
    state = sample_state()
    measured = rotation_exp([0.02, -0.01, 0.03])
    covariance = np.eye(16) * 0.01
    updated, new_covariance, nis, accepted, info = ukf_visual_orientation_update(
        state, covariance, measured, config, transform, 0.0
    )
    assert accepted
    assert np.isfinite(nis)
    assert np.linalg.norm(rotation_log(updated.R.T @ measured)) < 1e-3
    assert np.isfinite(new_covariance).all()


def test_disabled_visual_orientation_creates_no_events():
    times = np.linspace(0, 0.1, 5)
    config = FilterConfig(
        use_orientation_updates=False,
        use_vo_updates=False,
        use_vo_orientation_updates=False,
    )
    result = run_filter(synthetic_imu(times), synthetic_vo(times), config, "ESKF")
    assert not result["visual_orientation_events"]
    assert result["vo_orientation_nis"].size == 0
    assert result["diagnostics"]["counts"]["vo_orientation_accepted"] == 0


def test_orientation_only_channel_is_independent_of_position_flag():
    times = np.linspace(0, 0.1, 5)
    config = FilterConfig(
        use_orientation_updates=False,
        use_vo_updates=False,
        use_vo_orientation_updates=True,
        R_WV=rotation_exp([0.1, -0.05, 0.02]),
        vo_orientation_std=0.01,
    )
    result = run_filter(synthetic_imu(times), synthetic_vo(times), config, "ESKF")
    assert result["visual_orientation_events"]
    assert not result["visual_events"]
    assert result["diagnostics"]["counts"]["vo_accepted"] == 0
    assert result["diagnostics"]["counts"]["vo_orientation_accepted"] > 0
    assert result["diagnostics"]["counts"]["vo_skipped_by_flag"] == 0


def test_ins_only_has_no_visual_orientation_updates():
    times = np.linspace(0, 0.1, 5)
    config = FilterConfig(
        use_orientation_updates=False,
        use_vo_updates=False,
        use_vo_orientation_updates=False,
    )
    result = run_filter(synthetic_imu(times), synthetic_vo(times), config, "ESKF")
    assert not result["orientation_events"]
    assert not result["visual_orientation_events"]


def test_runtime_contains_visual_orientation_stage():
    times = np.linspace(0, 0.1, 5)
    config = FilterConfig(
        use_orientation_updates=False,
        use_vo_updates=False,
        use_vo_orientation_updates=True,
    )
    result = run_filter(synthetic_imu(times), synthetic_vo(times), config, "ESKF")
    summary = runtime_summary(result)
    assert "visual_orientation_s" in summary
    assert summary["visual_orientation_s"]["max"] >= 0
    assert np.all(result["visual_orientation_s"] <= result["visual_s"])


def test_visual_orientation_gate_and_parameter_validation():
    config = FilterConfig(vo_orientation_std=0.01)
    updated, _, nis, accepted, info = ekf_visual_orientation_update(
        sample_state(), np.eye(16) * 0.01, rotation_exp([0.6, 0.0, 0.0]), config
    )
    assert nis > config.vo_orientation_nis_gate
    assert not accepted
    assert np.allclose(updated.R, np.eye(3))
    assert not info["reset"]

    invalid = FilterConfig(use_vo_orientation_updates=True, vo_orientation_std=0.0)
    with pytest.raises(ValueError):
        run_filter(synthetic_imu([0.0, 0.1]), synthetic_vo([0.0, 0.1]), invalid)


def test_vertical_only_visual_rotation_rejects_tilt_channels():
    from ins_vo_fusion import UnscentedTransform

    config = FilterConfig(
        vo_orientation_std=0.01,
        vo_orientation_vertical_only=True,
    )
    covariance = np.eye(16) * 0.01
    roll_only = rotation_exp([0.3, 0.0, 0.0])
    vertical_axis = np.array([0.0, 0.0, 1.0])

    updated, _, nis, accepted, _ = ekf_visual_orientation_update(
        sample_state(), covariance, roll_only, config, vertical_axis
    )
    assert accepted
    assert abs(nis) < 1e-12
    assert np.allclose(updated.R, np.eye(3))

    updated, _, nis, accepted, _ = ukf_visual_orientation_update(
        sample_state(), covariance, roll_only, config,
        UnscentedTransform(config), 0.0, vertical_axis,
    )
    assert accepted
    assert abs(nis) < 1e-12
    assert np.allclose(updated.R, np.eye(3))


def test_tilt_only_imu_orientation_ignores_yaw():
    from ins_vo_fusion import (
        UnscentedTransform,
        ekf_orientation_update,
        ukf_orientation_update,
    )

    config = FilterConfig(orientation_tilt_only=True)
    covariance = np.eye(16) * 0.01
    yaw_only = rotation_exp([0.0, 0.0, 0.3])
    vertical_axis = np.array([0.0, 0.0, 1.0])

    updated, _, nis, accepted, _ = ekf_orientation_update(
        sample_state(), covariance, yaw_only, config, vertical_axis
    )
    assert accepted
    assert abs(nis) < 1e-12
    assert np.allclose(updated.R, np.eye(3))

    updated, _, nis, accepted, _ = ukf_orientation_update(
        sample_state(), covariance, yaw_only, config,
        UnscentedTransform(config), 0.0, vertical_axis,
    )
    assert accepted
    assert abs(nis) < 1e-12
    assert np.allclose(updated.R, np.eye(3))
