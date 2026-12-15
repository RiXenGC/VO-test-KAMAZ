import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ins_vo_fusion as fusion


def synthetic_imu(times):
    times = np.asarray(times, dtype=float)
    size = len(times)
    result = {
        "timestamp": times,
        "orientation_x": np.zeros(size), "orientation_y": np.zeros(size),
        "orientation_z": np.zeros(size), "orientation_w": np.ones(size),
    }
    for axis in "xyz":
        result[f"angular_velocity_{axis}"] = np.zeros(size)
        result[f"linear_acceleration_{axis}"] = np.zeros(size)
    result["linear_acceleration_z"][:] = 9.80665
    return result


def synthetic_vo(times):
    rotations = np.array([
        fusion.rotation_exp([0.0, 0.0, 0.01 * index])
        for index in range(len(times))
    ])
    return np.column_stack((times, np.zeros((len(times), 3)), rotations.reshape(-1, 9)))


def orientation_config(segment_s=None):
    return fusion.FilterConfig(
        mount_x_deg=0.0, mount_z_deg=0.0,
        initial_velocity=np.zeros(3), initial_log_scale=0.0,
        use_orientation_updates=False, use_vo_updates=False,
        use_vo_increment_updates=False, use_vo_rotation_increment_updates=False,
        use_vo_orientation_updates=True, vo_orientation_std=0.01,
        vo_orientation_nis_gate=1e6, vo_orientation_segment_s=segment_s,
        scale_mode="frozen",
    )


def test_constant_process_noise_and_bias_walk():
    config = orientation_config()
    dt = 0.01
    first = fusion.process_noise(config, dt)
    second = fusion.process_noise(config, dt)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(
        np.diag(first)[fusion.V], np.full(3, config.accel_noise**2 * dt),
    )
    np.testing.assert_allclose(
        np.diag(first)[fusion.THETA], np.full(3, config.gyro_noise**2 * dt),
    )
    np.testing.assert_allclose(
        np.diag(first)[fusion.BG], np.full(3, config.gyro_bias_walk**2 * dt),
    )
    np.testing.assert_allclose(
        np.diag(first)[fusion.BA], np.full(3, config.accel_bias_walk**2 * dt),
    )
    assert first[fusion.SCALE, fusion.SCALE] == 0.0


def test_segmented_orientation_reanchors_without_increment_or_speed(monkeypatch):
    times = np.arange(0.0, 20.2, 0.1)
    vo_times = np.arange(0.0, 21.0, 1.0)
    captured = []
    original = fusion.ekf_visual_orientation_update

    def capture(state, covariance, measured, config, vertical_axis=None, additional_covariance=None):
        captured.append((measured.copy(), additional_covariance))
        return original(
            state, covariance, measured, config, vertical_axis,
            additional_covariance=additional_covariance,
        )

    monkeypatch.setattr(fusion, "ekf_visual_orientation_update", capture)
    for name in ["visual_pose_increments", "ekf_visual_update", "ekf_constant_speed_update"]:
        monkeypatch.setattr(fusion, name, lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError(name)))

    result = fusion.run_filter(
        synthetic_imu(times), synthetic_vo(vo_times),
        orientation_config(segment_s=10.0), "ESKF",
    )
    anchors = result["orientation_anchor_events"]
    assert [event["segment"] for event in anchors] == [0, 1, 2]
    assert [event["vo_timestamp"] for event in anchors] == [0.0, 10.0, 20.0]
    event_times = np.array([event["vo_timestamp"] for event in result["visual_orientation_events"]])
    assert not np.any(np.isin(event_times, [0.0, 10.0, 20.0]))
    assert result["diagnostics"]["counts"]["vo_orientation_anchor"] == 3
    assert result["diagnostics"]["counts"]["vo_orientation_accepted"] == 18
    assert result["diagnostics"]["counts"]["vo_increment_translation_accepted"] == 0
    assert result["diagnostics"]["counts"]["vo_increment_rotation_accepted"] == 0
    assert result["diagnostics"]["counts"]["constant_speed_accepted"] == 0
    assert np.all(result["log_scale"] == 0.0)
    assert np.all(result["scale"] == 1.0)
    assert all(item[1] is not None for item in captured)


def test_second_segment_uses_current_filter_orientation():
    times = np.arange(0.0, 11.2, 0.1)
    vo_times = np.arange(0.0, 12.0, 1.0)
    result = fusion.run_filter(
        synthetic_imu(times), synthetic_vo(vo_times),
        orientation_config(segment_s=10.0), "ESKF",
    )
    anchors = result["orientation_anchor_events"]
    assert len(anchors) == 2
    second_anchor = np.asarray(anchors[1]["filter_rotation"])
    assert not np.allclose(second_anchor, np.eye(3))
    assert np.allclose(second_anchor.T @ second_anchor, np.eye(3), atol=1e-8)
    assert anchors[1]["visual_rotation_index"] == 10
    assert np.all(np.asarray(anchors[1]["orientation_covariance_diagonal"]) >= 0.0)


def test_invalid_segment_duration_is_rejected():
    times = np.linspace(0.0, 0.1, 3)
    with pytest.raises(ValueError, match="участка"):
        fusion.run_filter(
            synthetic_imu(times), synthetic_vo(times),
            orientation_config(segment_s=0.0), "ESKF",
        )
