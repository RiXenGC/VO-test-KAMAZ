import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from imu_preprocessing import fir_lowpass_kernel, lowpass_uniform, save_numeric_csv
from ins_vo_fusion import (
    FilterConfig,
    initialize_filter,
    motion_map_alignment,
    prepare_imu,
    rotation_exp,
    rotation_to_quat,
    run_filter,
    speed_scale_initialization,
)


def test_lowpass_seven_hz_preserves_slow_signal_and_attenuates_vibration():
    kernel = fir_lowpass_kernel(400.0, cutoff=7.0, taps=101)
    assert kernel.sum() == pytest.approx(1.0)
    times = np.arange(4000) / 400.0
    slow = np.sin(2 * np.pi * 2 * times)
    vibration = np.sin(2 * np.pi * 30 * times)
    filtered_slow = lowpass_uniform(slow, 400.0, cutoff=7.0)
    filtered_vibration = lowpass_uniform(vibration, 400.0, cutoff=7.0)
    assert np.mean(filtered_slow**2) > 0.8 * np.mean(slow**2)
    assert np.mean(filtered_vibration**2) < 0.01 * np.mean(vibration**2)


def test_speed_scale_initialization_recovers_known_scale():
    times = np.arange(0.0, 2.0, 0.1)
    scale = 2.5
    speed = 4.0
    positions = np.column_stack((speed * times / scale, np.zeros((len(times), 2))))
    vo = np.column_stack((times, positions, np.zeros((len(times), 4))))
    log_scale, diagnostics = speed_scale_initialization(vo, speed, window_s=1.5)
    assert np.exp(log_scale) == pytest.approx(scale)
    assert diagnostics["constraint"] == "prior_only_not_constant_speed"
    with pytest.raises(ValueError):
        speed_scale_initialization(vo[:2], speed)


def test_motion_alignment_recovers_known_rotation_without_gnss():
    times = np.arange(0.0, 10.01, 0.25)
    rotation = rotation_exp([0.4, -0.2, 0.3])
    body_rotations = np.array([
        rotation_exp([0.01 * t, -0.005 * t, 0.03 * t]) for t in times
    ])
    visual_rotations = rotation.T @ body_rotations @ rotation
    quaternions = np.array([rotation_to_quat(value) for value in visual_rotations])

    world_positions = np.column_stack((
        0.4 * np.cos(2 * np.pi * times / 10.0),
        5.0 * times,
        np.zeros(len(times)),
    ))
    visual_positions = (rotation.T @ world_positions.T).T
    vo = np.column_stack((times, visual_positions, quaternions))
    estimated, diagnostics = motion_map_alignment(
        vo,
        np.array([0.0, 0.0, -9.80665]),
        times,
        body_rotations,
        window_s=10.0,
    )
    assert diagnostics["quality_pass"]
    assert np.allclose(estimated, rotation, atol=1e-8)
    assert diagnostics["rotation_residual_median_deg"] < 1e-6
    assert diagnostics["gnss_used"] is False


def test_programmatic_initialization_uses_configured_speed_and_scale():
    times = np.array([0.0, 0.01, 0.02])
    imu = {
        "timestamp": times,
        "angular_velocity_x": np.zeros(3),
        "angular_velocity_y": np.zeros(3),
        "angular_velocity_z": np.zeros(3),
        "linear_acceleration_x": np.zeros(3),
        "linear_acceleration_y": np.zeros(3),
        "linear_acceleration_z": np.full(3, 9.80665),
        "orientation_x": np.zeros(3),
        "orientation_y": np.zeros(3),
        "orientation_z": np.zeros(3),
        "orientation_w": np.ones(3),
    }
    config = FilterConfig(
        initial_velocity=np.array([9.0, 0.0, 0.0]),
        initial_log_scale=np.log(2.0),
        use_orientation_updates=False,
        use_vo_updates=False,
    )
    prepared = prepare_imu(imu, config)
    state, covariance, diagnostics = initialize_filter(prepared, config)
    assert np.allclose(state.v, [9.0, 0.0, 0.0])
    assert diagnostics["initial_scale"] == pytest.approx(2.0)
    for method in ("ESKF", "UKF"):
        result = run_filter(imu, config=config, method=method)
        assert np.allclose(result["v"][0], [9.0, 0.0, 0.0])
        assert result["scale"][0, 0] == pytest.approx(2.0)
        assert np.isfinite(result["position_covariance"]).all()
        assert covariance.shape == (16, 16)



def test_filters_preserve_known_scale_on_metric_acceleration():
    times = np.linspace(0.0, 2.0, 201)
    true_scale = 5.0
    expected_position = 0.1 * times**2
    imu = {
        "timestamp": times,
        "angular_velocity_x": np.zeros(len(times)),
        "angular_velocity_y": np.zeros(len(times)),
        "angular_velocity_z": np.zeros(len(times)),
        "linear_acceleration_x": np.full(len(times), 0.2),
        "linear_acceleration_y": np.zeros(len(times)),
        "linear_acceleration_z": np.full(len(times), 9.80665),
        "orientation_x": np.zeros(len(times)),
        "orientation_y": np.zeros(len(times)),
        "orientation_z": np.zeros(len(times)),
        "orientation_w": np.ones(len(times)),
    }
    vo = np.column_stack((
        times,
        expected_position / true_scale,
        np.zeros((len(times), 2)),
        np.zeros((len(times), 4)),
    ))
    for method in ("ESKF", "UKF"):
        config = FilterConfig(
            mount_x_deg=0.0,
            mount_z_deg=0.0,
            initial_log_scale=np.log(true_scale),
            initial_log_scale_std=0.1,
            initial_velocity_std=0.01,
            initial_accel_bias_std=0.0,
            accel_bias_walk=0.0,
            accel_noise=0.01,
            use_orientation_updates=False,
            vo_position_std=0.01,
            vo_relative_std=0.0,
        )
        result = run_filter(imu, vo, config, method)
        assert result["scale"][-1, 0] == pytest.approx(true_scale, rel=0.05)
        assert result["p"][-1, 0] == pytest.approx(expected_position[-1], rel=0.05)


def test_numeric_csv_preserves_double_precision(tmp_path):
    path = tmp_path / "roundtrip.csv"
    source = np.array(
        [(1.0, 9.806650000000001, 0.1234567890123456)],
        dtype=[("timestamp", "f8"), ("acceleration", "f8"), ("rate", "f8")],
    )
    save_numeric_csv(source, path)
    restored = np.genfromtxt(path, delimiter=",", names=True)
    for name in source.dtype.names:
        assert restored[name] == source[name][0]
