import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ins_vo_fusion import (
    ERROR_SIZE,
    P,
    SCALE,
    THETA,
    V,
    BG,
    BA,
    FilterConfig,
    State,
    UnscentedTransform,
    apply_error,
    conditional_scale_information,
    covariance_health,
    covariance_reset,
    error_between,
    initial_covariance,
    initialize_filter,
    kalman_update,
    normalize_quaternion,
    predict_state,
    process_noise,
    prepare_imu,
    quat_to_rotation,
    rotation_exp,
    rotation_log,
    rotation_to_quat,
    run_filter,
    scale_from_state,
    skew,
    static_window_index,
    ukf_measurement_update,
    visual_information,
    visual_measurement,
)


def sample_state():
    return State(
        np.array([1.0, 2.0, 3.0]),
        np.array([0.2, -0.1, 0.3]),
        rotation_exp([0.05, -0.03, 0.02]),
        np.array([0.01, -0.02, 0.03]),
        np.array([0.1, -0.05, 0.04]),
        0.1,
    )


def test_rotation_roundtrip_and_quaternion_sign():
    for vector in [
        np.zeros(3),
        np.array([1e-9, -2e-9, 3e-9]),
        np.array([0.3, -0.2, 0.1]),
        np.array([np.pi, 0, 0]),
        np.array([0, np.pi - 1e-8, 0]),
    ]:
        rotation = rotation_exp(vector)
        assert np.allclose(rotation_log(rotation), vector, atol=1e-6)
        assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10)
        assert np.linalg.det(rotation) == pytest.approx(1.0)
        quaternion = rotation_to_quat(rotation)
        assert np.allclose(quat_to_rotation(quaternion), quat_to_rotation(-quaternion), atol=1e-10)
    with pytest.raises(ValueError):
        normalize_quaternion(np.zeros(4))
    with pytest.raises(ValueError):
        normalize_quaternion(np.array([np.nan, 0, 0, 1]))


def test_error_between_and_right_orientation_update():
    state = sample_state()
    delta = np.array([
        1e-4, -2e-4, 3e-4, -1e-4, 2e-4, -3e-4,
        1e-4, -2e-4, 3e-4, -1e-4, 2e-4, -3e-4,
        1e-4, -2e-4, 3e-4, 1e-5,
    ])
    updated, clamped = apply_error(state, delta)
    assert not clamped
    assert np.allclose(error_between(state, updated), delta, atol=1e-9)
    assert np.allclose(updated.R, state.R @ rotation_exp(delta[THETA]))
    assert scale_from_state(updated) == pytest.approx(np.exp(state.log_scale + delta[SCALE]))


def test_process_noise_is_shared_and_positive():
    config = FilterConfig()
    assert np.array_equal(process_noise(config, 0.01), process_noise(config, 0.01))
    assert np.all(np.diag(process_noise(config, 0.01)) >= 0)


def test_ekf_jacobian_matches_finite_differences():
    config = FilterConfig()
    state = sample_state()
    dt = 0.01
    gyro = np.array([0.02, -0.03, 0.01])
    accel = np.array([0.4, -0.2, 0.3])
    gravity = np.array([0.1, 0.0, -9.80665])
    base = predict_state(state, gyro, accel, dt, gravity)
    omega = gyro - state.bg
    force = accel - state.ba
    F = np.eye(ERROR_SIZE)
    F[P, V] = np.eye(3) * dt
    F[V, THETA] = -state.R @ skew(force) * dt
    F[V, BA] = -state.R * dt
    F[THETA, THETA] = rotation_exp(-omega * dt)
    F[THETA, BG] = -np.eye(3) * dt
    F[P, THETA] = 0.5 * F[V, THETA] * dt
    F[P, BA] = 0.5 * F[V, BA] * dt

    epsilon = 1e-6
    for column in range(ERROR_SIZE):
        delta = np.zeros(ERROR_SIZE)
        delta[column] = epsilon
        plus = predict_state(apply_error(state, delta)[0], gyro, accel, dt, gravity)
        minus = predict_state(apply_error(state, -delta)[0], gyro, accel, dt, gravity)
        numerical = (error_between(base, plus) - error_between(base, minus)) / (2 * epsilon)
        assert np.allclose(F[:, column], numerical, atol=2e-4, rtol=2e-3)


def test_full_visual_jacobian_and_residual_sign():
    config = FilterConfig(
        visual_model="sim3_map_with_lever",
        R_WV=rotation_exp([0.1, 0.02, -0.03]),
        t_WV=np.array([0.5, -0.2, 0.1]),
        t_BC=np.array([0.3, 0.1, -0.2]),
    )
    state = sample_state()
    raw = np.array([2.0, -1.0, 4.0])
    h, H = visual_measurement(state, raw, config)
    expected_h = state.p + state.R @ config.t_BC - scale_from_state(state) * config.R_WV @ raw - config.t_WV
    assert np.allclose(-h, -expected_h)
    for column in list(range(9)) + [SCALE]:
        delta = np.zeros(ERROR_SIZE)
        delta[column] = 1e-6
        plus = visual_measurement(apply_error(state, delta)[0], raw, config)[0]
        minus = visual_measurement(apply_error(state, -delta)[0], raw, config)[0]
        assert np.allclose(H[:, column], (plus - minus) / 2e-6, atol=1e-5, rtol=1e-4)


def test_ukf_weights_and_linear_measurement():
    config = FilterConfig()
    transform = UnscentedTransform(config)
    covariance = np.eye(ERROR_SIZE)
    errors = transform.points(covariance)
    assert errors.shape == (33, ERROR_SIZE)
    assert transform.weights_mean[0] == pytest.approx(0)
    assert transform.weights_cov[0] == pytest.approx(2)
    assert transform.weights_mean[1:] == pytest.approx(np.full(32, 1 / 32))
    state = sample_state()
    predicted = np.array([state.p + error[:3] for error in errors])
    updated, new_covariance, nis, accepted, _ = ukf_measurement_update(
        state, covariance, predicted, state.p.copy(), np.eye(3) * 0.01,
        transform, 30, errors, config,
    )
    assert accepted
    assert nis == pytest.approx(0)
    assert np.allclose(updated.p, state.p)
    assert new_covariance[0, 0] == pytest.approx(1 / 101)


def test_ukf_regularization_is_logged():
    transform = UnscentedTransform(FilterConfig())
    covariance = np.eye(ERROR_SIZE)
    covariance[0, 0] = -1.0
    errors = transform.points(covariance, "test", 123.0)
    assert errors.shape == (33, ERROR_SIZE)
    assert transform.events
    assert transform.events[-1]["used_eigen"]
    assert transform.events[-1]["input_negative_eigenvalues"] == 1


def test_reset_rejected_update_and_covariance_health():
    config = FilterConfig()
    state = sample_state()
    covariance = initial_covariance(config)
    H = np.zeros((3, ERROR_SIZE))
    H[:, :3] = np.eye(3)
    updated, new_covariance, _, accepted, _ = kalman_update(
        state, covariance, np.ones(3), H, np.eye(3), 0.0, config
    )
    assert not accepted
    assert np.array_equal(updated.p, state.p)
    assert np.array_equal(new_covariance, covariance)
    reset = covariance_reset(covariance, np.array([0.01, -0.02, 0.03]))
    assert np.allclose(reset, reset.T)
    assert not np.array_equal(reset, covariance)
    negative = covariance.copy()
    negative[2, 2] = -2
    assert covariance_health(negative)["negative_eigenvalues"] == 1


def test_static_detection_and_programmatic_initialization():
    config = FilterConfig(static_window=10)
    gyro = np.zeros((20, 3))
    accel = np.ones((20, 3))
    assert static_window_index(gyro, accel, config) == 0
    gyro[3:] = 0.2
    accel[3:] = 2.0
    assert static_window_index(gyro, accel, config) > 0
    config = FilterConfig(initialization_mode="programmatic")
    state, covariance, diagnostics = initialize_filter(
        {"gyro": gyro, "accel": accel, "gravity": np.array([0, 0, -9.80665])}, config
    )
    assert not diagnostics["static_confirmed"]
    assert np.allclose(state.v, 0)
    assert covariance.shape == (ERROR_SIZE, ERROR_SIZE)


def synthetic_imu(times, accel_x=0.5):
    return {
        "timestamp": np.asarray(times),
        "angular_velocity_x": np.zeros(len(times)),
        "angular_velocity_y": np.zeros(len(times)),
        "angular_velocity_z": np.zeros(len(times)),
        "linear_acceleration_x": np.full(len(times), accel_x),
        "linear_acceleration_y": np.zeros(len(times)),
        "linear_acceleration_z": np.full(len(times), 9.80665),
        "orientation_x": np.zeros(len(times)),
        "orientation_y": np.zeros(len(times)),
        "orientation_z": np.zeros(len(times)),
        "orientation_w": np.ones(len(times)),
    }


def test_prepare_imu_uses_body_to_world_quaternion_convention():
    times = np.array([0.0, 0.1, 0.2])
    imu = synthetic_imu(times)
    rotations = np.array([
        rotation_exp([0.2, -0.1, 0.3]),
        rotation_exp([0.21, -0.08, 0.29]),
        rotation_exp([0.19, -0.05, 0.31]),
    ])
    gravity_world = np.array([0.0, 0.0, -9.80665])
    for index, rotation in enumerate(rotations):
        quaternion = rotation_to_quat(rotation)
        for axis, value in zip("xyzw", quaternion):
            imu[f"orientation_{axis}"][index] = value
        specific_force = rotation.T @ (-gravity_world)
        for axis, value in zip("xyz", specific_force):
            imu[f"linear_acceleration_{axis}"][index] = value

    config = FilterConfig()
    prepared = prepare_imu(imu, config)
    mount = prepared["mount"]
    expected_mount = rotation_exp([0.0, 0.0, np.radians(0.5)]) @ rotation_exp(
        [np.radians(-16.5), 0.0, 0.0]
    )
    assert np.allclose(mount, expected_mount)
    assert np.allclose(prepared["gravity"], gravity_world)
    initial_up = mount @ rotations[0].T @ (-gravity_world / np.linalg.norm(gravity_world))
    assert np.allclose(prepared["initial_rotation"] @ initial_up, [0.0, 0.0, 1.0])
    for index, rotation in enumerate(rotations):
        expected = prepared["initial_rotation"] @ mount @ rotations[0].T @ rotation @ mount.T
        assert np.allclose(prepared["relative_rotations"][index], expected)


def test_ins_only_has_no_vo_or_orientation_updates():
    times = np.linspace(0, 0.1, 5)
    imu = synthetic_imu(times)
    vo = np.column_stack((times, np.zeros((5, 7))))
    config = FilterConfig(use_vo_updates=False, use_orientation_updates=False)
    result = run_filter(imu, vo, config, "ESKF")
    counts = result["diagnostics"]["counts"]
    assert counts["vo_accepted"] == 0
    assert counts["orientation_accepted"] == 0
    assert counts["vo_skipped_by_flag"] == len(vo)


def test_dropout_has_exact_boundaries():
    times = np.linspace(0, 0.25, 6)
    imu = synthetic_imu(times)
    vo = np.column_stack((times, np.zeros((6, 7))))
    config = FilterConfig(use_orientation_updates=False, dropout_intervals=((0.1, 0.2),))
    result = run_filter(imu, vo, config, "ESKF")
    assert result["diagnostics"]["counts"]["vo_dropout"] == 3
    assert len(result["visual_events"]) == 3


def test_dropout_uses_time_relative_to_first_imu_sample():
    times = np.linspace(1_000_000.0, 1_000_000.25, 6)
    imu = synthetic_imu(times)
    vo = np.column_stack((times, np.zeros((len(times), 7))))
    config = FilterConfig(use_orientation_updates=False, dropout_intervals=((0.1, 0.2),))
    result = run_filter(imu, vo, config, "ESKF")
    assert result["diagnostics"]["counts"]["vo_dropout"] == 3
    assert len(result["visual_events"]) == 3


def test_filters_follow_constant_acceleration_without_reference_in_filter():
    times = np.linspace(0, 2, 200)
    imu = synthetic_imu(times)
    expected = 0.25 * times**2
    vo = np.column_stack((times, expected, np.zeros((len(times), 2)), np.zeros((len(times), 4))))
    for method in ["ESKF", "UKF"]:
        config = FilterConfig(use_orientation_updates=False, vo_position_std=1.0)
        result = run_filter(imu, vo, config, method)
        assert result["p"].shape == (len(times), 3)
        assert np.isfinite(result["p"]).all()
        assert result["diagnostics"]["counts"]["vo_accepted"] > 0
        assert result["scale"][-1, 0] > 0
        assert np.linalg.norm(result["q"], axis=1) == pytest.approx(np.ones(len(times)))


def test_frozen_scale_has_zero_variance_and_no_information_updates():
    times = np.linspace(0, 0.2, 5)
    imu = synthetic_imu(times)
    vo = np.column_stack((times, np.ones((len(times), 3)), np.zeros((len(times), 4))))
    config = FilterConfig(scale_mode="frozen", use_orientation_updates=False)
    assert initial_covariance(config)[SCALE, SCALE] == 0
    assert process_noise(config, 0.01)[SCALE, SCALE] == 0
    result = run_filter(imu, vo, config, "ESKF")
    assert np.allclose(result["scale"], 1)
    assert result["diagnostics"]["scale_information"]["accepted_updates"] == 0
    ukf_result = run_filter(imu, vo, config, "UKF")
    assert np.allclose(ukf_result["scale"], 1)
    assert ukf_result["diagnostics"]["scale_information"]["accepted_updates"] == 0
    state, H = visual_measurement(sample_state(), np.ones(3), config)
    assert np.all(H[:, SCALE] == 0)


def test_nonzero_frozen_scale_is_preserved_and_not_estimated():
    times = np.linspace(0.0, 0.2, 5)
    imu = synthetic_imu(times)
    vo = np.column_stack((times, np.ones((len(times), 3)), np.zeros((len(times), 4))))
    initial_log_scale = np.log(2.5)
    for method in ("ESKF", "UKF"):
        config = FilterConfig(
            scale_mode="frozen", use_orientation_updates=False,
            initial_log_scale=initial_log_scale,
        )
        result = run_filter(imu, vo, config, method)
        assert np.allclose(result["scale"], 2.5)
        assert np.allclose(result["log_scale"], initial_log_scale)
        assert result["diagnostics"]["scale_information"]["accepted_updates"] == 0

        external = sample_state()
        external.log_scale = initial_log_scale
        external_config = FilterConfig(
            scale_mode="frozen", use_orientation_updates=False,
            external_state=external,
        )
        external_result = run_filter(imu, vo, external_config, method)
        assert np.allclose(external_result["scale"], 2.5)
        assert np.allclose(external_result["log_scale"], initial_log_scale)

    state = sample_state()
    state.log_scale = initial_log_scale
    h, H = visual_measurement(state, np.ones(3), config)
    np.testing.assert_allclose(h, state.p - 2.5)
    assert np.all(H[:, SCALE] == 0)


def test_dropout_logs_relative_intervals_and_age_of_last_accepted_pose():
    times = np.linspace(1000.0, 1000.4, 9)
    imu = synthetic_imu(times)
    vo = np.column_stack((times, np.ones((len(times), 3)), np.zeros((len(times), 4))))
    config = FilterConfig(use_orientation_updates=False, dropout_intervals=((0.1, 0.2),))
    result = run_filter(imu, vo, config, "ESKF")
    assert result["vo_age"][0, 0] == pytest.approx(0.0)
    assert result["vo_age"][1, 0] == pytest.approx(0.0)
    assert result["vo_age"][2, 0] == pytest.approx(0.05)
    assert result["vo_age"][3, 0] == pytest.approx(0.10)
    assert np.isfinite(result["vo_age"][3:]).all()
    event = result["diagnostics"]["dropout_events"][0]
    assert event["start_relative_s"] == pytest.approx(0.1)
    assert event["candidates"] == 3
    assert event["last_accepted_before"] == pytest.approx(1000.05)


def test_scale_information_and_conditional_complement():
    state = sample_state()
    config = FilterConfig()
    raw = np.array([2.0, 1.0, 0.5])
    information = visual_information(state, raw, config)
    assert information.shape == (ERROR_SIZE, ERROR_SIZE)
    assert information[SCALE, SCALE] > 0
    conditional, rank, condition = conditional_scale_information(information)
    assert np.isfinite(conditional)
    assert rank > 0
    assert condition > 0



def test_quaternion_matrix_roundtrip_for_general_rotations():
    for vector in ([2.8, 0.1, -0.2], [-2.0, 1.0, 0.4], [0.01, -0.02, 0.03]):
        rotation = rotation_exp(vector)
        recovered = quat_to_rotation(rotation_to_quat(rotation))
        assert np.allclose(recovered, rotation, atol=1e-10)


def test_known_nis_and_joseph_covariance_on_linear_example():
    state = sample_state()
    covariance = np.eye(ERROR_SIZE)
    H = np.zeros((3, ERROR_SIZE))
    H[:, P] = np.eye(3)
    innovation = np.array([1.0, 0.0, 0.0])
    updated, new_covariance, nis, accepted, info = kalman_update(
        state, covariance, innovation, H, np.eye(3), 30.0, FilterConfig()
    )
    assert accepted
    assert nis == pytest.approx(0.5)
    assert np.allclose(updated.p, state.p + [0.5, 0.0, 0.0])
    assert np.allclose(new_covariance[P, P], 0.5 * np.eye(3))
    assert info["delta_norm"] == pytest.approx(0.5)


def test_scale_clamp_records_old_and_new_log_scale():
    state = sample_state()
    covariance = np.eye(ERROR_SIZE)
    H = np.zeros((1, ERROR_SIZE))
    H[0, SCALE] = -1e3
    innovation = np.array([1e6])
    _, _, _, accepted, info = kalman_update(
        state, covariance, innovation, H, np.ones((1, 1)), 1e30, FilterConfig()
    )
    assert accepted
    assert info["scale_clamped"]
    assert info["log_scale_before"] == pytest.approx(state.log_scale)
    assert info["log_scale_after"] == -8.0


def test_duplicate_time_policy_and_distinct_visual_timestamp():
    imu = synthetic_imu([0.0, 0.0, 0.01, 0.02])
    vo = np.array([[0.005, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        run_filter(imu, vo, FilterConfig(time_policy="error"), "ESKF")
    result = run_filter(imu, vo, FilterConfig(time_policy="skip_duplicates"), "ESKF")
    assert result["diagnostics"]["time_events"]
    assert result["diagnostics"]["time_events"][0]["dt"] == 0.0
    assert len(result["visual_events"]) == 1
    event = result["visual_events"][0]
    assert event["source_vo_timestamp"] == pytest.approx(0.005)
    assert event["imu_timestamp"] == pytest.approx(0.01)
    assert event["time_offset"] == pytest.approx(0.005)


def test_added_noise_is_reproducible_for_fixed_seed():
    times = np.linspace(0.0, 0.2, 8)
    imu = synthetic_imu(times)
    positions = np.column_stack((times, np.zeros((len(times), 2))))
    vo = np.column_stack((times, positions, np.zeros((len(times), 4))))
    config = FilterConfig(use_orientation_updates=False, vo_extra_std=2.0, random_seed=42)
    first = run_filter(imu, vo, config, "ESKF")
    second = run_filter(imu, vo, config, "ESKF")
    assert np.allclose(first["p"], second["p"])
    assert np.allclose(first["log_scale"], second["log_scale"])
    assert len(first["visual_events"]) == len(second["visual_events"])
