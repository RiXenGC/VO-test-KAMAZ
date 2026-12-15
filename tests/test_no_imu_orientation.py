import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ins_vo_fusion import (
    FilterConfig,
    motion_map_alignment,
    prepare_imu,
    run_filter,
    rotation_exp,
    rotation_log,
    quat_to_rotation,
)
from run_eskf_orientation_models import config_for, INITIAL_SPEED


def imu_without_orientation(count=4):
    return {
        "timestamp": np.arange(count) * 0.01,
        "angular_velocity_x": np.zeros(count),
        "angular_velocity_y": np.zeros(count),
        "angular_velocity_z": np.zeros(count),
        "linear_acceleration_x": np.zeros(count),
        "linear_acceleration_y": np.zeros(count),
        "linear_acceleration_z": np.full(count, 9.80665),
    }


def matrix_vo(times, positions, rotations):
    return np.column_stack((
        np.asarray(times, dtype=float),
        np.asarray(positions, dtype=float),
        np.asarray(rotations, dtype=float).reshape(-1, 9),
    ))


class NoImuOrientationTest(unittest.TestCase):
    def test_prepare_imu_does_not_read_orientation_message(self):
        config = FilterConfig(
            mount_x_deg=0.0,
            mount_z_deg=0.0,
            use_imu_orientation_message=False,
        )
        prepared = prepare_imu(imu_without_orientation(), config)
        self.assertIsNone(prepared["relative_rotations"])
        np.testing.assert_allclose(prepared["gravity"], [0.0, 0.0, -9.80665])

    def test_filter_runs_without_imu_orientation_fields(self):
        target = rotation_exp([0.04, -0.03, 0.08])
        vo = matrix_vo(
            [0.0, 0.02], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [np.eye(3), target],
        )
        config = FilterConfig(
            mount_x_deg=0.0,
            mount_z_deg=0.0,
            initial_orientation_std=10.0,
            use_orientation_updates=False,
            use_imu_orientation_message=False,
            use_vo_updates=False,
            use_vo_orientation_updates=True,
            vo_orientation_std=1e-4,
            vo_orientation_nis_gate=1e6,
            scale_mode="frozen",
        )
        for method in ("ESKF", "UKF"):
            with self.subTest(method=method):
                result = run_filter(imu_without_orientation(), vo, config, method)
                estimated = quat_to_rotation(result["q"][-1])
                self.assertLess(np.linalg.norm(rotation_log(target.T @ estimated)), 1e-3)
                self.assertEqual(result["diagnostics"]["counts"]["orientation_accepted"], 0)
                self.assertGreaterEqual(result["diagnostics"]["counts"]["vo_orientation_accepted"], 1)

    def test_map_alignment_without_imu_rotations(self):
        times = np.arange(12, dtype=float)
        positions = np.column_stack((np.zeros(12), times, np.zeros(12)))
        rotations = np.repeat(np.eye(3)[None, :, :], 12, axis=0)
        vo = matrix_vo(times, positions, rotations)
        _, diagnostics = motion_map_alignment(
            vo, np.array([0.0, 0.0, -9.80665]), times, None,
        )
        self.assertEqual(diagnostics["mode"], "motion_plane_without_imu_orientation")
        self.assertEqual(
            diagnostics["normal_sign_selection"],
            "first_candidate_by_convention_no_imu_orientation",
        )
        self.assertIsNone(diagnostics["rotation_residual_median_deg"])
        self.assertTrue(diagnostics["quality_pass"])

    def test_report_configuration_has_no_imu_orientation_and_zero_translations(self):
        for name in ("01_INS_ONLY", "02_ORB_R", "03_ORB_R_RESET"):
            with self.subTest(name=name):
                config = config_for(name, np.eye(3))
                self.assertFalse(config.use_orientation_updates)
                self.assertFalse(config.use_imu_orientation_message)
                np.testing.assert_allclose(config.t_WV, np.zeros(3))
                np.testing.assert_allclose(config.t_BC, np.zeros(3))
                np.testing.assert_allclose(config.initial_velocity, [0.0, INITIAL_SPEED, 0.0])
                self.assertEqual(INITIAL_SPEED, 35.0 / 3.6)


if __name__ == "__main__":
    unittest.main()
