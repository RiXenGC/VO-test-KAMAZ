import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ins_vo_fusion import (
    FilterConfig,
    quat_to_rotation,
    rotation_exp,
    rotation_log,
    run_filter,
    visual_pose_increments,
)


def imu_samples():
    times = np.array([0.0, 0.01, 0.02, 0.03])
    result = {
        "timestamp": times,
        "angular_velocity_x": np.zeros(4),
        "angular_velocity_y": np.zeros(4),
        "angular_velocity_z": np.zeros(4),
        "linear_acceleration_x": np.zeros(4),
        "linear_acceleration_y": np.zeros(4),
        "linear_acceleration_z": np.full(4, 9.80665),
        "orientation_x": np.zeros(4),
        "orientation_y": np.zeros(4),
        "orientation_z": np.zeros(4),
        "orientation_w": np.ones(4),
    }
    return result


def matrix_vo(times, positions, rotations):
    times = np.asarray(times, dtype=float)
    positions = np.asarray(positions, dtype=float)
    rotations = np.asarray(rotations, dtype=float)
    return np.column_stack((times, positions, rotations.reshape(-1, 9)))


def base_config(**changes):
    config = FilterConfig(
        mount_x_deg=0.0,
        mount_z_deg=0.0,
        use_orientation_updates=False,
        use_vo_updates=False,
        use_vo_increment_updates=False,
        use_vo_orientation_updates=False,
        use_vo_rotation_increment_updates=False,
        vo_orientation_nis_gate=1e6,
        scale_mode="frozen",
    )
    for name, value in changes.items():
        setattr(config, name, value)
    return config


class DirectOrientationModelTest(unittest.TestCase):
    def test_direct_matrix_updates_orientation_eskf_and_ukf(self):
        target = rotation_exp([0.04, -0.03, 0.08])
        vo = matrix_vo(
            [0.0, 0.02],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [np.eye(3), target],
        )
        for method in ("ESKF", "UKF"):
            with self.subTest(method=method):
                config = base_config(
                    use_vo_orientation_updates=True,
                    vo_orientation_std=1e-4,
                    initial_orientation_std=10.0,
                )
                result = run_filter(imu_samples(), vo, config, method)
                estimated = quat_to_rotation(result["q"][-1])
                error = np.linalg.norm(rotation_log(target.T @ estimated))
                self.assertLess(error, 1e-3)
                self.assertEqual(result["diagnostics"]["counts"]["vo_increment_rotation_accepted"], 0)
                self.assertGreaterEqual(result["diagnostics"]["counts"]["vo_orientation_accepted"], 1)
                self.assertEqual(len(result["increment_events"]), 0)

    def test_translation_increment_uses_optical_center_difference(self):
        vo = matrix_vo(
            [0.0, 0.02],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [np.eye(3), np.eye(3)],
        )
        config = base_config(
            use_vo_increment_updates=True,
            vo_increment_nis_gate=1e6,
        )
        result = run_filter(imu_samples(), vo, config, "ESKF")
        counts = result["diagnostics"]["counts"]
        self.assertEqual(counts["vo_accepted"], 0)
        self.assertEqual(counts["vo_orientation_accepted"], 0)
        self.assertEqual(counts["vo_increment_rotation_accepted"], 0)
        self.assertEqual(counts["vo_increment_translation_accepted"], 1)
        self.assertGreater(result["v"][-1, 0], 0.9)

    def test_rotation_increment_is_not_computed_when_disabled(self):
        vo = matrix_vo(
            [0.0, 1.0],
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            [np.eye(3), rotation_exp([0.1, 0.0, 0.0])],
        )
        increments = visual_pose_increments(
            vo, np.eye(3), np.array([0.0, 1.0]), np.zeros((2, 3)),
            include_rotation=False,
        )
        np.testing.assert_allclose(increments["translation"], [[2.0, 0.0, 0.0]])
        self.assertEqual(increments["rotation"].size, 0)
        self.assertEqual(increments["gyro"].size, 0)

    def test_optional_rotation_increment_uses_camera_to_body_rotation(self):
        rotation_wv = rotation_exp([0.2, 0.0, 0.0])
        rotation_bc = rotation_exp([0.0, -0.3, 0.1])
        visual_rotation = rotation_exp([0.05, -0.02, 0.03])
        vo = matrix_vo(
            [0.0, 1.0], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [np.eye(3), visual_rotation],
        )
        increments = visual_pose_increments(
            vo, rotation_wv, np.array([0.0, 1.0]), np.zeros((2, 3)),
            include_rotation=True, rotation_bc=rotation_bc,
        )
        expected = rotation_bc @ rotation_log(visual_rotation)
        np.testing.assert_allclose(increments["rotation"][0], expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
