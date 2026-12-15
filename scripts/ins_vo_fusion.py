"""Слабосвязанное комплексирование БИНС и монокулярной визуальной одометрии.

Система координат фильтра: локальная система первого положения БИНС.
ГНСС в этот модуль не передаётся: он используется только во внешней оценке.
"""

from dataclasses import dataclass, field as dataclass_field
import time
from pathlib import Path

import numpy as np


from imu_preprocessing import (
    filter_imu_signals,
    fir_lowpass_kernel,
    lowpass_uniform,
    save_numeric_csv,
)


# -----//----- 1. Повороты и кватернионы (порядок xyzw) -----//-----
def normalize_quaternion(q):
    q = np.asarray(q, dtype=float)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(q).all() or np.any(norms < 1e-12):
        raise ValueError("Нулевой или нечисленный кватернион")
    return q / norms


def quat_multiply(q1, q2):
    """Произведение кватернионов; поддерживает одиночные и пакетные значения."""
    q1, q2 = np.asarray(q1), np.asarray(q2)
    x1, y1, z1, w1 = np.moveaxis(q1, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(q2, -1, 0)
    return np.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        axis=-1,
    )


def quat_conjugate(q):
    q = np.asarray(q)
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def quat_to_rotation(q):
    """Кватернион ориентации тела в матрицу body→world."""
    x, y, z, w = np.moveaxis(normalize_quaternion(q), -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def rotation_to_quat(rotation):
    """Матрица поворота в единичный кватернион xyzw."""
    r = np.asarray(rotation)
    trace = np.trace(r, axis1=-2, axis2=-1)
    q = np.empty(r.shape[:-2] + (4,))
    positive = trace > 0
    if np.ndim(trace) == 0:
        positive = np.asarray([bool(trace > 0)])
        r = r[None]
        q = q[None]
        trace = trace[None]
    for index in range(len(r)):
        m = r[index]
        if positive[index]:
            s = np.sqrt(max(trace[index] + 1.0, 1e-15)) * 2
            q[index] = [
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
                0.25 * s,
            ]
        else:
            diagonal = np.diag(m)
            largest = int(np.argmax(diagonal))
            if largest == 0:
                s = np.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-15)) * 2
                q[index] = [
                    0.25 * s,
                    (m[0, 1] + m[1, 0]) / s,
                    (m[0, 2] + m[2, 0]) / s,
                    (m[2, 1] - m[1, 2]) / s,
                ]
            elif largest == 1:
                s = np.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-15)) * 2
                q[index] = [
                    (m[0, 1] + m[1, 0]) / s,
                    0.25 * s,
                    (m[1, 2] + m[2, 1]) / s,
                    (m[0, 2] - m[2, 0]) / s,
                ]
            else:
                s = np.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-15)) * 2
                q[index] = [
                    (m[0, 2] + m[2, 0]) / s,
                    (m[1, 2] + m[2, 1]) / s,
                    0.25 * s,
                    (m[1, 0] - m[0, 1]) / s,
                ]
    q = normalize_quaternion(q)
    if q.shape[0] == 1 and np.asarray(rotation).ndim == 2:
        return q[0]
    return q


def skew(vector):
    vector = np.asarray(vector)
    x, y, z = np.moveaxis(vector, -1, 0)
    zeros = np.zeros_like(x)
    return np.stack((zeros, -z, y, z, zeros, -x, -y, x, zeros), axis=-1).reshape(
        vector.shape[:-1] + (3, 3)
    )


def rotation_exp(vector):
    """Экспонента малого поворота: вектор вращения → матрица."""
    vector = np.asarray(vector, dtype=float)
    angle = np.linalg.norm(vector, axis=-1)
    axis = vector / np.where(angle[..., None] > 1e-12, angle[..., None], 1.0)
    k = skew(axis)
    eye = np.broadcast_to(np.eye(3), k.shape)
    a = np.where(angle > 1e-8, np.sin(angle), angle - angle**3 / 6)
    b = np.where(angle > 1e-8, 1 - np.cos(angle), angle**2 / 2)
    return eye + a[..., None, None] * k + b[..., None, None] * (k @ k)


def rotation_log(rotation):
    """Логарифм поворота с отдельной устойчивой веткой около π."""
    rotation = np.asarray(rotation)
    cosine = np.clip((np.trace(rotation, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cosine)

    if angle > np.pi - 1e-6:
        quaternion = normalize_quaternion(rotation_to_quat(rotation))
        if quaternion[3] < 0:
            quaternion = -quaternion
        vector_norm = np.linalg.norm(quaternion[:3])
        if vector_norm < 1e-12:
            return np.zeros(3)
        quaternion_angle = 2 * np.arccos(np.clip(quaternion[3], -1.0, 1.0))
        return quaternion[:3] / vector_norm * quaternion_angle

    vector = np.stack(
        (
            rotation[..., 2, 1] - rotation[..., 1, 2],
            rotation[..., 0, 2] - rotation[..., 2, 0],
            rotation[..., 1, 0] - rotation[..., 0, 1],
        ),
        axis=-1,
    )
    sine = np.sin(angle)
    safe_sine = np.where(np.abs(sine) > 1e-12, sine, 1.0)
    factor = np.where(angle > 1e-8, angle / (2 * safe_sine), 0.5)
    return factor[..., None] * vector


# -----//----- 2. Состояние и настраиваемые параметры -----//-----


@dataclass
class State:
    p: np.ndarray
    v: np.ndarray
    R: np.ndarray
    bg: np.ndarray
    ba: np.ndarray
    log_scale: float = 0.0

    def copy(self):
        return State(
            self.p.copy(), self.v.copy(), self.R.copy(), self.bg.copy(),
            self.ba.copy(), float(self.log_scale),
        )


@dataclass
class FilterConfig:
    gyro_noise: float = 0.04
    accel_noise: float = 0.8
    gyro_bias_walk: float = 2e-4
    accel_bias_walk: float = 5e-3
    log_scale_walk: float = 1e-4
    scale_mode: str = "estimate_log"  # estimate_log или frozen для заранее известного масштаба.
    orientation_std: float = 0.04
    orientation_stride: int = 10
    orientation_tilt_only: bool = False
    vo_position_std: float = 0.20
    vo_relative_std: float = 0.03
    nis_gate: float = 30.0
    orientation_nis_gate: float = 1e4
    initial_position_std: float = 1.0
    initial_velocity: np.ndarray = dataclass_field(default_factory=lambda: np.zeros(3))
    initial_log_scale: float = 0.0
    initial_velocity_std: float = 10.0
    initial_orientation_std: float = 0.05
    initial_gyro_bias_std: float = 0.03
    initial_accel_bias_std: float = 1.0
    initial_log_scale_std: float = 2.0
    mount_x_deg: float = -16.5  # Поворот по часовой стрелке при взгляде против +X.
    mount_z_deg: float = 0.5
    ukf_alpha: float = 1.0
    ukf_beta: float = 2.0
    ukf_kappa: float = 0.0
    use_orientation_updates: bool = True
    # True: кватернион задаёт начальный наклон; поправки включаются отдельным флагом выше.
    use_imu_orientation_message: bool = True
    gravity_W: np.ndarray | None = None
    use_vo_updates: bool = True
    use_vo_increment_updates: bool = False
    # Дополнительный канал ΔR→гироскоп отключён: основная модель использует прямую коррекцию по R.
    use_vo_rotation_increment_updates: bool = False
    vo_translation_increment_std: float = 1.0
    vo_rotation_increment_std: float = 0.05
    vo_increment_nis_gate: float = 30.0
    use_vo_orientation_updates: bool = False
    vo_orientation_std: float = 0.10
    vo_orientation_nis_gate: float = 30.0
    vo_orientation_stride: int = 1
    vo_orientation_vertical_only: bool = False
    vo_orientation_segment_s: float | None = None
    constant_speed_mps: float | None = None
    constant_speed_std: float = 1.0
    constant_speed_stride: int = 40
    constant_speed_nis_gate: float = 30.0
    initialization_mode: str = "programmatic"
    external_state: State | None = None
    static_window: int = 400
    static_gyro_std_max: float = 0.03
    static_accel_std_max: float = 0.5
    visual_model: str = "aligned_position_no_lever"
    R_WV: np.ndarray = dataclass_field(default_factory=lambda: np.eye(3))
    t_WV: np.ndarray = dataclass_field(default_factory=lambda: np.zeros(3))
    t_BC: np.ndarray = dataclass_field(default_factory=lambda: np.zeros(3))
    R_BC: np.ndarray = dataclass_field(default_factory=lambda: np.eye(3))
    calibration_status: str = "unverified_zero_map_and_lever_assumptions"
    time_policy: str = "skip_duplicates"
    max_imu_dt: float = 0.1
    large_update_norm: float = 50.0
    log_scale_min: float = -8.0
    log_scale_max: float = 8.0
    scenario: str = "nominal"
    dropout_intervals: tuple = ()
    vo_gap_threshold_s: float = 0.25
    vo_extra_std: float = 0.0
    vo_outlier_amplitude: float = 0.0
    vo_outlier_stride: int = 100
    vo_time_shift: float = 0.0
    random_seed: int = 42


ERROR_SIZE = 16
P = slice(0, 3)
V = slice(3, 6)
THETA = slice(6, 9)
BG = slice(9, 12)
BA = slice(12, 15)
SCALE = 15


def mount_rotation(config):
    """Поворот датчик → кузов: сначала OX, затем небольшой поворот OZ."""
    roll_x = rotation_exp([np.radians(config.mount_x_deg), 0.0, 0.0])
    yaw_z = rotation_exp([0.0, 0.0, np.radians(config.mount_z_deg)])
    return yaw_z @ roll_x


def initial_covariance(config):
    std = np.r_[
        np.full(3, config.initial_position_std),
        np.full(3, config.initial_velocity_std),
        np.full(3, config.initial_orientation_std),
        np.full(3, config.initial_gyro_bias_std),
        np.full(3, config.initial_accel_bias_std),
        0.0 if config.scale_mode == "frozen" else config.initial_log_scale_std,
    ]
    return np.diag(std**2)


def process_noise(config, dt):
    """Постоянная дискретная модель шума и случайного блуждания смещений."""
    Q = np.zeros((ERROR_SIZE, ERROR_SIZE))
    Q[V, V] = np.eye(3) * config.accel_noise**2 * dt
    Q[P, P] = np.eye(3) * config.accel_noise**2 * dt**3 / 3
    Q[THETA, THETA] = np.eye(3) * config.gyro_noise**2 * dt
    Q[BG, BG] = np.eye(3) * config.gyro_bias_walk**2 * dt
    Q[BA, BA] = np.eye(3) * config.accel_bias_walk**2 * dt
    Q[SCALE, SCALE] = 0.0 if config.scale_mode == "frozen" else config.log_scale_walk**2 * dt
    return Q


def predict_state(state, gyro, accel, dt, gravity):
    """Номинальный инерциальный прогноз без изменения смещений и логарифма масштаба."""
    omega = gyro - state.bg
    specific_force = accel - state.ba
    acceleration = state.R @ specific_force + gravity
    result = state.copy()
    result.p = state.p + state.v * dt + 0.5 * acceleration * dt**2
    result.v = state.v + acceleration * dt
    result.R = state.R @ rotation_exp(omega * dt)
    return result


def scale_from_state(state):
    return float(np.exp(state.log_scale))


def apply_error(state, error, protect_scale=False, config=None):
    """Применяет локальную ошибку; ограничение масштаба происходит только при protect_scale."""
    result = state.copy()
    result.p += error[P]
    result.v += error[V]
    result.R = result.R @ rotation_exp(error[THETA])
    result.bg += error[BG]
    result.ba += error[BA]
    unbounded = result.log_scale + float(error[SCALE])
    frozen = config is not None and config.scale_mode == "frozen"
    result.log_scale = 0.0 if frozen else unbounded
    clamped = False
    if protect_scale and config is not None and not frozen:
        bounded = float(np.clip(unbounded, config.log_scale_min, config.log_scale_max))
        clamped = bounded != unbounded
        result.log_scale = bounded
    if not np.isfinite(result.log_scale):
        raise FloatingPointError("Логарифм масштаба стал NaN/Inf")
    return result, clamped


def error_between(reference, state):
    return np.r_[
        state.p - reference.p,
        state.v - reference.v,
        rotation_log(reference.R.T @ state.R),
        state.bg - reference.bg,
        state.ba - reference.ba,
        state.log_scale - reference.log_scale,
    ]


def covariance_health(matrix):
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2)
    return {
        "min_eigenvalue": float(eigenvalues[0]),
        "negative_eigenvalues": int(np.sum(eigenvalues < 0)),
    }


def safe_covariance(matrix):
    matrix = (matrix + matrix.T) / 2
    if not np.isfinite(matrix).all():
        raise FloatingPointError("Ковариация содержит NaN/Inf")
    return matrix


def covariance_reset(covariance, delta_theta):
    """Согласованный ESKF reset после правой мультипликативной поправки."""
    G = np.eye(ERROR_SIZE)
    G[THETA, THETA] = np.eye(3) - 0.5 * skew(delta_theta)
    return safe_covariance(G @ covariance @ G.T)


def kalman_update(state, covariance, innovation, H, R, gate, config):
    """ESKF-коррекция: NIS, Joseph и согласованный reset."""
    S = H @ covariance @ H.T + R
    nis = float(innovation @ np.linalg.solve(S, innovation))
    info = {
        "innovation": innovation.copy(),
        "S_diag": np.diag(S).copy(),
        "R_diag": np.diag(R).copy(),
        "log_scale_before": float(state.log_scale),
        "log_scale_after": float(state.log_scale),
        "delta_norm": 0.0,
        "delta_theta_norm": 0.0,
        "scale_clamped": False,
        "reset": False,
        "large_update": False,
    }
    if not np.isfinite(nis):
        raise FloatingPointError("NIS содержит NaN/Inf")
    if nis > gate:
        return state, covariance, nis, False, info

    K = np.linalg.solve(S, (covariance @ H.T).T).T
    delta = K @ innovation
    corrected, clamped = apply_error(state, delta, protect_scale=True, config=config)
    covariance = (np.eye(ERROR_SIZE) - K @ H) @ covariance @ (np.eye(ERROR_SIZE) - K @ H).T
    covariance = covariance + K @ R @ K.T
    covariance = covariance_reset(covariance, delta[THETA])
    info.update(
        delta_norm=float(np.linalg.norm(delta)),
        delta_theta_norm=float(np.linalg.norm(delta[THETA])),
        scale_clamped=clamped,
        log_scale_after=float(corrected.log_scale),
        reset=True,
        large_update=bool(np.linalg.norm(delta) > config.large_update_norm),
    )
    return corrected, safe_covariance(covariance), nis, True, info


def ekf_predict(state, covariance, gyro, accel, dt, gravity, config):
    predicted = predict_state(state, gyro, accel, dt, gravity)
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
    covariance = F @ covariance @ F.T + process_noise(config, dt)
    return predicted, safe_covariance(covariance)


def orientation_residual(state, measured_rotation):
    return rotation_log(state.R.T @ measured_rotation)


def project_imu_tilt(state, vectors, config, vertical_axis):
    """Убирает курсовую составляющую ориентации БИНС при выбранном режиме."""
    if not config.orientation_tilt_only:
        return vectors
    if vertical_axis is None:
        raise ValueError("Для наклона БИНС нужна ось гравитации")
    vertical_axis = np.asarray(vertical_axis, dtype=float)
    local_axis = state.R.T @ (vertical_axis / np.linalg.norm(vertical_axis))
    vertical = np.einsum("...i,i->...", vectors, local_axis)[..., None] * local_axis
    return vectors - vertical


def ekf_orientation_update(
    state, covariance, measured_rotation, config, vertical_axis=None
):
    innovation = project_imu_tilt(
        state, orientation_residual(state, measured_rotation), config, vertical_axis
    )
    H = np.zeros((3, ERROR_SIZE))
    H[:, THETA] = np.eye(3)
    if config.orientation_tilt_only:
        local_axis = state.R.T @ (vertical_axis / np.linalg.norm(vertical_axis))
        H[:, THETA] -= np.outer(local_axis, local_axis)
    R = np.eye(3) * config.orientation_std**2
    return kalman_update(
        state, covariance, innovation, H, R, config.orientation_nis_gate, config
    )


def ekf_constant_speed_update(state, covariance, config):
    """Ограничение квадрата скорости без навязывания её направления."""
    speed_squared = float(state.v @ state.v)
    if config.constant_speed_mps is None:
        raise ValueError("Не задана скорость для скалярного ограничения")
    H = np.zeros((1, ERROR_SIZE))
    H[0, V] = 2.0 * state.v
    innovation = np.array([config.constant_speed_mps**2 - speed_squared])
    return kalman_update(
        state, covariance, innovation, H,
        np.array([[config.constant_speed_std**2]]),
        config.constant_speed_nis_gate, config,
    )


def vo_rotation_series(vo):
    """Возвращает матрицы из прямого VO-экспорта; старый TUM поддерживается для тестов."""
    vo = np.asarray(vo, dtype=float)
    if vo.ndim != 2 or vo.shape[1] not in (8, 13):
        raise ValueError("Ожидается N×13 с матрицей R или legacy N×8 TUM")
    if vo.shape[1] == 13:
        rotations = vo[:, 4:13].reshape(-1, 3, 3)
    else:
        rotations = quat_to_rotation(vo[:, 4:8])
    if not np.isfinite(rotations).all():
        raise ValueError("Матрица ориентации VO содержит NaN/Inf")
    return rotations


def visual_relative_rotations(vo, rotation_wv, initial_filter_rotation=None):
    """Формирует R_WB,0 R_WV R_VC,k R_VC,0ᵀ R_WVᵀ без перехода к ΔR/Δt."""
    vo = np.asarray(vo, dtype=float)
    if len(vo) == 0:
        return np.empty((0, 3, 3))
    if initial_filter_rotation is None:
        initial_filter_rotation = np.eye(3)
    rotations = vo_rotation_series(vo)
    relative = rotations @ rotations[0].T
    return initial_filter_rotation @ rotation_wv @ relative @ rotation_wv.T


def visual_pose_increments(
    vo, rotation_wv, imu_times, imu_gyro, time_shift=0.0,
    include_rotation=False, rotation_bc=None,
):
    """Вычисляет Δp/Δt; дополнительный канал ΔR включается только явно."""
    vo = np.asarray(vo, dtype=float)
    if len(vo) < 2:
        return {
            "start_time": np.array([]), "end_time": np.array([]), "dt": np.array([]),
            "translation": np.empty((0, 3)), "rotation": np.empty((0, 3)),
            "gyro": np.empty((0, 3)),
        }
    start_time = vo[:-1, 0] + time_shift
    end_time = vo[1:, 0] + time_shift
    dt = end_time - start_time
    if np.any(dt <= 0):
        raise ValueError("Метки VO должны строго возрастать")

    translation = np.diff(vo[:, 1:4], axis=0) @ rotation_wv.T / dt[:, None]
    rotation = np.empty((0, 3))
    gyro = np.empty((0, 3))
    if include_rotation:
        if rotation_bc is None:
            raise ValueError("Для канала ΔR требуется матрица R_BC камера→кузов")
        rotations = vo_rotation_series(vo)
        rotation = np.array([
            rotation_bc @ rotation_log(rotations[index - 1].T @ rotations[index])
            for index in range(1, len(vo))
        ]) / dt[:, None]
        gyro = np.array([
            np.mean(imu_gyro[(imu_times > start) & (imu_times <= end)], axis=0)
            if np.any((imu_times > start) & (imu_times <= end))
            else imu_gyro[np.argmin(np.abs(imu_times - end))]
            for start, end in zip(start_time, end_time)
        ])
    return {
        "start_time": start_time, "end_time": end_time, "dt": dt,
        "translation": translation, "rotation": rotation, "gyro": gyro,
    }


def project_visual_rotation(state, vectors, config, vertical_axis):
    """Оставляет при необходимости только поворот вокруг начальной вертикали."""
    if not config.vo_orientation_vertical_only:
        return vectors
    if vertical_axis is None:
        raise ValueError("Для вертикальной составляющей VO нужна ось гравитации")
    vertical_axis = np.asarray(vertical_axis, dtype=float)
    local_axis = state.R.T @ (vertical_axis / np.linalg.norm(vertical_axis))
    return np.einsum("...i,i->...", vectors, local_axis)[..., None] * local_axis


def ekf_visual_orientation_update(
    state, covariance, measured_rotation, config, vertical_axis=None,
    additional_covariance=None,
):
    """Коррекция относительной визуальной ориентации с отдельным NIS."""
    innovation = project_visual_rotation(
        state, orientation_residual(state, measured_rotation), config, vertical_axis
    )
    H = np.zeros((3, ERROR_SIZE))
    H[:, THETA] = np.eye(3)
    if config.vo_orientation_vertical_only:
        local_axis = state.R.T @ (vertical_axis / np.linalg.norm(vertical_axis))
        H[:, THETA] = np.outer(local_axis, local_axis)
    measurement_covariance = np.eye(3) * config.vo_orientation_std**2
    if additional_covariance is not None:
        anchor_covariance = (additional_covariance + additional_covariance.T) / 2
        if not np.isfinite(anchor_covariance).all():
            raise ValueError("Ковариация ориентационной опоры содержит NaN/Inf")
        measurement_covariance = measurement_covariance + anchor_covariance
    return kalman_update(
        state, covariance, innovation, H, measurement_covariance,
        config.vo_orientation_nis_gate, config,
    )


def vo_noise(state, config):
    distance = np.linalg.norm(state.p)
    variance = (config.vo_position_std + config.vo_relative_std * distance) ** 2
    return np.eye(3) * variance


def visual_measurement(state, raw_vo_position, config):
    """Общая визуальная модель h_V и её якобиан для ESKF."""
    scale = scale_from_state(state)
    rotated_map = config.R_WV @ raw_vo_position
    H = np.zeros((3, ERROR_SIZE))
    H[:, P] = np.eye(3)
    if config.visual_model == "sim3_map_with_lever":
        h = state.p + state.R @ config.t_BC - scale * rotated_map - config.t_WV
        H[:, THETA] = -state.R @ skew(config.t_BC)
    elif config.visual_model == "aligned_position_no_lever":
        h = state.p - scale * rotated_map - config.t_WV
    else:
        raise ValueError(f"Неизвестная visual_model: {config.visual_model}")
    H[:, SCALE] = 0.0 if config.scale_mode == "frozen" else -scale * rotated_map
    return h, H


def visual_information(state, raw_vo_position, config):
    """Линейизованный информационный вклад визуального измерения HᵀR⁻¹H."""
    _, H = visual_measurement(state, raw_vo_position, config)
    variance = np.diag(vo_noise(state, config))
    return H.T @ (H / variance[:, None])


def conditional_scale_information(information):
    """Информация λ после исключения остальных компонент через дополнение Шура."""
    rest = (information[:SCALE, :SCALE] + information[:SCALE, :SCALE].T) / 2
    cross = information[SCALE, :SCALE]
    eigenvalues = np.linalg.eigvalsh(rest)
    positive = eigenvalues[eigenvalues > 1e-12]
    rank = int(np.sum(positive > 0))
    condition = float(eigenvalues.max() / positive.min()) if len(positive) else np.inf
    conditional = information[SCALE, SCALE] - cross @ np.linalg.pinv(rest) @ cross.T
    return float(conditional), rank, condition


def ekf_visual_update(state, covariance, raw_vo_position, config):
    h, H = visual_measurement(state, raw_vo_position, config)
    innovation = -h
    return kalman_update(state, covariance, innovation, H, vo_noise(state, config), config.nis_gate, config)


def translation_increment_measurement(state, visual_velocity, config):
    """Модель средней линейной скорости из приращения положения VO."""
    predicted_visual = scale_from_state(state) * visual_velocity
    H = np.zeros((3, ERROR_SIZE))
    H[:, V] = np.eye(3)
    H[:, SCALE] = -predicted_visual
    return state.v - predicted_visual, H


def ekf_translation_increment_update(state, covariance, visual_velocity, config):
    h, H = translation_increment_measurement(state, visual_velocity, config)
    return kalman_update(
        state, covariance, -h, H,
        np.eye(3) * config.vo_translation_increment_std**2,
        config.vo_increment_nis_gate, config,
    )


def ekf_rotation_increment_update(state, covariance, visual_gyro, imu_gyro, config):
    """Коррекция смещения гироскопа по угловой скорости из ΔR."""
    innovation = visual_gyro - (imu_gyro - state.bg)
    H = np.zeros((3, ERROR_SIZE))
    H[:, BG] = np.eye(3)
    return kalman_update(
        state, covariance, innovation, H,
        np.eye(3) * config.vo_rotation_increment_std**2,
        config.vo_increment_nis_gate, config,
    )


class UnscentedTransform:
    def __init__(self, config):
        self.n = ERROR_SIZE
        n = self.n
        self.lambda_ = config.ukf_alpha**2 * (n + config.ukf_kappa) - n
        if n + self.lambda_ <= 0:
            raise ValueError("n + lambda_UT должно быть положительным")
        self.gamma = np.sqrt(n + self.lambda_)
        self.weights_mean = np.full(2 * n + 1, 1 / (2 * (n + self.lambda_)))
        self.weights_cov = self.weights_mean.copy()
        self.weights_mean[0] = self.lambda_ / (n + self.lambda_)
        self.weights_cov[0] = self.weights_mean[0] + 1 - config.ukf_alpha**2 + config.ukf_beta
        if not np.isfinite(self.weights_mean).all() or not np.isfinite(self.weights_cov).all():
            raise ValueError("Веса UKF содержат NaN/Inf")
        self.events = []

    def points(self, covariance, stage="unspecified", timestamp=np.nan):
        health = covariance_health(covariance)
        jitter = 0.0
        attempts = 0
        used_eigen = False
        for attempt in range(6):
            attempts = attempt + 1
            try:
                root = np.linalg.cholesky(covariance + np.eye(self.n) * jitter)
                break
            except np.linalg.LinAlgError:
                jitter = 1e-12 if jitter == 0 else jitter * 10
        else:
            used_eigen = True
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            root = eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 1e-12)))
        if jitter > 0 or used_eigen or health["negative_eigenvalues"]:
            self.events.append({
                "timestamp": float(timestamp),
                "stage": stage,
                "attempts": attempts,
                "jitter": float(jitter),
                "used_eigen": used_eigen,
                "input_min_eigenvalue": health["min_eigenvalue"],
                "input_negative_eigenvalues": health["negative_eigenvalues"],
            })
        return np.concatenate(
            (np.zeros((1, self.n)), self.gamma * root.T, -self.gamma * root.T), axis=0
        )


def ukf_predict(state, covariance, gyro, accel, dt, gravity, config, transform, timestamp):
    nominal = predict_state(state, gyro, accel, dt, gravity)
    errors = transform.points(covariance, "predict", timestamp)
    sigma_states = [
        predict_state(apply_error(state, error, config=config)[0], gyro, accel, dt, gravity)
        for error in errors
    ]
    propagated = np.array([error_between(nominal, sigma) for sigma in sigma_states])
    mean_error = np.sum(transform.weights_mean[:, None] * propagated, axis=0)
    nominal = apply_error(nominal, mean_error, config=config)[0]
    propagated = np.array([error_between(nominal, sigma) for sigma in sigma_states])
    covariance = np.einsum("i,ij,ik->jk", transform.weights_cov, propagated, propagated)
    return nominal, safe_covariance(covariance + process_noise(config, dt))


def ukf_measurement_update(
    state, covariance, predicted_measurements, measurement, measurement_covariance,
    transform, gate, errors, config,
):
    """UKF-коррекция по одному набору сигма-точек."""
    mean_z = np.sum(transform.weights_mean[:, None] * predicted_measurements, axis=0)
    dz = predicted_measurements - mean_z
    S = np.einsum("i,ij,ik->jk", transform.weights_cov, dz, dz) + measurement_covariance
    cross = np.einsum("i,ij,ik->jk", transform.weights_cov, errors, dz)
    innovation = measurement - mean_z
    nis = float(innovation @ np.linalg.solve(S, innovation))
    info = {
        "innovation": innovation.copy(),
        "S_diag": np.diag(S).copy(),
        "R_diag": np.diag(measurement_covariance).copy(),
        "log_scale_before": float(state.log_scale),
        "log_scale_after": float(state.log_scale),
        "delta_norm": 0.0,
        "delta_theta_norm": 0.0,
        "scale_clamped": False,
        "reset": False,
        "large_update": False,
    }
    if not np.isfinite(nis):
        raise FloatingPointError("NIS UKF содержит NaN/Inf")
    if nis > gate:
        return state, covariance, nis, False, info
    K = np.linalg.solve(S, cross.T).T
    delta = K @ innovation
    corrected, clamped = apply_error(state, delta, protect_scale=True, config=config)
    covariance = covariance - K @ S @ K.T
    info.update(
        delta_norm=float(np.linalg.norm(delta)),
        delta_theta_norm=float(np.linalg.norm(delta[THETA])),
        scale_clamped=clamped,
        log_scale_after=float(corrected.log_scale),
        large_update=bool(np.linalg.norm(delta) > config.large_update_norm),
    )
    return corrected, safe_covariance(covariance), nis, True, info


def ukf_orientation_update(
    state, covariance, measured_rotation, config, transform, timestamp, vertical_axis=None
):
    errors = transform.points(covariance, "orientation", timestamp)
    rotations = np.array([state.R @ rotation_exp(error[THETA]) for error in errors])
    predicted = np.array([rotation_log(state.R.T @ rotation) for rotation in rotations])
    predicted = project_imu_tilt(state, predicted, config, vertical_axis)
    measurement = project_imu_tilt(
        state, rotation_log(state.R.T @ measured_rotation), config, vertical_axis
    )
    return ukf_measurement_update(
        state, covariance, predicted, measurement,
        np.eye(3) * config.orientation_std**2, transform,
        config.orientation_nis_gate, errors, config,
    )


def ukf_constant_speed_update(state, covariance, config, transform, timestamp):
    """Сигма-точечное ограничение квадрата скорости."""
    if config.constant_speed_mps is None:
        raise ValueError("Не задана скорость для скалярного ограничения")
    errors = transform.points(covariance, "constant_speed", timestamp)
    predicted = np.array([
        [
            apply_error(state, error, config=config)[0].v
            @ apply_error(state, error, config=config)[0].v
            - config.constant_speed_mps**2
        ]
        for error in errors
    ])
    return ukf_measurement_update(
        state, covariance, predicted, np.zeros(1),
        np.array([[config.constant_speed_std**2]]), transform,
        config.constant_speed_nis_gate, errors, config,
    )


def ukf_visual_update(state, covariance, raw_vo_position, config, transform, timestamp):
    errors = transform.points(covariance, "visual", timestamp)
    predicted = np.array([
        visual_measurement(apply_error(state, error, config=config)[0], raw_vo_position, config)[0]
        for error in errors
    ])
    return ukf_measurement_update(
        state, covariance, predicted, np.zeros(3), vo_noise(state, config),
        transform, config.nis_gate, errors, config,
    )


def ukf_translation_increment_update(
    state, covariance, visual_velocity, config, transform, timestamp
):
    errors = transform.points(covariance, "translation_increment", timestamp)
    predicted = np.array([
        translation_increment_measurement(
            apply_error(state, error, config=config)[0], visual_velocity, config
        )[0]
        for error in errors
    ])
    return ukf_measurement_update(
        state, covariance, predicted, np.zeros(3),
        np.eye(3) * config.vo_translation_increment_std**2,
        transform, config.vo_increment_nis_gate, errors, config,
    )


def ukf_rotation_increment_update(
    state, covariance, visual_gyro, imu_gyro, config, transform, timestamp
):
    errors = transform.points(covariance, "rotation_increment", timestamp)
    predicted = np.array([
        imu_gyro - apply_error(state, error, config=config)[0].bg for error in errors
    ])
    return ukf_measurement_update(
        state, covariance, predicted, visual_gyro,
        np.eye(3) * config.vo_rotation_increment_std**2,
        transform, config.vo_increment_nis_gate, errors, config,
    )


def ukf_visual_orientation_update(
    state, covariance, measured_rotation, config, transform, timestamp, vertical_axis=None,
    additional_covariance=None,
):
    """Сигма-точечная коррекция относительной визуальной ориентации."""
    errors = transform.points(covariance, "visual_orientation", timestamp)
    rotations = np.array([state.R @ rotation_exp(error[THETA]) for error in errors])
    predicted = np.array([rotation_log(state.R.T @ rotation) for rotation in rotations])
    predicted = project_visual_rotation(state, predicted, config, vertical_axis)
    measurement = project_visual_rotation(
        state, orientation_residual(state, measured_rotation), config, vertical_axis
    )
    measurement_covariance = np.eye(3) * config.vo_orientation_std**2
    if additional_covariance is not None:
        anchor_covariance = (additional_covariance + additional_covariance.T) / 2
        if not np.isfinite(anchor_covariance).all():
            raise ValueError("Ковариация ориентационной опоры содержит NaN/Inf")
        measurement_covariance = measurement_covariance + anchor_covariance
    return ukf_measurement_update(
        state, covariance, predicted, measurement, measurement_covariance, transform,
        config.vo_orientation_nis_gate, errors, config,
    )


def prepare_imu(imu, config):
    mount = mount_rotation(config)
    gyro = np.column_stack([imu[f"angular_velocity_{axis}"] for axis in "xyz"]) @ mount.T
    accel = np.column_stack([imu[f"linear_acceleration_{axis}"] for axis in "xyz"]) @ mount.T
    gravity = (
        np.array([0.0, 0.0, -9.80665])
        if config.gravity_W is None else np.asarray(config.gravity_W, dtype=float).copy()
    )
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or np.linalg.norm(gravity) < 1e-9:
        raise ValueError("Нужен корректный gravity_W")
    if not config.use_imu_orientation_message:
        return {
            "gyro": gyro, "accel": accel, "relative_rotations": None,
            "gravity": gravity, "mount": mount, "initial_rotation": np.eye(3),
        }

    q = np.column_stack([imu[f"orientation_{axis}"] for axis in "xyzw"])
    if not np.isfinite(q).all() or np.linalg.norm(q, axis=1).min() < 1e-12:
        raise ValueError("Обнаружен нулевой или нечисленный кватернион")
    rotations = quat_to_rotation(normalize_quaternion(q))
    relative = mount @ rotations[0].T @ rotations @ mount.T

    # Из сообщения берём только наклон. Начальный курс по-прежнему задаёт OY системы B0.
    body_up = mount @ rotations[0].T @ np.array([0.0, 0.0, 1.0])
    body_up /= np.linalg.norm(body_up)
    body_forward = np.array([0.0, 1.0, 0.0])
    body_forward -= (body_forward @ body_up) * body_up
    if np.linalg.norm(body_forward) < 1e-9:
        raise ValueError("Невозможно определить начальный курс по заданной вертикали")
    body_forward /= np.linalg.norm(body_forward)
    body_left = np.cross(body_up, body_forward)
    body_left /= np.linalg.norm(body_left)
    body_basis = np.column_stack((body_forward, body_left, body_up))
    world_basis = np.column_stack((
        np.array([0.0, 1.0, 0.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ))
    initial_rotation = world_basis @ body_basis.T
    relative = initial_rotation @ relative
    return {
        "gyro": gyro, "accel": accel, "relative_rotations": relative,
        "gravity": gravity, "mount": mount, "initial_rotation": initial_rotation,
    }


def static_window_index(gyro, accel, config):
    """Возвращает индекс первого окна с малыми стандартными отклонениями каналов."""
    window = config.static_window
    for start in range(0, len(gyro) - window + 1, max(1, window // 4)):
        gyro_std = gyro[start:start + window].std(axis=0).max()
        accel_std = accel[start:start + window].std(axis=0).max()
        if gyro_std <= config.static_gyro_std_max and accel_std <= config.static_accel_std_max:
            return start
    return None


def initialize_filter(prepared, config):
    """Явная инициализация: external, static или программный макет."""
    if config.external_state is not None:
        external = config.external_state.copy()
        if config.scale_mode == "frozen":
            external.log_scale = 0.0
        return external, initial_covariance(config), {
            "mode": "external", "static_confirmed": False,
        }

    initial_rotation = prepared.get("initial_rotation", np.eye(3))
    static_index = None
    if config.initialization_mode == "static":
        static_index = static_window_index(prepared["gyro"], prepared["accel"], config)

    if static_index is not None:
        window = config.static_window
        gyro_mean = prepared["gyro"][static_index:static_index + window].mean(axis=0)
        accel_mean = prepared["accel"][static_index:static_index + window].mean(axis=0)
        expected_force = -prepared["gravity"]
        state = State(
            np.zeros(3), np.zeros(3), initial_rotation.copy(), gyro_mean,
            accel_mean - expected_force, 0.0,
        )
        diagnostics = {
            "mode": "static", "static_confirmed": True,
            "static_start_index": int(static_index),
            "static_samples": int(window),
            "measured_specific_force": accel_mean.tolist(),
            "expected_specific_force": expected_force.tolist(),
            "initial_accel_residual": (accel_mean - expected_force).tolist(),
        }
        return state, initial_covariance(config), diagnostics

    if config.initialization_mode not in ("programmatic", "static"):
        raise ValueError(f"Неизвестный initialization_mode: {config.initialization_mode}")
    sample_count = min(config.static_window, len(prepared["gyro"]))
    measured_force = prepared["accel"][:sample_count].mean(axis=0)
    expected_force = -prepared["gravity"]
    residual = measured_force - expected_force
    state = State(
        np.zeros(3), config.initial_velocity.copy(), initial_rotation.copy(),
        np.zeros(3), np.zeros(3), float(config.initial_log_scale),
    )
    return state, initial_covariance(config), {
        "mode": "programmatic",
        "static_confirmed": False,
        "initial_orientation_source": "imu_quaternion" if config.use_imu_orientation_message else "identity",
        "initial_rotation": initial_rotation.tolist(),
        "static_samples_checked": int(sample_count),
        "initial_velocity": state.v.tolist(),
        "initial_log_scale": float(state.log_scale),
        "initial_scale": scale_from_state(state),
        "measured_specific_force": measured_force.tolist(),
        "expected_specific_force": expected_force.tolist(),
        "initial_accel_residual": residual.tolist(),
        "gravity_norm": float(np.linalg.norm(prepared["gravity"])),
        "measured_specific_force_norm": float(np.linalg.norm(measured_force)),
        "initial_accel_residual_norm": float(np.linalg.norm(residual)),
        "warning": "Стоянка не подтверждена; начальные скорость и масштаб заданы конфигурацией как априорные оценки",
    }


def speed_scale_initialization(vo, speed_mps, window_s=1.5):
    """Оценивает начальный масштаб по заданной скорости и начальному пути VO."""
    vo = np.asarray(vo, dtype=float)
    if vo.ndim != 2 or vo.shape[1] not in (8, 13) or len(vo) < 3:
        raise ValueError("Для инициализации масштаба нужны не менее трёх поз VO")
    if not np.isfinite(speed_mps) or speed_mps <= 0:
        raise ValueError("Начальная скорость должна быть положительной")

    selected = vo[vo[:, 0] <= vo[0, 0] + window_s + 1e-9]
    if len(selected) < 3:
        raise ValueError("Недостаточно поз VO в окне инициализации масштаба")
    positions = selected[:, 1:4]
    if not np.isfinite(positions).all():
        raise ValueError("Начальная траектория VO содержит NaN/Inf")

    path_length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    duration = float(selected[-1, 0] - selected[0, 0])
    if path_length <= 1e-9 or duration <= 0:
        raise ValueError("Вырожденный начальный участок VO для оценки масштаба")

    scale = speed_mps * duration / path_length
    diagnostics = {
        "mode": "initial_speed_path",
        "requested_window_s": float(window_s),
        "actual_duration_s": duration,
        "samples": int(len(selected)),
        "speed_mps": float(speed_mps),
        "visual_path_length": path_length,
        "scale": float(scale),
        "log_scale": float(np.log(scale)),
        "start_timestamp": float(selected[0, 0]),
        "end_timestamp": float(selected[-1, 0]),
        "constraint": "prior_only_not_constant_speed",
    }
    return float(np.log(scale)), diagnostics


def motion_map_alignment(
    vo,
    gravity,
    imu_timestamp,
    imu_relative_rotations,
    window_s=10.0,
):
    """Согласует карту по движению; проверка поворотов БИНС выполняется только при их наличии."""
    vo = np.asarray(vo, dtype=float)
    if vo.ndim != 2 or vo.shape[1] not in (8, 13) or len(vo) < 10:
        raise ValueError("Для согласования карты нужны не менее десяти поз VO")

    selected = vo[vo[:, 0] <= vo[0, 0] + window_s + 1e-9]
    if len(selected) < 10:
        raise ValueError("Недостаточно поз VO в окне согласования карты")
    points = selected[:, 1:4]
    centered = points - points.mean(axis=0)
    _, singular_values, visual_basis = np.linalg.svd(centered, full_matrices=False)
    if singular_values[0] <= 1e-9:
        raise ValueError("Вырожденная траектория для согласования карты")

    visual_forward = visual_basis[0]
    if visual_forward @ (points[-1] - points[0]) < 0:
        visual_forward = -visual_forward

    up = -np.asarray(gravity, dtype=float) / np.linalg.norm(gravity)
    world_forward = np.array([0.0, 1.0, 0.0])  # По схеме БИНС ось OY направлена вперёд.
    world_forward = world_forward - (world_forward @ up) * up
    world_forward /= np.linalg.norm(world_forward)
    world_left = np.cross(up, world_forward)
    world_left /= np.linalg.norm(world_left)
    world_basis = np.column_stack((world_forward, world_left, up))

    times = np.asarray(imu_timestamp, dtype=float)
    rotations = (
        None if imu_relative_rotations is None
        else np.asarray(imu_relative_rotations, dtype=float)
    )
    right = np.searchsorted(times, selected[:, 0]).clip(1, len(times) - 1)
    left = right - 1
    nearest = np.where(
        np.abs(times[left] - selected[:, 0]) <= np.abs(times[right] - selected[:, 0]),
        left,
        right,
    )
    time_offsets = np.abs(times[nearest] - selected[:, 0])
    visual_rotations = vo_rotation_series(selected) if rotations is not None else None
    initial_visual_rotation = visual_rotations[0] if visual_rotations is not None else None

    candidates = []
    for normal_sign in (1.0, -1.0):
        visual_normal = normal_sign * visual_basis[-1]
        visual_left = np.cross(visual_normal, visual_forward)
        visual_left /= np.linalg.norm(visual_left)
        visual_normal = np.cross(visual_forward, visual_left)
        visual_normal /= np.linalg.norm(visual_normal)
        basis = np.column_stack((visual_forward, visual_left, visual_normal))
        rotation = world_basis @ basis.T

        residuals = []
        if rotations is not None:
            for index, visual_rotation in enumerate(visual_rotations):
                visual_relative = visual_rotation @ initial_visual_rotation.T
                predicted = rotation @ visual_relative @ rotation.T
                measured = rotations[nearest[index]] @ rotations[0].T
                residuals.append(np.linalg.norm(rotation_log(measured.T @ predicted)))
        residuals = np.asarray(residuals)
        candidates.append({
            "normal_sign": normal_sign,
            "rotation": rotation,
            "median_residual_rad": float(np.median(residuals)) if residuals.size else None,
            "p95_residual_rad": float(np.percentile(residuals, 95)) if residuals.size else None,
        })

    best = candidates[0] if rotations is None else min(
        candidates, key=lambda candidate: candidate["median_residual_rad"]
    )
    direction_ratio = float(singular_values[0] / max(singular_values[1], 1e-12))
    plane_ratio = float(singular_values[-1] / singular_values[0])
    median_deg = (
        None if best["median_residual_rad"] is None
        else float(np.degrees(best["median_residual_rad"]))
    )
    quality_pass = bool(
        direction_ratio >= 5.0
        and plane_ratio <= 0.05
        and (rotations is None or median_deg <= 15.0)
        and time_offsets.max() <= 0.02
    )
    diagnostics = {
        "mode": (
            "motion_plane_without_imu_orientation" if rotations is None
            else "motion_plane_with_imu_rotation_check"
        ),
        "normal_sign_selection": (
            "first_candidate_by_convention_no_imu_orientation" if rotations is None
            else "minimum_imu_visual_rotation_residual"
        ),
        "requested_window_s": float(window_s),
        "actual_duration_s": float(selected[-1, 0] - selected[0, 0]),
        "samples": int(len(selected)),
        "singular_values": singular_values.tolist(),
        "direction_ratio": direction_ratio,
        "plane_ratio": plane_ratio,
        "plane_rms": float(singular_values[-1] / np.sqrt(len(selected))),
        "R_WV": best["rotation"].tolist(),
        "rotation_determinant": float(np.linalg.det(best["rotation"])),
        "orthogonality_error": float(np.linalg.norm(
            best["rotation"].T @ best["rotation"] - np.eye(3)
        )),
        "rotation_residual_median_deg": median_deg,
        "rotation_residual_p95_deg": (
            None if best["p95_residual_rad"] is None
            else float(np.degrees(best["p95_residual_rad"]))
        ),
        "normal_candidates": [
            {key: value for key, value in candidate.items() if key != "rotation"}
            for candidate in candidates
        ],
        "max_imu_association_offset_s": float(time_offsets.max()),
        "quality_pass": quality_pass,
        "calibration_status": (
            "motion_plane_with_imu_rotation_check_unverified_lever"
            if quality_pass else "identity_fallback_failed_motion_geometry"
        ),
        "gnss_used": False,
    }
    return best["rotation"], diagnostics


def empty_output(count, times):
    output = {
        name: np.empty((count, *size) if isinstance(size, tuple) else (count, size))
        for name, size in {
            "p": 3, "v": 3, "q": 4, "bg": 3, "ba": 3,
            "log_scale": 1, "scale": 1, "position_std": 3,
            "velocity_std": 3, "orientation_std": 3, "bg_std": 3,
            "ba_std": 3, "log_scale_std": 1, "covariance_min_eig": 1,
            "covariance_negative_eigs": 1, "position_covariance": (3, 3),
            "predict_s": 1, "orientation_s": 1, "visual_s": 1, "step_s": 1,
            "visual_orientation_s": 1,
            "increment_s": 1,
            "constant_speed_s": 1,
            "vo_age": 1,
        }.items()
    }
    output["timestamp"] = times.copy()
    return output


def run_filter(imu, vo=None, config=None, method="ESKF"):
    """Последовательный ESKF/UKF по исходным меткам IMU без ГНСС внутри фильтра."""
    config = FilterConfig() if config is None else config
    method = "ESKF" if method.upper() == "EKF" else method.upper()
    if method not in ("ESKF", "UKF"):
        raise ValueError("method должен быть ESKF или UKF")
    if config.use_vo_orientation_updates and (
        config.vo_orientation_std <= 0 or config.vo_orientation_stride < 1
    ):
        raise ValueError("Некорректные шум или шаг визуальной ориентации")
    if config.vo_orientation_segment_s is not None and (
        not np.isfinite(config.vo_orientation_segment_s) or config.vo_orientation_segment_s <= 0
    ):
        raise ValueError("Длительность ориентационного участка должна быть положительной")

    times = np.asarray(imu["timestamp"], dtype=float)
    if len(times) == 0 or not np.isfinite(times).all():
        raise ValueError("Пустые или нечисленные метки IMU")
    prepared = prepare_imu(imu, config)
    vertical_axis = -prepared["gravity"] / np.linalg.norm(prepared["gravity"])
    state, covariance, initialization = initialize_filter(prepared, config)
    initial_filter_rotation = state.R.copy()
    transform = UnscentedTransform(config) if method == "UKF" else None
    output = empty_output(len(times), times)

    if vo is None:
        vo = np.empty((0, 13))
    vo = np.asarray(vo, dtype=float)
    if vo.ndim != 2 or vo.shape[1] not in (8, 13):
        raise ValueError("VO должен иметь N×13 с матрицей R или legacy N×8 TUM")
    segmented_orientation = config.vo_orientation_segment_s is not None
    vo_absolute_rotation = (
        vo_rotation_series(vo) if segmented_orientation and len(vo) else None
    )
    vo_relative_rotation = (
        visual_relative_rotations(vo, config.R_WV, initial_filter_rotation)
        if config.use_vo_orientation_updates and not segmented_orientation
        else np.empty((0, 3, 3))
    )
    rng = np.random.default_rng(config.random_seed)
    vo_original_time = vo[:, 0].copy()
    vo_time = vo_original_time + config.vo_time_shift
    vo_position = vo[:, 1:4].copy()
    increments = (
        visual_pose_increments(
            vo, config.R_WV, times, prepared["gyro"], config.vo_time_shift,
            include_rotation=config.use_vo_rotation_increment_updates,
            rotation_bc=config.R_BC,
        )
        if config.use_vo_increment_updates else None
    )
    if config.vo_extra_std > 0 and len(vo_position):
        vo_position += rng.normal(0.0, config.vo_extra_std, vo_position.shape)
    if config.vo_outlier_amplitude and len(vo_position):
        vo_position[:: config.vo_outlier_stride, 0] += config.vo_outlier_amplitude

    def in_dropout(timestamp):
        # Интервалы сценария задаются от первой метки IMU, а не в шкале Unix.
        relative_timestamp = timestamp - times[0]
        return any(
            start - 1e-9 <= relative_timestamp <= end + 1e-9
            for start, end in config.dropout_intervals
        )

    vo_index = 0
    counts = {
        "orientation_accepted": 0, "orientation_rejected": 0,
        "vo_accepted": 0, "vo_rejected": 0, "vo_duplicate": 0,
        "vo_dropout": 0, "vo_outside_before": 0, "vo_outside_after": 0,
        "vo_skipped_by_flag": len(vo) if not (
            config.use_vo_updates
            or config.use_vo_orientation_updates
            or config.use_vo_increment_updates
        ) else 0,
        "vo_orientation_accepted": 0, "vo_orientation_rejected": 0,
        "vo_orientation_anchor": 0,
        "vo_increment_translation_accepted": 0, "vo_increment_translation_rejected": 0,
        "vo_increment_rotation_accepted": 0, "vo_increment_rotation_rejected": 0,
        "constant_speed_accepted": 0, "constant_speed_rejected": 0,
    }
    orientation_events, visual_events, clamp_events, time_events = [], [], [], []
    visual_orientation_events = []
    orientation_anchor_events = []
    orientation_segment = None
    anchor_filter_rotation = None
    anchor_visual_rotation = None
    anchor_covariance = None
    increment_events = []
    constant_speed_events = []
    information_matrix = np.zeros((ERROR_SIZE, ERROR_SIZE))
    scale_information_events = []
    orientation_nis, visual_nis, visual_orientation_nis = [], [], []
    translation_increment_nis, rotation_increment_nis = [], []
    constant_speed_nis = []
    last_candidate_timestamp = None
    last_accepted_vo_timestamp = None
    cpu_started = time.perf_counter()

    for index, timestamp in enumerate(times):
        step_started = time.perf_counter()
        predict_started = step_started
        if index > 0:
            dt = float(times[index] - times[index - 1])
            if not np.isfinite(dt) or dt <= 0 or dt > config.max_imu_dt:
                event = {"imu_index": index, "timestamp": float(timestamp), "dt": dt}
                duplicate = dt == 0 and config.time_policy == "skip_duplicates"
                if not duplicate and config.time_policy == "error":
                    raise ValueError(f"Недопустимый интервал IMU: {event}")
                if config.time_policy not in ("skip", "skip_duplicates", "clamp"):
                    raise ValueError(f"Неизвестная time_policy: {config.time_policy}")
                time_events.append({**event, "policy": config.time_policy})
                dt = 0.0 if duplicate or config.time_policy == "skip" else config.max_imu_dt
            if method == "ESKF":
                state, covariance = ekf_predict(
                    state, covariance, prepared["gyro"][index - 1],
                    prepared["accel"][index - 1], dt, prepared["gravity"], config,
                )
            else:
                state, covariance = ukf_predict(
                    state, covariance, prepared["gyro"][index - 1],
                    prepared["accel"][index - 1], dt, prepared["gravity"], config,
                    transform, timestamp,
                )
        output["predict_s"][index] = time.perf_counter() - predict_started

        orientation_started = time.perf_counter()
        if config.use_orientation_updates and index % config.orientation_stride == 0:
            if method == "ESKF":
                state, covariance, nis, accepted, info = ekf_orientation_update(
                    state, covariance, prepared["relative_rotations"][index], config, vertical_axis,
                )
            else:
                state, covariance, nis, accepted, info = ukf_orientation_update(
                    state, covariance, prepared["relative_rotations"][index], config,
                    transform, timestamp, vertical_axis,
                )
            counts["orientation_accepted" if accepted else "orientation_rejected"] += 1
            orientation_nis.append(nis)
            orientation_events.append({
                "timestamp": float(timestamp), "imu_index": index,
                "NIS": float(nis), "accepted": bool(accepted), **info,
            })
        output["orientation_s"][index] = time.perf_counter() - orientation_started

        constant_speed_started = time.perf_counter()
        if (
            config.constant_speed_mps is not None
            and index % config.constant_speed_stride == 0
        ):
            if method == "ESKF":
                state, covariance, nis, accepted, info = ekf_constant_speed_update(
                    state, covariance, config
                )
            else:
                state, covariance, nis, accepted, info = ukf_constant_speed_update(
                    state, covariance, config, transform, timestamp
                )
            counts["constant_speed_accepted" if accepted else "constant_speed_rejected"] += 1
            constant_speed_nis.append(nis)
            constant_speed_events.append({
                "timestamp": float(timestamp), "imu_index": index,
                "NIS": float(nis), "accepted": bool(accepted), **info,
            })
        output["constant_speed_s"][index] = time.perf_counter() - constant_speed_started

        visual_started = time.perf_counter()
        visual_orientation_elapsed = 0.0
        increment_elapsed = 0.0
        while vo_index < len(vo) and vo_time[vo_index] <= timestamp:
            current_vo_index = vo_index
            vo_index += 1
            vo_timestamp = float(vo_time[current_vo_index])
            if vo_timestamp < times[0]:
                counts["vo_outside_before"] += 1
                continue
            if (
                not config.use_vo_updates
                and not config.use_vo_orientation_updates
                and not config.use_vo_increment_updates
            ):
                continue
            if in_dropout(vo_timestamp):
                counts["vo_dropout"] += 1
                continue
            if last_candidate_timestamp is not None and vo_timestamp <= last_candidate_timestamp:
                counts["vo_duplicate"] += 1
                continue
            raw = vo_position[current_vo_index]
            if not np.isfinite(raw).all():
                counts["vo_rejected"] += 1
                continue

            if config.use_vo_updates:
                if method == "ESKF":
                    state, covariance, nis, accepted, info = ekf_visual_update(state, covariance, raw, config)
                else:
                    state, covariance, nis, accepted, info = ukf_visual_update(
                        state, covariance, raw, config, transform, timestamp,
                    )
                counts["vo_accepted" if accepted else "vo_rejected"] += 1
                if accepted:
                    last_accepted_vo_timestamp = vo_timestamp
                if accepted and config.scale_mode != "frozen":
                    information = visual_information(state, raw, config)
                    information_matrix += information
                    scale_information_events.append({
                        "vo_timestamp": vo_timestamp,
                        "imu_timestamp": float(timestamp),
                        "raw_position_norm": float(np.linalg.norm(raw)),
                        "information_log_scale": float(information[SCALE, SCALE]),
                    })
                visual_nis.append(nis)
                offset = float(timestamp - vo_timestamp)
                event = {
                    "vo_timestamp": vo_timestamp,
                    "source_vo_timestamp": float(vo_original_time[current_vo_index]),
                    "imu_timestamp": float(timestamp),
                    "time_offset": offset,
                    "vo_index": current_vo_index,
                    "imu_index": index,
                    "NIS": float(nis), "accepted": bool(accepted),
                    "sync_position_bound": float(np.linalg.norm(state.v) * abs(offset)),
                    "sync_lever_bound": float(
                        np.linalg.norm(prepared["gyro"][index] - state.bg)
                        * abs(offset) * np.linalg.norm(config.t_BC)
                    ),
                    **info,
                }
                visual_events.append(event)
                if info["scale_clamped"]:
                    clamp_events.append({
                        "vo_timestamp": vo_timestamp, "imu_timestamp": float(timestamp),
                        "log_scale": float(state.log_scale),
                    })

            if (
                config.use_vo_orientation_updates
                and current_vo_index % config.vo_orientation_stride == 0
            ):
                visual_orientation_started = time.perf_counter()
                is_anchor = False
                if segmented_orientation:
                    segment = int(np.floor(
                        (vo_timestamp - vo_time[0]) / config.vo_orientation_segment_s + 1e-12
                    ))
                    if segment != orientation_segment:
                        # Переопора не является новым измерением: состояние и P не корректируются.
                        orientation_segment = segment
                        anchor_filter_rotation = state.R.copy()
                        anchor_visual_rotation = vo_absolute_rotation[current_vo_index].copy()
                        anchor_covariance = covariance[THETA, THETA].copy()
                        orientation_anchor_events.append({
                            "segment": segment, "vo_timestamp": vo_timestamp,
                            "source_vo_timestamp": float(vo_original_time[current_vo_index]),
                            "imu_timestamp": float(timestamp), "imu_index": index,
                            "visual_rotation_index": current_vo_index,
                            "filter_rotation": anchor_filter_rotation,
                            "visual_rotation": anchor_visual_rotation,
                            "orientation_covariance_diagonal": np.diag(anchor_covariance).copy(),
                        })
                        counts["vo_orientation_anchor"] += 1
                        is_anchor = True

                if not is_anchor:
                    if segmented_orientation:
                        relative_to_anchor = (
                            vo_absolute_rotation[current_vo_index] @ anchor_visual_rotation.T
                        )
                        measured_rotation = (
                            anchor_filter_rotation @ config.R_WV
                            @ relative_to_anchor @ config.R_WV.T
                        )
                    else:
                        measured_rotation = vo_relative_rotation[current_vo_index]

                    if method == "ESKF":
                        state, covariance, nis, accepted, info = ekf_visual_orientation_update(
                            state, covariance, measured_rotation, config, vertical_axis,
                            additional_covariance=anchor_covariance,
                        )
                    else:
                        state, covariance, nis, accepted, info = ukf_visual_orientation_update(
                            state, covariance, measured_rotation, config, transform, timestamp,
                            vertical_axis, additional_covariance=anchor_covariance,
                        )
                    counts["vo_orientation_accepted" if accepted else "vo_orientation_rejected"] += 1
                    visual_orientation_nis.append(nis)
                    offset = float(timestamp - vo_timestamp)
                    visual_orientation_events.append({
                        "vo_timestamp": vo_timestamp,
                        "source_vo_timestamp": float(vo_original_time[current_vo_index]),
                        "imu_timestamp": float(timestamp),
                        "time_offset": offset,
                        "vo_index": current_vo_index,
                        "imu_index": index,
                        "segment": orientation_segment,
                        "NIS": float(nis), "accepted": bool(accepted),
                        "sync_position_bound": float(np.linalg.norm(state.v) * abs(offset)),
                        "sync_lever_bound": float(
                            np.linalg.norm(prepared["gyro"][index] - state.bg)
                            * abs(offset) * np.linalg.norm(config.t_BC)
                        ),
                        **info,
                    })
                visual_orientation_elapsed += time.perf_counter() - visual_orientation_started

            if config.use_vo_increment_updates and current_vo_index > 0:
                increment_index = current_vo_index - 1
                offset = float(timestamp - vo_timestamp)
                event_base = {
                    "vo_start_timestamp": float(increments["start_time"][increment_index]),
                    "vo_timestamp": vo_timestamp,
                    "source_vo_timestamp": float(vo_original_time[current_vo_index]),
                    "imu_timestamp": float(timestamp),
                    "time_offset": offset,
                    "vo_index": current_vo_index,
                    "imu_index": index,
                    "dt": float(increments["dt"][increment_index]),
                }

                # Приращение положения → средняя линейная скорость и масштаб.
                increment_started = time.perf_counter()
                visual_velocity = increments["translation"][increment_index]
                if method == "ESKF":
                    state, covariance, nis, accepted, info = ekf_translation_increment_update(
                        state, covariance, visual_velocity, config
                    )
                else:
                    state, covariance, nis, accepted, info = ukf_translation_increment_update(
                        state, covariance, visual_velocity, config, transform, timestamp
                    )
                counts[
                    "vo_increment_translation_accepted" if accepted
                    else "vo_increment_translation_rejected"
                ] += 1
                translation_increment_nis.append(nis)
                if accepted:
                    last_accepted_vo_timestamp = vo_timestamp
                increment_events.append({
                    **event_base, "kind": "translation", "NIS": float(nis),
                    "accepted": bool(accepted), **info,
                })
                increment_elapsed += time.perf_counter() - increment_started

                if config.use_vo_rotation_increment_updates:
                    # Дополнительный канал ΔR используется только при явном включении.
                    increment_started = time.perf_counter()
                    visual_gyro = increments["rotation"][increment_index]
                    imu_gyro = increments["gyro"][increment_index]
                    if method == "ESKF":
                        state, covariance, nis, accepted, info = ekf_rotation_increment_update(
                            state, covariance, visual_gyro, imu_gyro, config
                        )
                    else:
                        state, covariance, nis, accepted, info = ukf_rotation_increment_update(
                            state, covariance, visual_gyro, imu_gyro, config, transform, timestamp
                        )
                    counts[
                        "vo_increment_rotation_accepted" if accepted
                        else "vo_increment_rotation_rejected"
                    ] += 1
                    rotation_increment_nis.append(nis)
                    increment_events.append({
                        **event_base, "kind": "rotation", "NIS": float(nis),
                        "accepted": bool(accepted), "gyro_mean": imu_gyro, **info,
                    })
                    increment_elapsed += time.perf_counter() - increment_started

            last_candidate_timestamp = vo_timestamp
        output["visual_s"][index] = time.perf_counter() - visual_started
        output["visual_orientation_s"][index] = visual_orientation_elapsed
        output["increment_s"][index] = increment_elapsed

        output["p"][index] = state.p
        output["v"][index] = state.v
        output["q"][index] = rotation_to_quat(state.R)
        output["bg"][index] = state.bg
        output["ba"][index] = state.ba
        output["log_scale"][index] = state.log_scale
        output["scale"][index] = scale_from_state(state)
        output["vo_age"][index] = (
            timestamp - last_accepted_vo_timestamp
            if last_accepted_vo_timestamp is not None else np.nan
        )
        diagonal = np.diag(covariance)
        output["position_std"][index] = np.sqrt(np.maximum(diagonal[P], 0))
        output["velocity_std"][index] = np.sqrt(np.maximum(diagonal[V], 0))
        output["orientation_std"][index] = np.sqrt(np.maximum(diagonal[THETA], 0))
        output["bg_std"][index] = np.sqrt(np.maximum(diagonal[BG], 0))
        output["ba_std"][index] = np.sqrt(np.maximum(diagonal[BA], 0))
        output["log_scale_std"][index] = np.sqrt(max(diagonal[SCALE], 0))
        output["position_covariance"][index] = covariance[P, P]
        health = covariance_health(covariance)
        output["covariance_min_eig"][index] = health["min_eigenvalue"]
        output["covariance_negative_eigs"][index] = health["negative_eigenvalues"]
        if not np.isfinite(state.p).all() or not np.isfinite(covariance).all():
            raise FloatingPointError(f"{method}: расходимость на отсчёте {index}")
        output["step_s"][index] = time.perf_counter() - step_started

    counts["vo_outside_after"] = int(np.sum(vo_time > times[-1])) if len(vo_time) else 0

    accepted_events = [event for event in visual_events if event["accepted"]]
    dropout_events = []
    for start, end in config.dropout_intervals:
        absolute_start = float(times[0] + start)
        absolute_end = float(times[0] + end)
        candidates = vo_time[
            (vo_time >= absolute_start - 1e-9) & (vo_time <= absolute_end + 1e-9)
        ]
        before = [event["vo_timestamp"] for event in accepted_events if event["vo_timestamp"] < absolute_start]
        after = [event for event in accepted_events if event["vo_timestamp"] > absolute_end]
        first_update = next(
            (event for event in visual_events if event["vo_timestamp"] > absolute_end), None
        )
        dropout_events.append({
            "start_relative_s": float(start),
            "end_relative_s": float(end),
            "start_timestamp": absolute_start,
            "end_timestamp": absolute_end,
            "candidates": int(len(candidates)),
            "last_accepted_before": max(before) if before else None,
            "first_accepted_after": after[0]["vo_timestamp"] if after else None,
            "first_nis_after": after[0]["NIS"] if after else None,
            "first_accepted_flag_after": after[0]["accepted"] if after else None,
            "first_update_after": first_update,
        })

    source_gaps = [
        {
            "start_vo_timestamp": float(vo_time[index - 1]),
            "end_vo_timestamp": float(vo_time[index]),
            "duration_s": float(vo_time[index] - vo_time[index - 1]),
        }
        for index in range(1, len(vo_time))
        if vo_time[index] - vo_time[index - 1] > config.vo_gap_threshold_s
    ]
    total_cpu = time.perf_counter() - cpu_started
    output["orientation_nis"] = np.asarray(orientation_nis)
    output["vo_nis"] = np.asarray(visual_nis)
    output["vo_orientation_nis"] = np.asarray(visual_orientation_nis)
    output["orientation_nis_timestamp"] = np.array([event["timestamp"] for event in orientation_events])
    output["vo_nis_timestamp"] = np.array([event["imu_timestamp"] for event in visual_events])
    output["vo_orientation_nis_timestamp"] = np.array([
        event["imu_timestamp"] for event in visual_orientation_events
    ])
    output["orientation_nis_accepted"] = np.array([event["accepted"] for event in orientation_events], dtype=bool)
    output["vo_nis_accepted"] = np.array([event["accepted"] for event in visual_events], dtype=bool)
    output["vo_orientation_nis_accepted"] = np.array([
        event["accepted"] for event in visual_orientation_events
    ], dtype=bool)
    output["orientation_events"] = orientation_events
    output["visual_events"] = visual_events
    output["visual_orientation_events"] = visual_orientation_events
    output["orientation_anchor_events"] = orientation_anchor_events
    output["increment_events"] = increment_events
    output["constant_speed_events"] = constant_speed_events
    output["constant_speed_nis"] = np.asarray(constant_speed_nis)
    output["constant_speed_nis_timestamp"] = np.array([
        event["timestamp"] for event in constant_speed_events
    ])
    output["constant_speed_nis_accepted"] = np.array([
        event["accepted"] for event in constant_speed_events
    ], dtype=bool)
    output["vo_increment_translation_nis"] = np.asarray(translation_increment_nis)
    output["vo_increment_rotation_nis"] = np.asarray(rotation_increment_nis)
    output["vo_increment_translation_nis_timestamp"] = np.array([
        event["imu_timestamp"] for event in increment_events if event["kind"] == "translation"
    ])
    output["vo_increment_rotation_nis_timestamp"] = np.array([
        event["imu_timestamp"] for event in increment_events if event["kind"] == "rotation"
    ])
    output["vo_increment_translation_nis_accepted"] = np.array([
        event["accepted"] for event in increment_events if event["kind"] == "translation"
    ], dtype=bool)
    output["vo_increment_rotation_nis_accepted"] = np.array([
        event["accepted"] for event in increment_events if event["kind"] == "rotation"
    ], dtype=bool)
    output["diagnostics"] = {
        "method": method,
        "scenario": config.scenario,
        "imu_samples": len(times),
        "initialization": initialization,
        "counts": counts,
        "final_scale": float(output["scale"][-1, 0]),
        "final_log_scale": float(output["log_scale"][-1, 0]),
        "final_accel_bias": output["ba"][-1].tolist(),
        "final_gyro_bias": output["bg"][-1].tolist(),
        "scale_clamp_events": clamp_events,
        "time_events": time_events,
        "dropout_events": dropout_events,
        "source_vo_gaps": source_gaps,
        "ukf_regularization_events": transform.events if transform else [],
        "covariance_min_eigenvalue": float(output["covariance_min_eig"][-1, 0]),
        "covariance_negative_eigenvalues": int(output["covariance_negative_eigs"][-1, 0]),
        "scale_information": {
            "matrix": information_matrix,
            "events": scale_information_events,
            "conditional": conditional_scale_information(information_matrix)[0],
            "rank": conditional_scale_information(information_matrix)[1],
            "condition": conditional_scale_information(information_matrix)[2],
            "accepted_updates": len(scale_information_events),
            "small_information": bool(
                conditional_scale_information(information_matrix)[0] < 1e-6
            ) if scale_information_events else True,
        },
        "cpu_total_s": float(total_cpu),
        "sequence_duration_s": float(times[-1] - times[0]),
        "real_time_factor_sequence_over_cpu": float((times[-1] - times[0]) / total_cpu),
        "config": config,
    }
    return output


def save_filter_csv(result, path):
    """Сохраняет состояние и логарифм масштаба без ресемплинга."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "timestamp tx ty tz qx qy qz qw vx vy vz bgx bgy bgz bax bay baz "
        "log_scale scale position_std_x position_std_y position_std_z log_scale_std"
    )
    rows = np.column_stack((
        result["timestamp"], result["p"], result["q"], result["v"],
        result["bg"], result["ba"], result["log_scale"], result["scale"],
        result["position_std"], result["log_scale_std"],
    ))
    np.savetxt(path, rows, header=header, comments="", fmt="%.17g")


def interpolate_samples(times, values, query):
    return np.column_stack([
        np.interp(query, times, values[:, column]) for column in range(values.shape[1])
    ])
