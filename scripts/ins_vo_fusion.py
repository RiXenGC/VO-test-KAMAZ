"""Слабосвязанное комплексирование БИНС и монокулярной визуальной одометрии.

Система координат фильтра: локальная система первого положения БИНС.
ГНСС в этот модуль не передаётся: он используется только во внешней оценке.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


# -----//----- 0. Офлайн-предобработка БИНС -----//-----
def fir_lowpass_kernel(sample_rate, cutoff=10.0, taps=101):
    """Строит FIR с окном Хэмминга; нечётная длина даёт целую групповую задержку."""
    if sample_rate <= 2 * cutoff:
        raise ValueError("Частота Найквиста должна быть выше cutoff")
    if taps < 3 or taps % 2 == 0:
        raise ValueError("Число коэффициентов FIR должно быть нечётным и не меньше 3")
    n = np.arange(taps) - (taps - 1) / 2
    normalized_cutoff = cutoff / sample_rate
    ideal = 2 * normalized_cutoff * np.sinc(2 * normalized_cutoff * n)
    kernel = ideal * np.hamming(taps)
    return kernel / kernel.sum()


def lowpass_uniform(values, sample_rate, cutoff=10.0, taps=101):
    """Фильтрует равномерно дискретные каналы без фазового сдвига (офлайн)."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    kernel = fir_lowpass_kernel(sample_rate, cutoff, taps)
    padding = taps // 2
    padded = np.pad(values, ((padding, padding), (0, 0)), mode="reflect")
    return np.column_stack(
        [
            np.convolve(padded[:, channel], kernel, mode="valid")
            for channel in range(values.shape[1])
        ]
    )


def filter_imu_signals(imu, cutoff=10.0, taps=101, target_rate=400.0):
    """Фильтрует gyro/accel на равномерной сетке и возвращает копию структуры IMU."""
    timestamps = imu["timestamp"]
    relative_time = timestamps - timestamps[0]
    uniform_time = np.arange(0, relative_time[-1], 1.0 / target_rate)
    gyro_names = [f"angular_velocity_{axis}" for axis in "xyz"]
    accel_names = [f"linear_acceleration_{axis}" for axis in "xyz"]
    raw = np.column_stack([imu[name] for name in gyro_names + accel_names])
    uniform = np.column_stack(
        [
            np.interp(uniform_time, relative_time, raw[:, channel])
            for channel in range(raw.shape[1])
        ]
    )
    filtered_uniform = lowpass_uniform(uniform, target_rate, cutoff, taps)
    filtered = np.column_stack(
        [
            np.interp(relative_time, uniform_time, filtered_uniform[:, channel])
            for channel in range(raw.shape[1])
        ]
    )
    result = imu.copy()
    for index, name in enumerate(gyro_names + accel_names):
        result[name] = filtered[:, index]
    return result


def save_numeric_csv(data, path):
    """Сохраняет числовые поля structured array без изменения исходного IMU CSV."""
    names = [
        name for name in data.dtype.names if np.issubdtype(data.dtype[name], np.number)
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        np.column_stack([data[name] for name in names]),
        delimiter=",",
        header=",".join(names),
        comments="",
        fmt="%.12g",
    )


# -----//----- 1. Повороты и кватернионы (порядок xyzw) -----//-----
def normalize_quaternion(q):
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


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
    """Логарифм поворота: матрица → вектор вращения."""
    rotation = np.asarray(rotation)
    cosine = np.clip((np.trace(rotation, axis1=-2, axis2=-1) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cosine)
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
    scale_value: float
    scale_is_log: bool = True

    def copy(self):
        return State(
            self.p.copy(),
            self.v.copy(),
            self.R.copy(),
            self.bg.copy(),
            self.ba.copy(),
            float(self.scale_value),
            self.scale_is_log,
        )


@dataclass
class FilterConfig:
    gyro_noise: float = 0.04  # рад/с, спектральный эквивалент для дискретной модели
    accel_noise: float = 0.8  # м/с²; в датасете сильная вибрация самосвала
    gyro_bias_walk: float = 2e-4  # рад/с за sqrt(с)
    accel_bias_walk: float = 5e-3  # м/с² за sqrt(с)
    scale_walk: float = 1e-4  # логарифм масштаба за sqrt(с)
    orientation_std: float = 0.04  # рад; ковариация в ROS не задана, это допущение
    orientation_stride: int = 10  # коррекция ориентации с частотой около 40 Гц
    vo_position_std: float = 0.20  # м, минимальная погрешность позиции VO
    vo_relative_std: float = 0.03  # дополнительные 3% пройденного VO пути
    nis_gate: float = 30.0  # отсев грубых выбросов VO, 3 степени свободы
    orientation_nis_gate: float = (
        1e4  # не блокируем восстановление после ошибочного прогноза VO
    )
    initial_position_std: float = 1.0
    initial_velocity_std: float = 10.0  # самосвал уже движется в начале записи
    initial_orientation_std: float = 0.05
    initial_gyro_bias_std: float = 0.03
    initial_accel_bias_std: float = 1.0
    initial_scale_std: float = 2.0  # широкий диапазон, начальное s=1 не навязано жёстко
    mount_roll_deg: float = 0.0  # крен датчика относительно кузова вокруг x (вперёд)
    mount_pitch_deg: float = 0.0  # наклон датчика относительно кузова вокруг y (вбок)
    scale_parameterization: str = "log"  # log для EKF; linear для UKF
    ukf_alpha: float = 1.0
    ukf_beta: float = 2.0
    ukf_kappa: float = 0.0


ERROR_SIZE = 16
P = slice(0, 3)
V = slice(3, 6)
THETA = slice(6, 9)
BG = slice(9, 12)
BA = slice(12, 15)
SCALE = 15


def mount_rotation(config):
    """Возвращает R_d sensor→vehicle с креном вокруг x и наклоном вокруг y."""
    return rotation_exp([np.radians(config.mount_roll_deg), 0.0, 0.0]) @ rotation_exp(
        [0.0, np.radians(config.mount_pitch_deg), 0.0]
    )


def initial_alignment_diagnostics(imu, config):
    """Сравнивает ожидаемую и измеренную удельную силу в начале движения."""
    mount = mount_rotation(config)
    q0 = normalize_quaternion(
        np.array([imu["orientation_" + axis][0] for axis in "xyzw"])
    )
    rotation0 = quat_to_rotation(q0)
    gravity = mount.T @ rotation0 @ np.array([0.0, 0.0, -9.80665])
    accel = (
        np.column_stack([imu[f"linear_acceleration_{axis}"] for axis in "xyz"])
        @ mount.T
    )
    count = min(400, len(accel))
    measured = accel[:count].mean(axis=0)
    expected = -gravity
    return {
        "mount": mount,
        "gravity_vehicle": gravity,
        "expected_specific_force": expected,
        "measured_specific_force": measured,
        "initial_accel_residual": measured - expected,
    }


def initial_covariance(config):
    std = np.r_[
        np.full(3, config.initial_position_std),
        np.full(3, config.initial_velocity_std),
        np.full(3, config.initial_orientation_std),
        np.full(3, config.initial_gyro_bias_std),
        np.full(3, config.initial_accel_bias_std),
        config.initial_scale_std,
    ]
    return np.diag(std**2)


def predict_state(state, gyro, accel, dt, gravity):
    """Номинальное инерциальное движение: p, v, R по измерениям IMU."""
    omega = gyro - state.bg
    specific_force = accel - state.ba
    acceleration = state.R @ specific_force + gravity
    result = state.copy()
    result.p = state.p + state.v * dt + 0.5 * acceleration * dt**2
    result.v = state.v + acceleration * dt
    result.R = state.R @ rotation_exp(omega * dt)
    return result


def apply_error(state, error):
    """Вносит поправку; ориентация обновляется на SO(3), а не сложением кватернионов."""
    result = state.copy()
    result.p += error[P]
    result.v += error[V]
    result.R = result.R @ rotation_exp(error[THETA])
    result.bg += error[BG]
    result.ba += error[BA]
    result.scale_value += error[SCALE]
    if not np.isfinite(result.scale_value):
        raise FloatingPointError("Масштаб стал нечисленным")
    if result.scale_is_log:
        result.scale_value = float(np.clip(result.scale_value, -8.0, 8.0))
    else:
        result.scale_value = float(np.clip(result.scale_value, 1e-6, 1e6))
    return result


def scale_from_state(state):
    """Возвращает положительный масштаб независимо от параметризации."""
    return np.exp(state.scale_value) if state.scale_is_log else state.scale_value


def error_between(reference, state):
    """Ошибка state относительно reference в локальных координатах ориентации."""
    return np.r_[
        state.p - reference.p,
        state.v - reference.v,
        rotation_log(reference.R.T @ state.R),
        state.bg - reference.bg,
        state.ba - reference.ba,
        state.scale_value - reference.scale_value,
    ]


def safe_covariance(matrix):
    """Убирает численную асимметрию; симметризация не заменяет контроль NIS."""
    matrix = (matrix + matrix.T) / 2
    if not np.isfinite(matrix).all():
        raise FloatingPointError("Ковариация содержит NaN/Inf")
    return matrix


def kalman_update(state, covariance, innovation, H, R, gate=30.0):
    """EKF-коррекция с Joseph-формой ковариации и контролем NIS."""
    S = H @ covariance @ H.T + R
    nis = float(innovation @ np.linalg.solve(S, innovation))
    if not np.isfinite(nis):
        raise FloatingPointError("NIS содержит NaN/Inf")
    if nis > gate:
        return state, covariance, nis, False
    K = np.linalg.solve(S, (covariance @ H.T).T).T
    corrected = apply_error(state, K @ innovation)
    I = np.eye(ERROR_SIZE)
    covariance = (I - K @ H) @ covariance @ (I - K @ H).T + K @ R @ K.T
    return corrected, safe_covariance(covariance), nis, True


# -----//----- 3. EKF: прогноз и два типа измерений -----//-----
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

    Q = np.zeros((ERROR_SIZE, ERROR_SIZE))
    Q[V, V] = np.eye(3) * config.accel_noise**2 * dt
    Q[THETA, THETA] = np.eye(3) * config.gyro_noise**2 * dt
    Q[BG, BG] = np.eye(3) * config.gyro_bias_walk**2 * dt
    Q[BA, BA] = np.eye(3) * config.accel_bias_walk**2 * dt
    Q[SCALE, SCALE] = config.scale_walk**2 * dt
    Q[P, P] = np.eye(3) * config.accel_noise**2 * dt**3 / 3
    covariance = F @ covariance @ F.T + Q
    return predicted, safe_covariance(covariance)


def orientation_residual(state, measured_rotation):
    return rotation_log(state.R.T @ measured_rotation)


def ekf_orientation_update(state, covariance, measured_rotation, config):
    innovation = orientation_residual(state, measured_rotation)
    H = np.zeros((3, ERROR_SIZE))
    H[:, THETA] = np.eye(3)
    R = np.eye(3) * config.orientation_std**2
    return kalman_update(
        state, covariance, innovation, H, R, config.orientation_nis_gate
    )


def vo_noise(state, config):
    distance = np.linalg.norm(state.p)
    variance = (config.vo_position_std + config.vo_relative_std * distance) ** 2
    return np.eye(3) * variance


def ekf_scaled_position_update(state, covariance, raw_vo_position, config):
    """Псевдоизмерение h=p_filter−s·p_vo=0 поправляет позицию и масштаб."""
    scale = scale_from_state(state)
    innovation = scale * raw_vo_position - state.p
    H = np.zeros((3, ERROR_SIZE))
    H[:, P] = np.eye(3)
    H[:, SCALE] = -scale * raw_vo_position if state.scale_is_log else -raw_vo_position
    R = vo_noise(state, config)
    return kalman_update(state, covariance, innovation, H, R, config.nis_gate)


# -----//----- 4. UKF: сигма-точки без якобианов -----//-----
class UnscentedTransform:
    def __init__(self, config):
        n = ERROR_SIZE
        self.n = n
        self.lambda_ = config.ukf_alpha**2 * (n + config.ukf_kappa) - n
        self.gamma = np.sqrt(n + self.lambda_)
        self.weights_mean = np.full(2 * n + 1, 1 / (2 * (n + self.lambda_)))
        self.weights_cov = self.weights_mean.copy()
        self.weights_mean[0] = self.lambda_ / (n + self.lambda_)
        self.weights_cov[0] = self.weights_mean[0] + (
            1 - config.ukf_alpha**2 + config.ukf_beta
        )

    def points(self, covariance):
        jitter = 0.0
        for _ in range(6):
            try:
                root = np.linalg.cholesky(covariance + np.eye(self.n) * jitter)
                break
            except np.linalg.LinAlgError:
                jitter = 1e-12 if jitter == 0 else jitter * 10
        else:
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            root = eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 1e-12)))
        offsets = np.concatenate(
            (np.zeros((1, self.n)), self.gamma * root.T, -self.gamma * root.T), axis=0
        )
        return offsets


def ukf_predict(state, covariance, gyro, accel, dt, gravity, config, transform):
    nominal = predict_state(state, gyro, accel, dt, gravity)
    errors = transform.points(covariance)
    sigma_states = [
        predict_state(apply_error(state, error), gyro, accel, dt, gravity)
        for error in errors
    ]
    propagated_errors = np.array(
        [error_between(nominal, sigma) for sigma in sigma_states]
    )
    mean_error = np.sum(transform.weights_mean[:, None] * propagated_errors, axis=0)
    nominal = apply_error(nominal, mean_error)
    propagated_errors = np.array(
        [error_between(nominal, sigma) for sigma in sigma_states]
    )
    covariance = np.einsum(
        "i,ij,ik->jk", transform.weights_cov, propagated_errors, propagated_errors
    )

    Q = np.zeros((ERROR_SIZE, ERROR_SIZE))
    Q[V, V] = np.eye(3) * config.accel_noise**2 * dt
    Q[THETA, THETA] = np.eye(3) * config.gyro_noise**2 * dt
    Q[BG, BG] = np.eye(3) * config.gyro_bias_walk**2 * dt
    Q[BA, BA] = np.eye(3) * config.accel_bias_walk**2 * dt
    Q[SCALE, SCALE] = config.scale_walk**2 * dt
    Q[P, P] = np.eye(3) * config.accel_noise**2 * dt**3 / 3
    return nominal, safe_covariance(covariance + Q)


def ukf_measurement_update(
    state,
    covariance,
    predicted_measurements,
    measurement,
    measurement_covariance,
    transform,
    gate=30.0,
):
    """Общая UKF-коррекция по уже вычисленным нелинейным измерениям сигма-точек."""
    errors = transform.points(covariance)
    mean_z = np.sum(transform.weights_mean[:, None] * predicted_measurements, axis=0)
    dz = predicted_measurements - mean_z
    S = np.einsum("i,ij,ik->jk", transform.weights_cov, dz, dz) + measurement_covariance
    cross = np.einsum("i,ij,ik->jk", transform.weights_cov, errors, dz)
    innovation = measurement - mean_z
    nis = float(innovation @ np.linalg.solve(S, innovation))
    if not np.isfinite(nis):
        raise FloatingPointError("NIS UKF содержит NaN/Inf")
    if nis > gate:
        return state, covariance, nis, False
    K = np.linalg.solve(S, cross.T).T
    corrected = apply_error(state, K @ innovation)
    covariance = covariance - K @ S @ K.T
    return corrected, safe_covariance(covariance), nis, True


def ukf_orientation_update(state, covariance, measured_rotation, config, transform):
    errors = transform.points(covariance)
    rotations = np.array([state.R @ rotation_exp(error[THETA]) for error in errors])
    predicted = np.array([rotation_log(state.R.T @ rotation) for rotation in rotations])
    measurement = rotation_log(state.R.T @ measured_rotation)
    R = np.eye(3) * config.orientation_std**2
    return ukf_measurement_update(
        state,
        covariance,
        predicted,
        measurement,
        R,
        transform,
        config.orientation_nis_gate,
    )


def ukf_scaled_position_update(state, covariance, raw_vo_position, config, transform):
    errors = transform.points(covariance)
    scaled_positions = np.array(
        [
            scale_from_state(apply_error(state, error)) * raw_vo_position
            for error in errors
        ]
    )
    # h=p_filter−s·p_vo, измерение псевдовеличины равно нулю.
    predicted = np.array(
        [(state.p + error[P]) - value for value, error in zip(scaled_positions, errors)]
    )
    measurement = np.zeros(3)
    return ukf_measurement_update(
        state,
        covariance,
        predicted,
        measurement,
        vo_noise(state, config),
        transform,
        config.nis_gate,
    )


# -----//----- 5. Последовательный запуск по исходным меткам IMU -----//-----
def run_filter(imu, vo, config=None, method="EKF"):
    """Прогоняет EKF/UKF; vo содержит TUM-строки, ГНСС сюда не поступает."""
    if config is None:
        config = FilterConfig()
    if method not in ("EKF", "UKF"):
        raise ValueError("method должен быть EKF или UKF")
    transform = UnscentedTransform(config) if method == "UKF" else None
    times = imu["timestamp"]
    mount = mount_rotation(config)

    # Переводим измерения и начальную мировую систему из датчика в кузов.
    gyro = (
        np.column_stack([imu[f"angular_velocity_{axis}"] for axis in "xyz"]) @ mount.T
    )
    accel = (
        np.column_stack([imu[f"linear_acceleration_{axis}"] for axis in "xyz"])
        @ mount.T
    )
    q = np.column_stack([imu[f"orientation_{axis}"] for axis in "xyzw"])
    q = normalize_quaternion(q)
    rotations = quat_to_rotation(q)
    relative_rotations = mount.T @ (rotations[0] @ rotations.transpose(0, 2, 1)) @ mount
    gravity = mount.T @ rotations[0] @ np.array([0.0, 0.0, -9.80665])

    scale_is_log = config.scale_parameterization == "log"
    if config.scale_parameterization not in ("log", "linear"):
        raise ValueError("scale_parameterization должен быть log или linear")
    initial_scale = 0.0 if scale_is_log else 1.0
    state = State(
        np.zeros(3),
        np.zeros(3),
        np.eye(3),
        np.zeros(3),
        np.zeros(3),
        initial_scale,
        scale_is_log,
    )
    covariance = initial_covariance(config)
    count = len(times)
    output = {
        name: np.empty((count, size))
        for name, size in {
            "p": 3,
            "v": 3,
            "q": 4,
            "bg": 3,
            "ba": 3,
            "scale": 1,
            "position_std": 3,
            "velocity_std": 3,
            "scale_std": 1,
        }.items()
    }
    output["timestamp"] = times.copy()
    vo_index = 0
    orientation_updates = vo_updates = 0
    orientation_rejected = vo_rejected = 0
    orientation_nis, vo_nis = [], []
    orientation_accepted_history, vo_accepted_history = [], []
    vo_update_times = []

    for index in range(count):
        if index > 0:
            dt = times[index] - times[index - 1]
            if method == "EKF":
                state, covariance = ekf_predict(
                    state,
                    covariance,
                    gyro[index - 1],
                    accel[index - 1],
                    dt,
                    gravity,
                    config,
                )
            else:
                state, covariance = ukf_predict(
                    state,
                    covariance,
                    gyro[index - 1],
                    accel[index - 1],
                    dt,
                    gravity,
                    config,
                    transform,
                )

        if index % config.orientation_stride == 0:
            if method == "EKF":
                state, covariance, nis, accepted = ekf_orientation_update(
                    state, covariance, relative_rotations[index], config
                )
            else:
                state, covariance, nis, accepted = ukf_orientation_update(
                    state, covariance, relative_rotations[index], config, transform
                )
            orientation_updates += int(accepted)
            orientation_rejected += int(not accepted)
            orientation_nis.append(nis)
            orientation_accepted_history.append(accepted)

        while vo_index < len(vo) and vo[vo_index, 0] <= times[index]:
            raw_position = mount @ vo[vo_index, 1:4]
            if method == "EKF":
                state, covariance, nis, accepted = ekf_scaled_position_update(
                    state, covariance, raw_position, config
                )
            else:
                state, covariance, nis, accepted = ukf_scaled_position_update(
                    state, covariance, raw_position, config, transform
                )
            vo_updates += int(accepted)
            vo_rejected += int(not accepted)
            vo_nis.append(nis)
            vo_accepted_history.append(accepted)
            vo_update_times.append(times[index])
            vo_index += 1

        output["p"][index] = state.p
        output["v"][index] = state.v
        output["q"][index] = rotation_to_quat(state.R)
        output["bg"][index] = state.bg
        output["ba"][index] = state.ba
        output["scale"][index] = scale_from_state(state)
        output["position_std"][index] = np.sqrt(np.maximum(np.diag(covariance)[P], 0))
        output["velocity_std"][index] = np.sqrt(np.maximum(np.diag(covariance)[V], 0))
        output["scale_std"][index] = np.sqrt(max(covariance[SCALE, SCALE], 0))
        if not np.isfinite(state.p).all() or not np.isfinite(covariance).all():
            raise FloatingPointError(f"{method}: расходимость на отсчёте {index}")

    output["orientation_nis"] = np.asarray(orientation_nis)
    output["orientation_nis_timestamp"] = times[:: config.orientation_stride].copy()
    output["orientation_nis_accepted"] = np.asarray(
        orientation_accepted_history, dtype=bool
    )
    output["vo_nis"] = np.asarray(vo_nis)
    output["vo_nis_timestamp"] = np.asarray(vo_update_times)
    output["vo_nis_accepted"] = np.asarray(vo_accepted_history, dtype=bool)
    output["diagnostics"] = {
        "method": method,
        "imu_samples": count,
        "orientation_updates": orientation_updates,
        "orientation_rejected": orientation_rejected,
        "vo_updates": vo_updates,
        "vo_rejected": vo_rejected,
        "orientation_nis_median": float(np.median(orientation_nis)),
        "vo_nis_median": float(np.median(vo_nis)),
        "final_scale": float(output["scale"][-1, 0]),
        "mount_roll_deg": config.mount_roll_deg,
        "mount_pitch_deg": config.mount_pitch_deg,
        "scale_parameterization": config.scale_parameterization,
        "final_accel_bias": output["ba"][-1].tolist(),
    }
    return output


def save_filter_csv(result, path):
    """Сохраняет оценки на исходной частоте IMU без ресемплинга."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "timestamp tx ty tz qx qy qz qw vx vy vz bgx bgy bgz bax bay baz scale"
    rows = np.column_stack(
        (
            result["timestamp"],
            result["p"],
            result["q"],
            result["v"],
            result["bg"],
            result["ba"],
            result["scale"],
        )
    )
    np.savetxt(path, rows, header=header, comments="", fmt="%.12g")


# -----//----- 6. Независимая проверка по ГНСС (только после фильтра) -----//-----
def interpolate_samples(times, values, query):
    return np.column_stack(
        [
            np.interp(query, times, values[:, column])
            for column in range(values.shape[1])
        ]
    )


def evaluate_against_gnss(result, gnss):
    """ATE/RPE после SE(3)-выравнивания yaw+translation, без масштабирования."""
    gt_times = gnss["timestamp"]
    mask = (gt_times >= result["timestamp"][0]) & (gt_times <= result["timestamp"][-1])
    gt_times = gt_times[mask]
    gt = np.column_stack([gnss[name][mask] for name in ("east", "north", "up")])
    estimated = interpolate_samples(result["timestamp"], result["p"], gt_times)

    source = estimated[:, :2] - estimated[:, :2].mean(axis=0)
    target = gt[:, :2] - gt[:, :2].mean(axis=0)
    u, _, vt = np.linalg.svd(target.T @ source)
    rotation2 = u @ vt
    if np.linalg.det(rotation2) < 0:
        u[:, -1] *= -1
        rotation2 = u @ vt
    aligned_xy = source @ rotation2.T + gt[:, :2].mean(axis=0)
    aligned = np.column_stack(
        (aligned_xy, estimated[:, 2] + np.mean(gt[:, 2] - estimated[:, 2]))
    )
    errors = aligned - gt
    ate_rmse = float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))
    ate_median = float(np.median(np.linalg.norm(errors, axis=1)))

    step = 10  # ГНСС около 10 Гц: приращение примерно за 1 с.
    estimated_delta = aligned[step:] - aligned[:-step]
    gt_delta = gt[step:] - gt[:-step]
    rpe = np.linalg.norm(estimated_delta - gt_delta, axis=1)
    return (
        {
            "count": int(len(gt_times)),
            "ATE_RMSE_m": ate_rmse,
            "ATE_median_m": ate_median,
            "RPE_1s_median_m": float(np.median(rpe)),
            "RPE_1s_RMSE_m": float(np.sqrt(np.mean(rpe**2))),
            "final_error_m": float(np.linalg.norm(errors[-1])),
        },
        gt_times,
        gt,
        aligned,
        errors,
    )


def evaluate_similarity_against_gnss(result, gnss):
    """Оценивает форму после одного Sim(3); это не абсолютная метрическая ATE."""
    mask = (gnss["timestamp"] >= result["timestamp"][0]) & (
        gnss["timestamp"] <= result["timestamp"][-1]
    )
    times = gnss["timestamp"][mask]
    reference = np.column_stack([gnss[name][mask] for name in ("east", "north", "up")])
    estimated = interpolate_samples(result["timestamp"], result["p"], times)

    # Umeyama: один глобальный масштаб, поворот и перенос для всей последовательности.
    source_mean = estimated.mean(axis=0)
    reference_mean = reference.mean(axis=0)
    source_centered = estimated - source_mean
    reference_centered = reference - reference_mean
    u, singular, vt = np.linalg.svd(reference_centered.T @ source_centered / len(times))
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1
    rotation = u @ correction @ vt
    scale = (
        len(times) * np.sum(singular * np.diag(correction)) / np.sum(source_centered**2)
    )
    translation = reference_mean - scale * rotation @ source_mean
    aligned = (scale * rotation @ estimated.T).T + translation
    errors = aligned - reference
    step = 10
    estimated_delta = aligned[step:] - aligned[:-step]
    reference_delta = reference[step:] - reference[:-step]
    rpe = np.linalg.norm(estimated_delta - reference_delta, axis=1)
    return (
        {
            "count": int(len(times)),
            "ATE_RMSE_m": float(np.sqrt(np.mean(np.sum(errors**2, axis=1)))),
            "ATE_median_m": float(np.median(np.linalg.norm(errors, axis=1))),
            "RPE_1s_median_m": float(np.median(rpe)),
            "RPE_1s_RMSE_m": float(np.sqrt(np.mean(rpe**2))),
            "final_error_m": float(np.linalg.norm(errors[-1])),
            "sim3_scale": float(scale),
        },
        times,
        reference,
        aligned,
        errors,
    )
