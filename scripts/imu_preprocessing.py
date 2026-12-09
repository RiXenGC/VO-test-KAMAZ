from pathlib import Path
import numpy as np


def fir_lowpass_kernel(sample_rate, cutoff=7.0, taps=101):

    if taps < 3 or taps % 2 == 0:
        raise ValueError("Число коэффициентов FIR должно быть нечётным и не меньше 3")

    n = np.arange(taps) - (taps - 1) / 2
    normalized_cutoff = cutoff / sample_rate
    ideal = 2 * normalized_cutoff * np.sinc(2 * normalized_cutoff * n)
    kernel = ideal * np.hamming(taps)
    
    return kernel / kernel.sum()


def lowpass_uniform(values, sample_rate, cutoff=7.0, taps=101):
    """Выполняет центрированную фильтрацию равномерно дискретных каналов."""
    values = np.asarray(values, dtype=float)
    
    if values.ndim == 1:
        values = values[:, None]

    kernel = fir_lowpass_kernel(sample_rate, cutoff, taps)
    padding = taps // 2
    padded = np.pad(values, ((padding, padding), (0, 0)), mode="reflect")
    
    return np.column_stack([
        np.convolve(padded[:, channel], kernel, mode="valid")
        for channel in range(values.shape[1])
    ])


def filter_imu_signals(imu, cutoff=7.0, taps=101, target_rate=400.0):
    """Фильтрует гироскоп и акселерометр, не изменяя временные метки."""
    timestamps = imu["timestamp"]
    relative_time = timestamps - timestamps[0]
    uniform_time = np.arange(0, relative_time[-1], 1.0 / target_rate)
    gyro_names = [f"angular_velocity_{axis}" for axis in "xyz"]
    accel_names = [f"linear_acceleration_{axis}" for axis in "xyz"]

    raw = np.column_stack([imu[name] for name in gyro_names + accel_names])
    uniform = np.column_stack([
        np.interp(uniform_time, relative_time, raw[:, channel])
        for channel in range(raw.shape[1])
    ])
    
    filtered_uniform = lowpass_uniform(uniform, target_rate, cutoff, taps)
    
    filtered = np.column_stack([
        np.interp(relative_time, uniform_time, filtered_uniform[:, channel])
        for channel in range(raw.shape[1])
    ])

    result = imu.copy()
    
    for index, name in enumerate(gyro_names + accel_names):
        result[name] = filtered[:, index]
        
    return result


def save_numeric_csv(data, path):
    """Сохраняет числовые поля структурированного массива без исходного CSV."""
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
