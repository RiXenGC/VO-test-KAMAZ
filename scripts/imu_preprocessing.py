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


def plot_imu_diagnostics(raw_imu, filtered_imu, prepared, cutoff, output_dir):
    """Сохраняет сигнал, спектр и монтажное преобразование БИНС."""
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    times = filtered_imu["timestamp"] - filtered_imu["timestamp"][0]
    channel = "linear_acceleration_y"
    sample_rate = 1 / np.median(np.diff(filtered_imu["timestamp"]))

    figure, axes = plt.subplots(2, 1, figsize=(16, 10))
    axes[0].plot(times, raw_imu[channel], linewidth=0.6, label="Исходный сигнал")
    axes[0].plot(times, filtered_imu[channel], linewidth=1.0, label=f"После ФНЧ {cutoff:g} Гц")
    axes[0].set(xlabel="Время, с", ylabel="Ускорение, м/с²", title="Подавление вибрации")
    axes[0].legend()

    for samples, label in [(raw_imu[channel], "Исходный сигнал"), (filtered_imu[channel], "После ФНЧ")]:
        frequencies = np.fft.rfftfreq(len(samples), 1 / sample_rate)
        amplitude = np.abs(np.fft.rfft(samples - samples.mean()))
        axes[1].semilogy(frequencies, amplitude + 1e-12, linewidth=0.8, label=label)
    axes[1].axvline(cutoff, color="black", linestyle="--", label=f"Срез {cutoff:g} Гц")
    axes[1].set(xlabel="Частота, Гц", ylabel="Амплитуда", title="Амплитудный спектр", xlim=(0, 60), ylim=(1e-3, None))
    axes[1].legend()
    axes[0].set_xlim(0, times[-1])
    axes[1].set_xlim(0, 60)
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "imu_preprocessing.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    raw_accel = np.column_stack([raw_imu[f"linear_acceleration_{axis}"] for axis in "xyz"])
    window = min(400, len(times))
    average = np.ones(window) / window
    trend_time = times[window - 1:]
    figure, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
    for index, axis in enumerate(axes):
        axis.plot(
            trend_time,
            np.convolve(raw_accel[:, index], average, mode="valid"),
            label="Датчик, тренд 1 с",
        )
        axis.plot(
            trend_time,
            np.convolve(prepared["accel"][:, index], average, mode="valid"),
            label="Кузов, тренд 1 с",
        )
        axis.axhline(
            -prepared["gravity"][index], color="black", linestyle="--",
            label="Ожидаемая удельная сила",
        )
        axis.set(ylabel=f"Ось {'xyz'[index]}, м/с²", title=f"Канал {'xyz'[index].upper()}")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=13)
    axes[-1].set_xlabel("Время, с")
    for axis in axes:
        axis.set_xlim(0, times[-1])
    figure.tight_layout()
    figure.savefig(output_dir / "mount_alignment.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
