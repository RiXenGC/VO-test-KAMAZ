#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("ORB_ESKF", "ORB_UKF", "DSO_ESKF", "DSO_UKF")
COLORS = {
    "ORB_ESKF": (60, 60, 210),
    "ORB_UKF": (30, 140, 235),
    "DSO_ESKF": (60, 145, 60),
    "DSO_UKF": (190, 100, 30),
}
GNSS_COLOR = (45, 45, 45)


def method_color(method):
    return COLORS[method.removesuffix("_ROTATION_ONLY")]


def arguments():
    parser = argparse.ArgumentParser(
        description="Проезд и четыре слабосвязанные оценки: ORB/DSO с ESKF/UKF"
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Каталог завершённого расчёта")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "video" / "fusion_drive.mp4"
    )
    parser.add_argument("--gif", action="store_true", help="Дополнительно создать GIF с частотой 5 Гц")
    parser.add_argument("--show", action="store_true", help="Показывать кадры во время записи")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--max-frames", type=int, default=None, help="Ограничение для короткой проверки")
    
    return parser.parse_args()


def load_results(run_dir, methods):
    """Читает уже вычисленное выравнивание без повторной подгонки масштаба."""
    datasets = {}
    for method in methods:
        path = run_dir / method / "aligned_gnss1.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Нет результата {method}: {path}")
        with np.load(path) as data:
            times = data["timestamp"].copy()
            reference = data["reference"].copy()
            estimated = data["aligned"].copy()
        if len(times) == 0 or not np.all(np.diff(times) > 0):
            raise ValueError(f"Некорректные временные метки: {path}")
        origin = reference[0].copy()
        datasets[method] = {
            "time": times,
            "reference": reference - origin,
            "estimated": estimated - origin,
        }
    return datasets


def font(size):
    """Выбирает Times New Roman или доступный serif-шрифт с кириллицей."""
    path = font_manager.findfont(
        font_manager.FontProperties(family="Times New Roman", size=size),
        fallback_to_default=True,
    )
    return ImageFont.truetype(path, size=size)


class TrajectoryPlot:
    """Рисует накопленную траекторию в едином масштабе координатных осей."""

    def __init__(self, datasets, size, detailed=False, origin_zoom=False):
        self.width, self.height = size
        self.detailed = detailed
        if origin_zoom:
            self.center = np.zeros(2)
            span = 60.0
        else:
            all_points = np.vstack([
                points
                for data in datasets.values()
                for points in (data["reference"][:, :2], data["estimated"][:, :2])
            ])
            lower = all_points.min(axis=0)
            upper = all_points.max(axis=0)
            self.center = (lower + upper) / 2
            span = max(float(np.max(upper - lower)), 1.0) * 1.12
        self.scale = min((self.width - 70) / span, (self.height - 80) / span)

    def project(self, points):
        pixels = np.empty((len(points), 2), dtype=np.int32)
        pixels[:, 0] = np.rint(
            (points[:, 0] - self.center[0]) * self.scale + self.width / 2
        )
        pixels[:, 1] = np.rint(
            self.height / 2 - (points[:, 1] - self.center[1]) * self.scale
        )
        return pixels

    def render(self, datasets, timestamp, methods, title):
        panel = np.full((self.height, self.width, 3), 255, dtype=np.uint8)
        cv2.rectangle(panel, (0, 0), (self.width - 1, self.height - 1), (190, 190, 190), 1)

        first = datasets[methods[0]]
        reference_count = np.searchsorted(first["time"], timestamp, side="right")
        if reference_count:
            reference = self.project(first["reference"][:reference_count, :2])
            cv2.polylines(panel, [reference], False, GNSS_COLOR, 2, cv2.LINE_AA)

        origin = self.project(np.zeros((1, 2)))[0]
        cv2.drawMarker(panel, tuple(origin), (0, 0, 0), cv2.MARKER_CROSS, 14, 2)

        errors = {}
        for method in methods:
            data = datasets[method]
            count = int(np.searchsorted(data["time"], timestamp, side="right"))
            if not count:
                continue
            track = self.project(data["estimated"][:count, :2])
            cv2.polylines(panel, [track], False, method_color(method), 2, cv2.LINE_AA)
            if timestamp <= data["time"][-1]:
                cv2.circle(panel, tuple(track[-1]), 5, method_color(method), -1, cv2.LINE_AA)
                errors[method] = float(np.linalg.norm(
                    data["estimated"][count - 1] - data["reference"][count - 1]
                ))
            else:
                cv2.drawMarker(
                    panel, tuple(track[-1]), method_color(method), cv2.MARKER_TILTED_CROSS, 12, 2
                )
                errors[method] = None

        image = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        draw.text((12, 8), title, font=font(22 if self.detailed else 18), fill=(20, 20, 20))
        if self.detailed:
            legend = "ГНСС 1 — чёрный;   " + ";   ".join(
                method.removesuffix("_ROTATION_ONLY") for method in methods
            )
            draw.text((12, 38), legend, font=font(17), fill=(30, 30, 30))
            draw.text((12, self.height - 30), "Восток и север от общего начала, м", font=font(18), fill=(20, 20, 20))
        else:
            method = methods[0]
            error = errors.get(method)
            text = "нет позы" if error is None else f"текущая ошибка: {error:.2f} м"
            draw.text((12, self.height - 28), text, font=font(17), fill=method_color(method)[::-1])
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def put_text(canvas, text, xy, size=20, color=(20, 20, 20)):
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(image).text(xy, text, font=font(size), fill=color)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def main():
    args = arguments()
    if args.fps <= 0 or (args.max_frames is not None and args.max_frames <= 0):
        raise ValueError("fps и max-frames должны быть положительными")

    run_dir = args.run_dir.resolve()
    status_path = run_dir / "status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"Расчёт не завершён: отсутствует {status_path}")

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    methods = tuple(
        name for name in config["scenario_configs"]
        if name.endswith("_ROTATION_ONLY")
    ) or METHODS
    if len(methods) != 4:
        raise ValueError("Для видео требуются четыре сценария ORB/DSO с ESKF/UKF")
    datasets = load_results(run_dir, methods)
    image_paths = sorted((ROOT / "images").glob("*.png"))
    timestamps = np.loadtxt(ROOT / "calib" / "times.txt")
    if len(image_paths) != len(timestamps) or not image_paths:
        raise ValueError("Число изображений не совпадает с calib/times.txt")
    count = len(image_paths) if args.max_frames is None else min(args.max_frames, len(image_paths))

    combined_plot = TrajectoryPlot(datasets, (1090, 495), detailed=True)
    method_plots = {
        method: TrajectoryPlot(datasets, (465, 425), origin_zoom=True)
        for method in methods
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (1920, 1080)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Не удалось создать MP4: {args.output}")

    gif_frames = []
    gif_stride = max(1, round(args.fps / 5.0))
    try:
        for index in range(count):
            timestamp = float(timestamps[index])
            camera = cv2.imread(str(image_paths[index]), cv2.IMREAD_COLOR)
            if camera is None:
                raise RuntimeError(f"Не удалось прочитать {image_paths[index]}")
            camera = cv2.resize(camera, (800, 495), interpolation=cv2.INTER_AREA)

            canvas = np.full((1080, 1920, 3), 248, dtype=np.uint8)
            canvas[55:550, 15:815] = camera
            if config.get("rotation_only") and config.get("vo_vertical_only"):
                title = "БИНС + вертикальный поворот VO"
            elif config.get("rotation_only"):
                title = "БИНС + только поворот VO"
            else:
                title = "Четыре варианта комплексирования"
            canvas[55:550, 820:1910] = combined_plot.render(
                datasets, timestamp, methods, title
            )

            for plot_index, method in enumerate(methods):
                x = 15 + plot_index * 475
                canvas[610:1035, x:x + 465] = method_plots[method].render(
                    datasets, timestamp, [method], method.removesuffix("_ROTATION_ONLY")
                )

            canvas = put_text(
                canvas,
                f"Кадр {index + 1}/{len(image_paths)}   t = {timestamp - timestamps[0]:05.1f} с",
                (18, 560), 21,
            )
            writer.write(canvas)

            if args.gif and index % gif_stride == 0:
                small = cv2.resize(canvas, (960, 540), interpolation=cv2.INTER_AREA)
                frame = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                gif_frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

            if args.show:
                cv2.imshow("ESKF/UKF + ORB/DSO", canvas)
                if cv2.waitKey(max(1, round(1000 / args.fps))) & 0xFF == ord("q"):
                    break
            if index % 100 == 0:
                print(f"Обработано {index + 1}/{count} кадров", flush=True)
    finally:
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if args.gif and gif_frames:
        gif_path = args.output.with_suffix(".gif")
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=round(1000 * gif_stride / args.fps),
            loop=0,
            disposal=2,
        )
        print(f"GIF: {gif_path}")
    print(f"MP4: {args.output}")


if __name__ == "__main__":
    main()
