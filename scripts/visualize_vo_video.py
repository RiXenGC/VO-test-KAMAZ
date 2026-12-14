#!/usr/bin/env python3

import argparse
from pathlib import Path

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from vision_masks import dynamic_ground_mask


ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = {
    "ORB": ("orb", (35, 70, 220)),
    "DSO": ("dso", (60, 160, 60)),
}
GNSS_COLOR = (190, 100, 20)


def arguments():
    parser = argparse.ArgumentParser(
        description="Видео проезда и нарастающих траекторий VO и ГНСС"
    )
    parser.add_argument("--algorithm", choices=["ORB", "DSO", "both"], default="both")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "video" / "vo_drive.mp4",
        help="Выходной MP4-файл",
    )
    parser.add_argument("--gif", action="store_true", help="Дополнительно создать GIF")
    parser.add_argument(
        "--no-sky",
        action="store_true",
        help="Без динамической маски; использовать результаты ORB_no_sky/DSO_no_sky",
    )
    parser.add_argument("--show", action="store_true", help="Показывать видео на экране")
    parser.add_argument(
        "--constant-speed", type=float, default=None,
        help="Использовать результаты скоростной серии, например 35",
    )
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    
    return parser.parse_args()


def load_aligned(name, no_sky=False, constant_speed=None):
    """Читает VO и ГНСС после Sim(3) в общем нуле."""
    if constant_speed is not None:
        path = (
            ROOT / "results" / "metrics" / "speed_sweep"
            / f"{name}_speed_{constant_speed:g}_gnss1_aligned.csv"
        )
    else:
        suffix = "_no_sky" if no_sky else ""
        path = ROOT / "results" / "metrics" / f"{name}{suffix}_гнсс_1_aligned.csv"
    data = np.genfromtxt(path, delimiter=",", names=True)
    
    return {
        "time": data["timestamp"],
        "vo": np.column_stack((data["aligned_east"], data["aligned_north"])),
        "gnss": np.column_stack((data["gnss_east"], data["gnss_north"])),
    }


def text_font(size):
    """Возвращает шрифт с поддержкой русских подписей."""
    
    path = font_manager.findfont(
        font_manager.FontProperties(family="Times New Roman", size=size)
    )
    
    return ImageFont.truetype(path, size=size)


def add_russian_text(canvas, algorithm_names, no_sky=False, constant_speed=None):
    """Добавляет заголовок, легенду и пояснения к кадру."""
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)

    if constant_speed is not None:
        title = f"VO: {constant_speed:g} км/ч; маска неба вкл."
    else:
        title = f"Маска неба: {'выкл.' if no_sky else 'вкл.'}"
    draw.text((18, 2), title, font=text_font(24), fill=(0, 0, 0))
    draw.text((815, 78), "Траектория, м", font=text_font(24), fill=(0, 0, 0))

    x = 820
    draw.text((x, 478), "ГНСС 1", font=text_font(20), fill=GNSS_COLOR[::-1])

    for name in algorithm_names:
        color = ALGORITHMS[name][1][::-1]
        label = name if name == "ORB" else "Упрощенная DSO"
        x += 125 if name == "ORB" else 165
        draw.text((x, 478), label, font=text_font(20), fill=color)
        
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


class TrajectoryPanel:
    """Рисует пройденную часть траектории с одинаковым масштабом осей."""

    def __init__(self, datasets, width=480, height=500):
        
        self.width = width
        self.height = height
        clouds = []
        
        for data in datasets.values():
            clouds.extend([data["vo"], data["gnss"]])
            
        points = np.vstack(clouds)
        lower = points.min(axis=0)
        upper = points.max(axis=0)
        
        self.center = (lower + upper) / 2
        span = max(float(np.max(upper - lower)), 1.0)
        
        self.scale = min((width - 65) / span, (height - 75) / span)

    def project(self, points):
        xy = np.asarray(points)
        pixels = np.empty_like(xy, dtype=np.int32)
        pixels[:, 0] = np.rint((xy[:, 0] - self.center[0]) * self.scale + self.width / 2)
        pixels[:, 1] = np.rint(self.height / 2 - (xy[:, 1] - self.center[1]) * self.scale)
        return pixels

    def render(self, datasets, timestamp):
        panel = np.full((self.height, self.width, 3), 248, dtype=np.uint8)
        panel[35:-42, 20:-15] = 255

        for data in datasets.values():
            count = int(np.searchsorted(data["time"], timestamp, side="right"))
            if count == 0:
                continue
            gnss = self.project(data["gnss"][:count])
            cv2.polylines(panel, [gnss], False, GNSS_COLOR, 1, cv2.LINE_AA)

        current_errors = {}
        for name, data in datasets.items():
            count = int(np.searchsorted(data["time"], timestamp, side="right"))
            if count == 0:
                continue
            vo = self.project(data["vo"][:count])
            color = ALGORITHMS[name][1]
            cv2.polylines(panel, [vo], False, color, 2, cv2.LINE_AA)
            cv2.circle(panel, tuple(vo[-1]), 5, color, -1, cv2.LINE_AA)
            current_errors[name] = (
                float(np.linalg.norm(data["vo"][count - 1] - data["gnss"][count - 1]))
                if timestamp <= data["time"][-1]
                else None
            )

        origin = self.project(np.zeros((1, 2)))[0]
        cv2.drawMarker(panel, tuple(origin), (0, 0, 0), cv2.MARKER_CROSS, 12, 2)
        return panel, current_errors


def main():
    args = arguments()
    if args.constant_speed is not None and args.no_sky:
        raise ValueError("Скоростная серия уже использует динамическую маску")
    if args.no_sky and args.output == ROOT / "results" / "video" / "vo_drive.mp4":
        args.output = ROOT / "results" / "video" / "vo_drive_no_sky.mp4"
    if args.constant_speed is not None and args.output == ROOT / "results" / "video" / "vo_drive.mp4":
        args.output = ROOT / "results" / "video" / f"vo_drive_speed_{args.constant_speed:g}.mp4"

    algorithm_names = ["ORB", "DSO"] if args.algorithm == "both" else [args.algorithm]

    datasets = {
        name: load_aligned(
            ALGORITHMS[name][0], no_sky=args.no_sky,
            constant_speed=args.constant_speed,
        )
        for name in algorithm_names
    }
    
    panel_builder = TrajectoryPanel(datasets)

    image_paths = sorted((ROOT / "images").glob("*.png"))
    timestamps = np.loadtxt(ROOT / "calib" / "times.txt")
    end = len(image_paths) - 1 if args.end is None else min(args.end, len(image_paths) - 1)
    indices = list(range(args.start, end + 1))
    
    if args.max_frames is not None:
        indices = indices[: args.max_frames]
        
    if not indices:
        raise ValueError("Пустой диапазон кадров")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (1280, 540),
    )
    
    if not writer.isOpened():
        raise RuntimeError(f"Не удалось создать MP4: {args.output}")

    gif_frames = []
    gif_stride = max(1, round(args.fps / 5)) if args.gif else None
    stopped = False

    try:
        for position, frame_index in enumerate(indices):
            timestamp = float(timestamps[frame_index])
            camera = cv2.imread(str(image_paths[frame_index]), cv2.IMREAD_COLOR)
            camera = cv2.resize(camera, (800, 500), interpolation=cv2.INTER_AREA)
            if not args.no_sky:
                sky_mask, _ = dynamic_ground_mask(camera, safety_margin=2)
                sky = sky_mask == 0
                camera[sky] = (
                    0.35 * camera[sky] + 0.65 * np.array([255, 80, 40])
                ).astype(np.uint8)

            panel, errors = panel_builder.render(datasets, timestamp)

            canvas = np.full((540, 1280, 3), 255, dtype=np.uint8)
            
            canvas[20:520, :800] = camera
            canvas[20:520, 800:] = panel
            
            canvas = add_russian_text(
                canvas, algorithm_names, no_sky=args.no_sky,
                constant_speed=args.constant_speed,
            )

            info = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(info)
            draw.text(
                (18, 495),
                f"Кадр {frame_index:04d}   t={timestamp - timestamps[0]:05.1f} с",
                font=text_font(20),
                fill=(0, 0, 0),
            )
            if errors:
                error_text = "   ".join(
                    f"{name}: {'потерян' if value is None else f'{value:.1f} м'}"
                    for name, value in errors.items()
                )
                draw.text((815, 450), error_text, font=text_font(20), fill=(0, 0, 0))
            canvas = cv2.cvtColor(np.asarray(info), cv2.COLOR_RGB2BGR)

            writer.write(canvas)
            if args.gif and position % gif_stride == 0:
                small = cv2.resize(canvas, (640, 270), interpolation=cv2.INTER_AREA)
                image = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                gif_frames.append(
                    image.convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
                )

            if args.show:
                cv2.imshow("Визуальная одометрия", canvas)
                if cv2.waitKey(max(1, round(1000 / args.fps))) & 0xFF == ord("q"):
                    stopped = True
                    break
            if position % 100 == 0:
                print(f"Обработано {position + 1}/{len(indices)} кадров", flush=True)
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
    
    if stopped:
        print("Просмотр остановлен пользователем")


if __name__ == "__main__":
    main()
