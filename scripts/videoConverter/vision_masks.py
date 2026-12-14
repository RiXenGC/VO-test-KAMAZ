from pathlib import Path

import cv2
import numpy as np


def dynamic_ground_mask(image, static_mask=None, safety_margin=3):
    "Находит небо по вертикальному перепаду яркости и цвета в одном кадре."

    # ==================== 1. ПОДГОТОВКА ====================
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    color = image.astype(np.float32)

    # Немного сглаживаем исходник, чтобы шум не создавал ложные границы.
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    color = cv2.GaussianBlur(color, (5, 5), 0)

    # ==================== 2. ФИЛЬТР СОБЕЛЯ И ЦВЕТ ====================
    # Собель по Y ищет горизонтальные перепады. Знак минус оставляет переход
    # от светлого неба к более тёмной горе при движении сверху вниз.
    gray_edge = -cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    color_edge = cv2.Sobel(color, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    # Яркость и цвет дополняют друг друга при разном освещении.
    score = np.maximum(gray_edge, 0.0)
    score += 0.35 * np.linalg.norm(color_edge, axis=2)
    score = cv2.GaussianBlur(score, (5, 5), 0)
    score[:2] = 0.0
    score[-2:] = 0.0

    # ==================== 3. ТОЧКИ ГРАНИЦЫ ПО СТОЛБЦАМ ====================
    # Берём каждый четвёртый столбец. Поиск ограничен верхними 42% кадра,
    # чтобы сильные края дороги и перил не были приняты за линию горизонта.
    x_samples = np.arange(0, width, 4)
    max_row = max(2, round(height * 0.42))
    points = []

    for x in x_samples:
        column = score[:max_row, x]
        y = int(np.argmax(column))
        strength = float(column[y])

        # Слабый перепад считаем отсутствием уверенно найденного неба.
        points.append(y if strength >= 5.0 else 0)

    # ==================== 4. СГЛАЖИВАНИЕ ТОЧЕК ====================
    # Медиана по 15 соседним столбцам убирает одиночные выбросы от облаков.
    points = np.asarray(points, dtype=np.float32)
    radius = 7
    padded = np.pad(points, radius, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
    points = np.median(windows, axis=1)

    # Интерполируем пропущенные столбцы и слегка сглаживаем саму линию.
    boundary = np.interp(np.arange(width), x_samples, points)
    boundary = cv2.GaussianBlur(boundary[None, :], (0, 0), 2.0).ravel()

    # ==================== 5. ИТОГОВАЯ МАСКА ====================
    # 255 — можно брать точки, 0 — небо и другие исключённые области.
    ground = np.full((height, width), 255, dtype=np.uint8)

    for x, y in enumerate(np.rint(boundary).astype(int)):
        if y > 0:
            # Небольшой запас ниже границы убирает смешанные пиксели края.
            ground[: min(height, y + safety_margin), x] = 0

    # Сохраняем все ранее заданные исключения перил и элементов машины.
    if static_mask is not None:
        ground = cv2.bitwise_and(ground, static_mask)

    return ground, boundary


def load_bgr(path):
    "Загружает цветное изображение OpenCV и проверяет успешность чтения."

    image = cv2.imread(str(Path(path)), cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(path)

    return image
