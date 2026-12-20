"""
Раскладка подписей тел без наложений.
Подписи размещаются в экранных координатах: для каждого тела перебираются
кандидатные смещения по кольцам направлений, и выбирается первое, не
перекрывающее уже размещенные подписи, маркеры тел и границы осей.
Порядок размещения задается приоритетом: роли миссии важнее прочих тел.
Все длины перебора выражены через кегль шрифта, поэтому раскладка
масштабируется вместе с оформлением и не требует отдельных настроек
"""

from dataclasses import dataclass
from typing import Any, Sequence
from matplotlib.font_manager import FontProperties


# Порядок обхода направлений: сначала диагонали, затем оси
_DIRECTIONS: tuple[tuple[float, float], ...] = (
    (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0),
    (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
)
_RINGS: int = 4


@dataclass(frozen=True, slots=True)
class LabelRequest:
    """
    Запрос на размещение подписи
    Args:
        key: Идентификатор тела (NAIF ID)
        xy: Точка привязки в координатах данных
        text: Текст подписи
        priority: Меньше - размещается раньше и получает лучшее место
    Returns:
        None
    """

    key: int
    xy: tuple[float, float]
    text: str
    priority: int = 0


@dataclass(frozen=True, slots=True)
class LabelPlacement:
    """
    Результат размещения подписи
    Args:
        key: Идентификатор тела
        offset: Смещение текста от привязки, пункты
        ha: Горизонтальное выравнивание
        va: Вертикальное выравнивание
        leader: Нужна ли выноска (место найдено с компромиссом)
    Returns:
        None
    """

    key: int
    offset: tuple[float, float]
    ha: str
    va: str
    leader: bool


def _renderer(fig: Any) -> Any:
    """
    Возвращает рендерер фигуры, при необходимости создавая его
    Args:
        fig: Фигура matplotlib
    Returns:
        Объект рендерера
    """
    canvas = fig.canvas
    if hasattr(canvas, "get_renderer"):
        return canvas.get_renderer()
    canvas.draw()
    return canvas.renderer


def _align(dx: float, dy: float) -> tuple[str, str]:
    """
    Выравнивание, при котором текст растет от привязки наружу
    Args:
        dx: Смещение по горизонтали, пункты
        dy: Смещение по вертикали, пункты
    Returns:
        Пара (ha, va)
    """
    ha = "left" if dx > 0.0 else ("right" if dx < 0.0 else "center")
    va = "bottom" if dy > 0.0 else ("top" if dy < 0.0 else "center")
    return ha, va


def _rect(anchor: Any, dx: float, dy: float, w: float, h: float,
          ha: str, va: str) -> tuple[float, float, float, float]:
    """
    Прямоугольник подписи в пикселях
    Args:
        anchor: Точка привязки в пикселях
        dx: Смещение по горизонтали, пиксели
        dy: Смещение по вертикали, пиксели
        w: Ширина подписи, пиксели
        h: Высота подписи, пиксели
        ha: Горизонтальное выравнивание
        va: Вертикальное выравнивание
    Returns:
        Кортеж (x0, y0, x1, y1)
    """
    x = float(anchor[0]) + dx
    y = float(anchor[1]) + dy
    x0 = x if ha == "left" else (x - w if ha == "right" else x - 0.5 * w)
    y0 = y if va == "bottom" else (y - h if va == "top" else y - 0.5 * h)
    return x0, y0, x0 + w, y0 + h


def _overlap(a: tuple[float, float, float, float],
             b: tuple[float, float, float, float], gap: float) -> float:
    """
    Площадь перекрытия двух прямоугольников с зазором
    Args:
        a: Первый прямоугольник
        b: Второй прямоугольник
        gap: Зазор, пиксели
    Returns:
        Площадь перекрытия, пиксели^2; 0 при отсутствии контакта
    """
    dx = min(a[2], b[2] + gap) - max(a[0], b[0] - gap)
    dy = min(a[3], b[3] + gap) - max(a[1], b[1] - gap)
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return dx * dy


class LabelPlacer:
    """
    Раскладывает подписи, исключая наложения
    Args:
        ax: Оси matplotlib
        fontsize: Кегль подписей
        family: Семейство шрифта
        pad_ratio: Внутренний отступ подписи в долях кегля
        gap_ratio: Минимальный зазор между подписями в долях кегля
    Returns:
        None
    """

    def __init__(self, ax: Any, fontsize: float, family: str,
                 pad_ratio: float = 0.22, gap_ratio: float = 0.30) -> None:
        """
        Инициализирует раскладчик и кэш размеров текста
        Args:
            ax: Оси matplotlib
            fontsize: Кегль подписей
            family: Семейство шрифта
            pad_ratio: Внутренний отступ в долях кегля
            gap_ratio: Зазор в долях кегля
        Returns:
            None
        """
        self._ax = ax
        self._fs = float(fontsize)
        self._font = FontProperties(family=family, size=self._fs)
        self._pad = pad_ratio * self._fs
        self._gap = gap_ratio * self._fs
        self._size: dict[str, tuple[float, float]] = {}

    def measure(self, texts: Sequence[str]) -> None:
        """
        Кэширует размеры подписей в пунктах
        Args:
            texts: Тексты подписей
        Returns:
            None
        """
        renderer = _renderer(self._ax.figure)
        scale = 72.0 / float(self._ax.figure.dpi)
        for text in texts:
            if text in self._size:
                continue
            w, h, _ = renderer.get_text_width_height_descent(
                text, self._font, ismath=False)
            self._size[text] = (w * scale + 2.0 * self._pad,
                                h * scale + 2.0 * self._pad)

    def _candidates(self):
        """
        Генерирует смещения по кольцам направлений
        Returns:
            Итератор пар (dx, dy) в пунктах
        """
        for ring in range(_RINGS):
            radius = self._fs * (1.0 + ring)
            for sx, sy in _DIRECTIONS:
                yield sx * radius, sy * radius

    def place(self, requests: Sequence[LabelRequest],
              obstacles: Sequence[tuple[tuple[float, float], float]]
              ) -> dict[int, LabelPlacement]:
        """
        Размещает подписи, обходя маркеры и уже занятые места.
        Тела вне кадра пропускаются. Если свободное место не найдено,
        берется вариант с минимальным перекрытием и включается выноска
        Args:
            requests: Запросы на размещение
            obstacles: Пары (точка привязки, радиус маркера в пунктах)
        Returns:
            Словарь NAIF ID -> LabelPlacement
        """
        ax = self._ax
        fig = ax.figure
        pt_px = float(fig.dpi) / 72.0
        box = ax.bbox
        inset = self._gap * pt_px
        bounds = (box.x0 + inset, box.y0 + inset,
                  box.x1 - inset, box.y1 - inset)
        gap_px = self._gap * pt_px
        discs = [(ax.transData.transform(xy), r * pt_px)
                 for xy, r in obstacles]
        placed: list[tuple[float, float, float, float]] = []
        result: dict[int, LabelPlacement] = {}
        order = sorted(requests, key=lambda r: (r.priority, r.key))
        for req in order:
            anchor = ax.transData.transform(req.xy)
            if not (box.x0 <= anchor[0] <= box.x1
                    and box.y0 <= anchor[1] <= box.y1):
                continue
            w_pt, h_pt = self._size.get(req.text, (4.0 * self._fs,
                                                   1.4 * self._fs))
            w_px, h_px = w_pt * pt_px, h_pt * pt_px
            best: tuple[float, float] | None = None
            best_cost = float("inf")
            for dx, dy in self._candidates():
                ha, va = _align(dx, dy)
                rect = _rect(anchor, dx * pt_px, dy * pt_px,
                             w_px, h_px, ha, va)
                if (rect[0] < bounds[0] or rect[1] < bounds[1]
                        or rect[2] > bounds[2] or rect[3] > bounds[3]):
                    continue
                cost = sum(_overlap(rect, other, gap_px)
                           for other in placed)
                for centre, radius in discs:
                    disc = (centre[0] - radius, centre[1] - radius,
                            centre[0] + radius, centre[1] + radius)
                    cost += _overlap(rect, disc, gap_px)
                if cost <= 0.0:
                    best = (dx, dy)
                    best_cost = 0.0
                    break
                if cost < best_cost:
                    best, best_cost = (dx, dy), cost
            if best is None:
                best = (self._fs, self._fs)
                best_cost = float("inf")
            dx, dy = best
            ha, va = _align(dx, dy)
            placed.append(_rect(anchor, dx * pt_px, dy * pt_px,
                                w_px, h_px, ha, va))
            result[req.key] = LabelPlacement(
                key=req.key, offset=(dx, dy), ha=ha, va=va,
                leader=best_cost > 0.0)
        return result
