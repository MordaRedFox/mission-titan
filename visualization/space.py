"""
Космическое оформление сцены: туманность, звезды, палитра тел.
Модуль отвечает только за визуальный язык (SRP). Метаданные тел
читаются из справочника core.catalog через тонкие обертки, чтобы
графики и анимация обращались к каталогу одним способом
"""

from dataclasses import dataclass
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.ndimage import gaussian_filter
from core.catalog import REFERENCE


SPACE_BLACK: str = "#04030A"
VOID_EDGE: str = "#000000"
NEBULA_HUES: tuple[tuple[float, float, float], ...] = (
    (0.40, 0.06, 0.66),
    (0.86, 0.10, 0.46),
    (0.05, 0.52, 0.78),
)
STAR_COLORS: tuple[str, ...] = (
    "#9DB4FF", "#C7D8FF", "#FFFFFF",
    "#FFF3E0", "#FFD9A0", "#FFB07A",
)
STAR_WEIGHTS: tuple[float, ...] = (0.10, 0.18, 0.30, 0.20, 0.14, 0.08)
TRAIL_CMAP: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
    "ion_trail",
    [(0.00, "#2B0A5E"), (0.28, "#7A1FA2"), (0.55, "#FF2D95"),
     (0.80, "#00E5FF"), (1.00, "#FFFFFF")],
)
RING_COLOR: str = "#F2D9A0"
HUD_ACCENT: str = "#00E5FF"
HUD_WARN: str = "#FFB020"
HUD_TEXT: str = "#EAF6FF"
HUD_DIM: str = "#7FA8C8"
_SUN_LAYERS: tuple[tuple[str, float, float], ...] = (
    ("#FF4D00", 5200.0, 0.045),
    ("#FF7A00", 2600.0, 0.080),
    ("#FFA733", 1250.0, 0.150),
    ("#FFD070", 560.0, 0.320),
    ("#FFE9A8", 240.0, 0.700),
    ("#FFFDF5", 105.0, 1.000),
)


@dataclass(frozen=True, slots=True)
class StarField:
    """
    Звездное поле сцены
    Args:
        xy: Положения звезд, (n, 2), а.е.
        sizes: Площади маркеров, (n,), пункты^2
        colors: RGB-цвета, (n, 3), доли единицы
        alphas: Прозрачности, (n,)
    Returns:
        None
    """

    xy: np.ndarray
    sizes: np.ndarray
    colors: np.ndarray
    alphas: np.ndarray


def body_name_ru(naif_id: int) -> str:
    """
    Русское имя тела в именительном падеже
    Args:
        naif_id: NAIF ID тела
    Returns:
        Имя либо строковое представление ID
    """
    entry = REFERENCE.get(int(naif_id))
    return entry.name_ru if entry is not None else str(naif_id)


def body_name_gen(naif_id: int) -> str:
    """
    Русское имя тела в родительном падеже
    Args:
        naif_id: NAIF ID тела
    Returns:
        Имя в родительном падеже либо строковое представление ID
    """
    entry = REFERENCE.get(int(naif_id))
    return entry.name_ru_gen if entry is not None else str(naif_id)


def body_core_color(naif_id: int) -> str:
    """
    Цвет ядра тела для темной темы
    Args:
        naif_id: NAIF ID тела
    Returns:
        HEX-цвет
    """
    entry = REFERENCE.get(int(naif_id))
    return entry.color if entry is not None else "#AAAAAA"


def body_glow_color(naif_id: int) -> str:
    """
    Цвет свечения тела для темной темы
    Args:
        naif_id: NAIF ID тела
    Returns:
        HEX-цвет
    """
    entry = REFERENCE.get(int(naif_id))
    return entry.glow if entry is not None else "#888888"


def body_print_color(naif_id: int) -> str:
    """
    Цвет тела для светлой (печатной) темы
    Args:
        naif_id: NAIF ID тела
    Returns:
        HEX-цвет
    """
    entry = REFERENCE.get(int(naif_id))
    return entry.print_color if entry is not None else "#888888"


def body_marker_size(naif_id: int) -> float:
    """
    Базовая площадь маркера тела в пунктах^2
    Args:
        naif_id: NAIF ID тела
    Returns:
        Площадь маркера
    """
    entry = REFERENCE.get(int(naif_id))
    return entry.marker if entry is not None else 40.0


def body_parent(naif_id: int) -> int | None:
    """
    NAIF ID центрального тела обращения
    Args:
        naif_id: NAIF ID тела
    Returns:
        NAIF ID родителя либо None
    """
    entry = REFERENCE.get(int(naif_id))
    return entry.parent_id if entry is not None else None


def body_has_rings(naif_id: int) -> bool:
    """
    Признак наличия рисуемых колец
    Args:
        naif_id: NAIF ID тела
    Returns:
        True, если вокруг тела следует рисовать кольца
    """
    entry = REFERENCE.get(int(naif_id))
    return bool(entry.has_rings) if entry is not None else False


def sun_layers() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Возвращает описание слоев свечения Солнца
    Returns:
        Кортеж (цвета RGB (k, 3), площади (k,), прозрачности (k,))
    """
    colors = np.array([to_rgb(c) for c, _, _ in _SUN_LAYERS])
    sizes = np.array([s for _, s, _ in _SUN_LAYERS])
    alphas = np.array([a for _, _, a in _SUN_LAYERS])
    return colors, sizes, alphas


def nebula_image(size: int = 380, seed: int = 11,
                 intensity: float = 0.55) -> np.ndarray:
    """
    Генерирует многоцветную туманность как RGB-растр.
    Облака строятся многомасштабным сглаживанием шума, оттенки задаются
    тремя независимыми масками, яркость гаснет к краям кадра
    Args:
        size: Сторона растра в пикселях
        seed: Зерно генератора
        intensity: Общая яркость туманности, 0..1
    Returns:
        Массив (size, size, 3) со значениями в [0, 1]
    """
    rng = np.random.default_rng(seed)
    base = rng.random((size, size))
    cloud = (gaussian_filter(base, 9.0) * 0.45
             + gaussian_filter(base, 26.0) * 0.55)
    cloud -= cloud.min()
    cloud /= max(float(cloud.max()), 1e-9)
    cloud = cloud ** 2.4
    yy, xx = np.mgrid[0:size, 0:size]
    u = xx / (size - 1) * 2.0 - 1.0
    v = yy / (size - 1) * 2.0 - 1.0
    radius = np.sqrt(u * u + v * v)
    cloud *= np.clip(1.25 - radius, 0.0, 1.0) ** 1.6
    weights = []
    for k in range(len(NEBULA_HUES)):
        w = gaussian_filter(rng.random((size, size)), 30.0 + 12.0 * k)
        w -= w.min()
        w /= max(float(w.max()), 1e-9)
        weights.append(w ** 1.6)
    total = np.sum(weights, axis=0) + 1e-9
    rgb = np.zeros((size, size, 3), dtype=float)
    for w, hue in zip(weights, NEBULA_HUES):
        rgb += (w / total)[..., None] * np.asarray(hue, dtype=float)
    rgb *= cloud[..., None] * intensity
    core = np.exp(-((u - 0.28) ** 2 + (v + 0.16) ** 2) / 0.10)
    rgb += core[..., None] * np.array([0.30, 0.10, 0.44]) * intensity
    return np.clip(rgb, 0.0, 1.0)


def make_stars(count: int, xlim: tuple[float, float],
               ylim: tuple[float, float], seed: int = 5,
               band_fraction: float = 0.34) -> StarField:
    """
    Строит звездное поле со сгущением к полосе Млечного Пути
    Args:
        count: Общее число звезд
        xlim: Границы кадра по X, а.е.
        ylim: Границы кадра по Y, а.е.
        seed: Зерно генератора
        band_fraction: Доля звезд в галактической полосе
    Returns:
        Объект StarField
    """
    rng = np.random.default_rng(seed)
    count = max(64, int(count))
    n_band = int(count * band_fraction)
    n_flat = count - n_band
    flat = np.column_stack([
        rng.uniform(xlim[0], xlim[1], n_flat),
        rng.uniform(ylim[0], ylim[1], n_flat),
    ])
    span = max(abs(xlim[0]), abs(xlim[1]), abs(ylim[1]))
    theta = np.deg2rad(-24.0)
    along = rng.uniform(-1.5, 1.5, n_band) * span
    perp = rng.normal(0.0, span * 0.15, n_band)
    band = np.column_stack([
        along * np.cos(theta) - perp * np.sin(theta),
        along * np.sin(theta) + perp * np.cos(theta),
    ])
    xy = np.vstack([flat, band])
    sizes = np.clip(0.35 + rng.pareto(2.8, count) * 1.15, 0.25, 17.0)
    idx = rng.choice(len(STAR_COLORS), count, p=STAR_WEIGHTS)
    colors = np.array([to_rgb(STAR_COLORS[i]) for i in idx])
    alphas = 0.20 + 0.72 * rng.beta(2.0, 2.6, count)
    return StarField(xy=xy, sizes=sizes, colors=colors, alphas=alphas)


def spike_segments(xy: np.ndarray, sizes: np.ndarray, scale: float,
                   n_bright: int = 9) -> list[np.ndarray]:
    """
    Строит дифракционные лучи для самых ярких звезд
    Args:
        xy: Положения звезд, (n, 2), а.е.
        sizes: Площади маркеров, (n,)
        scale: Длина луча на единицу sqrt(площади), а.е.
        n_bright: Сколько ярких звезд получает лучи
    Returns:
        Список отрезков для LineCollection
    """
    if len(sizes) == 0:
        return []
    order = np.argsort(sizes)[-n_bright:]
    segments: list[np.ndarray] = []
    for i in order:
        x, y = xy[i]
        length = scale * float(np.sqrt(sizes[i]))
        segments.append(np.array([[x - length, y], [x + length, y]]))
        segments.append(np.array([[x, y - length], [x, y + length]]))
    return segments
