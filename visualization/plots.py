"""
Статические графики перелета в двух оформлениях.
Все списки тел, размеры фигур, окна, маркеры, смещения выносок и имена
файлов приходят из конфигурации отображения (Scene.viz). Масштабы
выводятся из геометрии миссии (Scene.scales).
Порядок отрисовки фиксирован: данные -> компоновка -> равномасштабный
кадр -> кривые и маркеры -> раскладка подписей -> выноски и плашки.
Компоновка выполняется до установки границ, поэтому кадр согласован с
формой рамки и matplotlib не корректирует ограничения
"""

import difflib
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import spiceypy as spice
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse, FancyBboxPatch
from core.catalog import SUN_ID, has_rings, name_ru, name_ru_gen, spec
from core.config import InfoPanelConfig
from dynamics.bodies import find
from .labels import LabelPlacer, LabelRequest
from .scene import AU, DAY, Scene, ecliptic_au
from .space import (HUD_ACCENT, HUD_DIM, HUD_TEXT, HUD_WARN, SPACE_BLACK,
                    TRAIL_CMAP, make_stars, nebula_image, sun_layers)


@dataclass(frozen=True, slots=True)
class Theme:
    """
    Оформление графиков: цвета, шрифты, эффекты
    Args:
        name: Имя темы
        fig_face: Цвет фона фигуры
        axes_face: Цвет фона осей
        text: Основной цвет текста
        text_dim: Приглушенный цвет текста
        accent: Акцентный цвет
        warn: Цвет предупреждения и сближения
        trajectory: Цвет траектории
        trajectory_lw: Толщина траектории
        grid_color: Цвет сетки
        grid_alpha: Прозрачность сетки
        spine_color: Цвет рамок осей
        hide_spines: Скрывать верхнюю и правую рамки
        orbit_alpha: Прозрачность орбит планет
        body_edge: Цвет обводки тел
        body_scale: Множитель размеров тел
        glow: Добавлять свечение линиям и телам
        nebula: Рисовать туманность
        star_count: Число звезд фона (0 - без звезд)
        gradient: Рисовать траекторию градиентом
        dpi: Разрешение сохраняемого файла
        mono: Использовать моноширинный шрифт
        panel_face: Фон выносок и легенды
        fill_alpha: Прозрачность заливки под кривыми
        title_size: Кегль заголовка
        label_size: Кегль подписей осей
        tick_size: Кегль делений и аннотаций
    Returns:
        None
    """

    name: str
    fig_face: str
    axes_face: str
    text: str
    text_dim: str
    accent: str
    warn: str
    trajectory: str
    trajectory_lw: float
    grid_color: str
    grid_alpha: float
    spine_color: str
    hide_spines: bool
    orbit_alpha: float
    body_edge: str
    body_scale: float
    glow: bool
    nebula: bool
    star_count: int
    gradient: bool
    dpi: int
    mono: bool
    panel_face: str
    fill_alpha: float
    title_size: float
    label_size: float
    tick_size: float


SCIENCE: Theme = Theme(
    name="science", fig_face="#FFFFFF", axes_face="#FFFFFF",
    text="#16202A", text_dim="#5A6672", accent="#1F6FB2",
    warn="#C0392B", trajectory="#B03A2E", trajectory_lw=1.9,
    grid_color="#B8C4CE", grid_alpha=0.45, spine_color="#93A0AB",
    hide_spines=True, orbit_alpha=0.42, body_edge="#FFFFFF",
    body_scale=1.0, glow=False, nebula=False, star_count=0,
    gradient=False, dpi=180, mono=False, panel_face="#FFFFFF",
    fill_alpha=0.12, title_size=13.5, label_size=11.0, tick_size=9.5)
COSMIC: Theme = Theme(
    name="cosmic", fig_face="#000000", axes_face=SPACE_BLACK,
    text=HUD_TEXT, text_dim=HUD_DIM, accent=HUD_ACCENT, warn=HUD_WARN,
    trajectory="#00E5FF", trajectory_lw=2.3,
    grid_color="#123048", grid_alpha=0.35, spine_color="#1B3550",
    hide_spines=False, orbit_alpha=0.24, body_edge="#FFFFFF",
    body_scale=1.3, glow=True, nebula=True, star_count=520,
    gradient=True, dpi=170, mono=True, panel_face="#050B16",
    fill_alpha=0.20, title_size=15.5, label_size=11.0, tick_size=9.0)
_THEMES: dict[str, Theme] = {"science": SCIENCE, "cosmic": COSMIC}


def get_theme(theme: str | Theme,
              overrides: dict[str, Any] | None = None) -> Theme:
    """
    Возвращает тему с примененными переопределениями из YAML
    Args:
        theme: Имя темы либо готовый объект Theme
        overrides: Точечные переопределения полей темы
    Returns:
        Объект Theme
    Raises:
        ValueError: Если имя темы или поле переопределения неизвестно
    """
    if isinstance(theme, Theme):
        return theme
    if theme not in _THEMES:
        raise ValueError(f"Неизвестная тема: {theme}")
    base = _THEMES[theme]
    if not overrides:
        return base
    known = {f.name for f in fields(Theme)}
    unknown = set(overrides) - known
    if unknown:
        hints = []
        for key in sorted(unknown):
            close = difflib.get_close_matches(key, sorted(known), n=1)
            hints.append(f"{key} (возможно, {close[0]})" if close else key)
        raise ValueError(
            f"visualization.themes.{theme}: неизвестные поля "
            + ", ".join(hints))
    return replace(base, **overrides)


def _theme_for(scene: Scene, theme: str | Theme | None) -> Theme:
    """
    Разрешает тему из аргумента или конфигурации сцены
    Args:
        scene: Данные траектории и настроек
        theme: Явная тема либо None - взять из конфигурации
    Returns:
        Объект Theme
    """
    if isinstance(theme, Theme):
        return theme
    name = scene.viz.plots.theme if theme is None else theme
    return get_theme(name, scene.viz.themes.get(name))


def _body_color_for(theme: Theme, naif_id: int) -> str:
    """
    Цвет тела с учетом темы оформления
    Args:
        theme: Оформление
        naif_id: NAIF ID тела
    Returns:
        HEX-цвет
    """
    entry = spec(naif_id)
    return entry.print_color if theme.name == "science" else entry.color


def _priority(scene: Scene) -> dict[int, int]:
    """
    Приоритеты размещения подписей: роли миссии важнее прочих тел
    Args:
        scene: Данные траектории и настроек
    Returns:
        Словарь NAIF ID -> приоритет (меньше значит важнее)
    """
    order = (scene.target_id, scene.primary_id, scene.departure_id)
    ranks = {body: rank for rank, body in enumerate(order)}
    return {bid: ranks.get(bid, len(order))
            for bid in scene.display.bodies}


def osculating_ellipse(r: np.ndarray, v: np.ndarray, mu: float,
                       n_points: int = 400) -> np.ndarray | None:
    """
    Строит оскулирующую орбиту по состоянию на эпоху
    Args:
        r: Радиус-вектор тела, м
        v: Скорость тела, м/с
        mu: Гравитационный параметр центра, м^3/с^2
        n_points: Число точек эллипса
    Returns:
        Массив (n_points, 3) в метрах либо None для незамкнутой орбиты
    """
    h = np.cross(r, v)
    h_norm = float(np.linalg.norm(h))
    r_norm = float(np.linalg.norm(r))
    e_vec = ((float(v @ v) - mu / r_norm) * r - float(r @ v) * v) / mu
    ecc = float(np.linalg.norm(e_vec))
    if ecc >= 0.95:
        return None
    ex = e_vec / ecc if ecc > 1e-8 else r / r_norm
    ey = np.cross(h / h_norm, ex)
    p = h_norm ** 2 / mu
    nu = np.linspace(0.0, 2.0 * np.pi, n_points)
    rad = p / (1.0 + ecc * np.cos(nu))
    return rad[:, None] * (np.cos(nu)[:, None] * ex
                           + np.sin(nu)[:, None] * ey)


def _font(theme: Theme) -> str:
    """
    Возвращает имя шрифта для темы
    Args:
        theme: Оформление
    Returns:
        Имя семейства шрифтов matplotlib
    """
    return "DejaVu Sans Mono" if theme.mono else "DejaVu Sans"


def _pt_scale(ax: Any) -> tuple[float, float]:
    """
    Переводит пункты в доли осей по горизонтали и вертикали
    Args:
        ax: Оси matplotlib
    Returns:
        Пара (доля оси на пункт по X, доля оси на пункт по Y)
    """
    fig = ax.figure
    w_pt = float(ax.bbox.width) * 72.0 / fig.dpi
    h_pt = float(ax.bbox.height) * 72.0 / fig.dpi
    return 1.0 / max(w_pt, 1.0), 1.0 / max(h_pt, 1.0)


def _canvas(theme: Theme, title: str, figsize: tuple[float, float],
            ncols: int = 1) -> tuple[Any, np.ndarray]:
    """
    Создает фигуру с заголовком и набором осей
    Args:
        theme: Оформление
        title: Общий заголовок фигуры
        figsize: Размер в дюймах
        ncols: Число колонок осей
    Returns:
        Пара (fig, массив осей формы (1, ncols))
    """
    fig, axes = plt.subplots(1, ncols, figsize=figsize, dpi=theme.dpi,
                             squeeze=False)
    fig.patch.set_facecolor(theme.fig_face)
    fig.suptitle(title, color=theme.text, fontsize=theme.title_size,
                 fontweight="bold", family=_font(theme), y=0.968)
    return fig, axes


def _style(ax: Any, theme: Theme, xlabel: str, ylabel: str,
           subtitle: str = "") -> None:
    """
    Применяет оформление к одной паре осей
    Args:
        ax: Оси matplotlib
        theme: Оформление
        xlabel: Подпись оси X
        ylabel: Подпись оси Y
        subtitle: Подзаголовок панели
    Returns:
        None
    """
    ax.set_facecolor(theme.axes_face)
    for side, spine in ax.spines.items():
        spine.set_color(theme.spine_color)
        spine.set_linewidth(0.8)
        if theme.hide_spines and side in ("top", "right"):
            spine.set_visible(False)
    ax.tick_params(colors=theme.text_dim, labelsize=theme.tick_size,
                   length=3.5, width=0.8)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_family(_font(theme))
        label.set_color(theme.text_dim)
    ax.set_xlabel(xlabel, color=theme.text, fontsize=theme.label_size,
                  family=_font(theme))
    ax.set_ylabel(ylabel, color=theme.text, fontsize=theme.label_size,
                  family=_font(theme))
    if subtitle:
        ax.set_title(subtitle, color=theme.text_dim,
                     fontsize=theme.label_size - 1.0,
                     family=_font(theme), pad=10)
    ax.grid(True, color=theme.grid_color, alpha=theme.grid_alpha,
            linestyle=":", linewidth=0.6, zorder=1)


def _backdrop(ax: Any, theme: Theme, seed: int = 11) -> None:
    """
    Рисует космический фон в координатах осей
    Args:
        ax: Оси matplotlib
        theme: Оформление
        seed: Зерно генератора фона
    Returns:
        None
    """
    if theme.nebula:
        ax.imshow(nebula_image(size=300, seed=seed), origin="lower",
                  extent=(0.0, 1.0, 0.0, 1.0), transform=ax.transAxes,
                  interpolation="bilinear", zorder=0, aspect="auto")
    if theme.star_count:
        field = make_stars(theme.star_count, (0.0, 1.0), (0.0, 1.0),
                           seed=seed + 4)
        ax.scatter(field.xy[:, 0], field.xy[:, 1], s=field.sizes,
                   c=field.colors, alpha=field.alphas, linewidths=0.0,
                   transform=ax.transAxes, zorder=1)


def _line(ax: Any, x: np.ndarray, y: np.ndarray, color: str, lw: float,
          theme: Theme, zorder: float = 5.0, alpha: float = 1.0,
          linestyle: str = "-") -> None:
    """
    Рисует линию, при необходимости со свечением
    Args:
        ax: Оси matplotlib
        x: Абсциссы
        y: Ординаты
        color: Цвет линии
        lw: Толщина линии
        theme: Оформление
        zorder: Порядок отрисовки
        alpha: Прозрачность основной линии
        linestyle: Стиль линии
    Returns:
        None
    """
    if theme.glow and linestyle == "-":
        for mult, a in ((6.0, 0.05), (3.2, 0.10), (1.9, 0.18)):
            ax.plot(x, y, color=color, lw=lw * mult, alpha=a,
                    solid_capstyle="round", zorder=zorder - 0.1)
    ax.plot(x, y, color=color, lw=lw, alpha=alpha, linestyle=linestyle,
            solid_capstyle="round", zorder=zorder)


def _gradient(ax: Any, xy: np.ndarray, lw: float, theme: Theme,
              zorder: float = 6.0) -> None:
    """
    Рисует траекторию градиентом от начала к концу полета
    Args:
        ax: Оси matplotlib
        xy: Точки траектории, (n, 2)
        lw: Толщина линии
        theme: Оформление
        zorder: Порядок отрисовки
    Returns:
        None
    """
    segs = np.stack([xy[:-1], xy[1:]], axis=1)
    rgba = TRAIL_CMAP(np.linspace(0.0, 1.0, len(segs)))
    if theme.glow:
        glow = rgba.copy()
        glow[:, 3] = 0.10
        ax.add_collection(LineCollection(segs, colors=glow,
                                         linewidths=lw * 5.0,
                                         zorder=zorder - 0.1))
    ax.add_collection(LineCollection(segs, colors=rgba, linewidths=lw,
                                     zorder=zorder))


def _body(ax: Any, x: float, y: float, color: str, size: float,
          theme: Theme, zorder: float = 8.0, marker: str = "o") -> float:
    """
    Рисует тело с гало и обводкой
    Args:
        ax: Оси matplotlib
        x: Абсцисса
        y: Ордината
        color: Цвет тела
        size: Базовая площадь маркера
        theme: Оформление
        zorder: Порядок отрисовки
        marker: Форма маркера
    Returns:
        Радиус маркера в пунктах (для раскладки подписей)
    """
    size *= theme.body_scale
    if theme.glow:
        ax.scatter([x], [y], s=size * 8.0, color=color, alpha=0.10,
                   linewidths=0.0, zorder=zorder - 0.2)
        ax.scatter([x], [y], s=size * 2.8, color=color, alpha=0.26,
                   linewidths=0.0, zorder=zorder - 0.1)
    ax.scatter([x], [y], s=size, color=color, marker=marker,
               edgecolors=theme.body_edge, linewidths=0.7, zorder=zorder)
    return float(np.sqrt(size / np.pi))


def _sun(ax: Any, theme: Theme, x: float = 0.0, y: float = 0.0) -> None:
    """
    Рисует Солнце
    Args:
        ax: Оси matplotlib
        theme: Оформление
        x: Абсцисса
        y: Ордината
    Returns:
        None
    """
    if theme.glow:
        colors, sizes, alphas = sun_layers()
        ax.scatter(np.full(len(sizes), x), np.full(len(sizes), y),
                   s=sizes * 0.55, c=colors, alpha=alphas,
                   linewidths=0.0, zorder=7)
    else:
        ax.scatter([x], [y], s=150.0, color="#F2C230",
                   edgecolors="#7A5C00", linewidths=0.8, zorder=8)


def _rings(ax: Any, span: float, naif_id: int) -> None:
    """
    Рисует кольца, если они есть у тела по справочнику
    Args:
        ax: Оси matplotlib
        span: Масштаб кадра, млн км
        naif_id: NAIF ID тела в центре кадра
    Returns:
        None
    """
    if not has_rings(naif_id):
        return
    for mult, alpha, lw in ((1.0, 0.75, 1.9), (0.66, 0.45, 1.1)):
        ax.add_patch(Ellipse((0.0, 0.0), span * 0.20 * mult,
                             span * 0.070 * mult, angle=-18.0,
                             fill=False, edgecolor="#F2D9A0",
                             linewidth=lw, alpha=alpha, zorder=7))


def _tags(ax: Any, theme: Theme, requests: list[LabelRequest],
          obstacles: list[tuple[tuple[float, float], float]],
          colors: dict[int, str]) -> None:
    """
    Раскладывает и рисует подписи тел без наложений
    Args:
        ax: Оси matplotlib
        theme: Оформление
        requests: Запросы на размещение
        obstacles: Маркеры тел как препятствия (точка, радиус в пунктах)
        colors: Цвета подписей по NAIF ID
    Returns:
        None
    """
    if not requests:
        return
    placer = LabelPlacer(ax, theme.tick_size - 0.5, _font(theme))
    placer.measure([req.text for req in requests])
    layout = placer.place(requests, obstacles)
    leaders: list[np.ndarray] = []
    lead_colors: list[Any] = []
    for req in requests:
        place = layout.get(req.key)
        if place is None:
            continue
        color = colors[req.key]
        ax.annotate(
            req.text, xy=req.xy, xytext=place.offset,
            textcoords="offset points", ha=place.ha, va=place.va,
            color=color, fontsize=theme.tick_size - 0.5,
            family=_font(theme), zorder=12,
            bbox=dict(boxstyle="round,pad=0.22",
                      facecolor=theme.panel_face, edgecolor="none",
                      alpha=0.82))
        if place.leader:
            anchor = ax.transData.transform(req.xy)
            tip = ax.transData.transform(req.xy) + np.asarray(
                place.offset) * float(ax.figure.dpi) / 72.0
            start = ax.transData.inverted().transform(anchor)
            end = ax.transData.inverted().transform(tip)
            leaders.append(np.array([start[:2], end[:2]]))
            lead_colors.append(color)
    if leaders:
        rgba = [(*plt.matplotlib.colors.to_rgb(c), 0.55)
                for c in lead_colors]
        ax.add_collection(LineCollection(leaders, colors=rgba,
                                         linewidths=0.7, zorder=11))


def _note(ax: Any, xy: tuple[float, float], text: str, theme: Theme,
          offset: tuple[float, float], color: str | None = None) -> None:
    """
    Добавляет аннотацию с выноской, удерживая ее внутри осей.
    Вызывать после установки границ кадра: направление смещения
    выбирается по итоговому положению точки в осях
    Args:
        ax: Оси matplotlib
        xy: Точка привязки в координатах данных
        text: Текст аннотации
        theme: Оформление
        offset: Смещение текста в пунктах (по X, по Y)
        color: Цвет акцента; None - цвет темы
    Returns:
        None
    """
    accent = color or theme.accent
    fx, fy = ax.transAxes.inverted().transform(
        ax.transData.transform(xy))
    dx, dy = float(offset[0]), float(offset[1])
    if fx > 0.66 and dx > 0.0:
        dx = -dx
    if fx < 0.34 and dx < 0.0:
        dx = -dx
    if fy > 0.72 and dy > 0.0:
        dy = -dy
    if fy < 0.28 and dy < 0.0:
        dy = -dy
    ax.annotate(
        text, xy=xy, xytext=(dx, dy), textcoords="offset points",
        ha="left" if dx >= 0.0 else "right",
        va="bottom" if dy >= 0.0 else "top",
        color=theme.text, fontsize=theme.tick_size, family=_font(theme),
        linespacing=1.45,
        arrowprops=dict(arrowstyle="-", color=accent, linewidth=0.9,
                        shrinkA=2, shrinkB=5),
        bbox=dict(boxstyle="round,pad=0.38", facecolor=theme.panel_face,
                  edgecolor=accent, linewidth=0.9, alpha=0.94),
        annotation_clip=False, zorder=30)


def _info(ax: Any, rows: list[tuple[str, str, str]], theme: Theme,
          panel: InfoPanelConfig,
          loc: tuple[float, float] = (0.02, 0.03)) -> None:
    """
    Рисует плашку параметров с выравниванием по колонкам.
    Вызывать после компоновки: размер плашки в пунктах переводится в доли
    осей по итоговому размеру рамки
    Args:
        ax: Оси matplotlib
        rows: Строки вида (подпись, число, единица)
        theme: Оформление
        panel: Геометрия плашки в пунктах
        loc: Положение левого нижнего угла в долях осей
    Returns:
        None
    """
    sx, sy = _pt_scale(ax)
    row_pt = theme.tick_size * panel.linespacing
    height_pt = 2.0 * panel.pad + len(rows) * row_pt
    x0, y0 = loc
    aspect = float(ax.bbox.height) / max(float(ax.bbox.width), 1.0)
    ax.add_patch(FancyBboxPatch(
        (x0, y0), panel.width * sx, height_pt * sy,
        transform=ax.transAxes, mutation_aspect=aspect,
        boxstyle=f"round,pad=0,rounding_size={6.0 * sx:.6f}",
        facecolor=theme.panel_face,
        edgecolor=theme.accent if theme.glow else theme.spine_color,
        linewidth=0.9, alpha=0.94, zorder=29, clip_on=False))
    top = y0 + (height_pt - panel.pad) * sy
    common = dict(transform=ax.transAxes, va="top",
                  fontsize=theme.tick_size, family=_font(theme),
                  linespacing=panel.linespacing, zorder=30)
    ax.text(x0 + panel.pad * sx, top, "\n".join(r[0] for r in rows),
            ha="left", color=theme.text_dim, **common)
    ax.text(x0 + panel.value_x * sx, top, "\n".join(r[1] for r in rows),
            ha="right", color=theme.text, fontweight="bold", **common)
    ax.text(x0 + panel.unit_x * sx, top, "\n".join(r[2] for r in rows),
            ha="left", color=theme.text_dim, **common)


def _legend(ax: Any, theme: Theme, loc: str = "upper left",
            ncols: int = 1) -> None:
    """
    Оформляет легенду под тему
    Args:
        ax: Оси matplotlib
        theme: Оформление
        loc: Расположение легенды
        ncols: Число колонок
    Returns:
        None
    """
    leg = ax.legend(loc=loc, fontsize=theme.tick_size - 0.5, ncols=ncols,
                    framealpha=0.94, facecolor=theme.panel_face,
                    edgecolor=theme.accent if theme.glow
                    else theme.spine_color,
                    labelcolor=theme.text)
    if leg is not None:
        leg.set_zorder(29)
        for text in leg.get_texts():
            text.set_family(_font(theme))


def _utc(et: float) -> str:
    """
    Форматирует эпоху TDB в строку UTC
    Args:
        et: Эфемеридное время, с TDB
    Returns:
        Строка вида '2029 DEC 17' либо пустая строка при ошибке SPICE
    """
    try:
        return str(spice.et2utc(et, "C", 0))
    except Exception:
        return ""


def _summary(scene: Scene) -> list[tuple[str, str, str]]:
    """
    Собирает строки сводки параметров перелета
    Args:
        scene: Данные траектории
    Returns:
        Список строк вида (подпись, число, единица)
    """
    tof = (scene.t_ca - scene.start_et) / DAY
    target = find(scene.catalog, scene.target_id)
    alt = (scene.periapsis_m - target.radius) / 1e3
    return [
        ("Время перелета", f"{tof:.1f}", "сут"),
        ("Перицентр", f"{scene.periapsis_m / 1e3:.1f}", "км"),
        ("Высота", f"{alt:.1f}", "км"),
        (f"v отн. {name_ru_gen(scene.target_id)}",
         f"{scene.scales.v_rel_m_s / 1e3:.3f}", "км/с"),
    ]


def _layout(fig: Any) -> None:
    """
    Фиксирует компоновку фигуры до установки границ и размещения текста
    Args:
        fig: Фигура matplotlib
    Returns:
        None
    """
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))


def _equal_frame(ax: Any, half_y: float,
                 centre: tuple[float, float] = (0.0, 0.0)
                 ) -> tuple[float, float]:
    """
    Задает равномасштабный кадр, согласованный с формой рамки.
    Полуширина берется из фактического отношения сторон осей, поэтому
    данные и рамка уже согласованы: matplotlib не корректирует границы
    и не выдает предупреждений о конфликте аспекта
    Args:
        ax: Оси matplotlib
        half_y: Желаемая полувысота кадра в координатах данных
        centre: Центр кадра
    Returns:
        Пара (полуширина, полувысота) кадра
    """
    aspect = float(ax.bbox.width) / max(float(ax.bbox.height), 1.0)
    half_x = half_y * aspect
    ax.set_xlim(centre[0] - half_x, centre[0] + half_x)
    ax.set_ylim(centre[1] - half_y, centre[1] + half_y)
    ax.set_aspect("equal", adjustable="box")
    return half_x, half_y


def _save(fig: Any, path: Path, theme: Theme) -> None:
    """
    Сохраняет уже скомпонованную фигуру
    Args:
        fig: Фигура matplotlib
        path: Путь файла
        theme: Оформление
    Returns:
        None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=theme.dpi, facecolor=fig.get_facecolor())
    plt.close(fig)


def _arcs_inside(scene: Scene, ids: tuple[int, ...], times: np.ndarray,
                 half_x: float, half_y: float) -> list[tuple[int, np.ndarray]]:
    """
    Отбирает тела, чьи дуги целиком помещаются в кадр
    Args:
        scene: Данные траектории и настроек
        ids: NAIF ID кандидатов
        times: Моменты времени, с TDB
        half_x: Полуширина кадра, а.е.
        half_y: Полувысота кадра, а.е.
    Returns:
        Список пар (NAIF ID, дуга в а.е.)
    """
    out: list[tuple[int, np.ndarray]] = []
    for bid in ids:
        arc = ecliptic_au(scene.body(bid, times))
        if (float(np.max(np.abs(arc[:, 0]))) <= half_x
                and float(np.max(np.abs(arc[:, 1]))) <= half_y):
            out.append((bid, arc))
    return out


def plot_transfer(scene: Scene, path: Path,
                  theme: str | Theme | None = None) -> None:
    """
    Рисует траекторию перелета в проекции на плоскость эклиптики.
    Кадр строится по траектории аппарата: далекие планеты за горизонтом
    кадра отсекаются, подписи близких тел разводятся раскладчиком
    Args:
        scene: Данные траектории и настроек
        path: Путь сохраняемого PNG
        theme: Оформление; None - из конфигурации
    Returns:
        None
    """
    th = _theme_for(scene, theme)
    cfg = scene.viz.plots
    notes, marks = cfg.notes, cfg.markers
    times = np.linspace(scene.t[0], scene.t[-1], cfg.transfer.samples[0])
    sc = ecliptic_au(scene.spacecraft(times)[:, :3])
    mu_sun = find(scene.catalog, SUN_ID).gm
    title = (f"Перелет {name_ru(scene.departure_id)} - "
             f"{name_ru(scene.target_id)}")
    fig, axes = _canvas(th, title, cfg.transfer.figsize)
    ax = axes[0, 0]
    _style(ax, th, "X, а.е.", "Y, а.е.",
           "Проекция на плоскость эклиптики - эпоха J2000")
    _backdrop(ax, th, scene.viz.animation.seed)
    _layout(fig)
    half_y = float(np.max(np.abs(sc[:, :2]))) * cfg.overview_margin
    half_x, half_y = _equal_frame(ax, half_y)
    visible = _arcs_inside(scene, scene.display.orbits, times,
                           half_x, half_y)
    labels = set(scene.display.labels)
    ranks = _priority(scene)
    colors: dict[int, str] = {}
    obstacles: list[tuple[tuple[float, float], float]] = []
    requests: list[LabelRequest] = []
    for bid, arc in visible:
        color = _body_color_for(th, bid)
        colors[bid] = color
        st0 = scene.ephemeris.state(scene.start_et, bid)
        ellipse = osculating_ellipse(st0[:3], st0[3:], mu_sun, 500)
        if ellipse is not None:
            xy = ecliptic_au(ellipse)
            ax.plot(xy[:, 0], xy[:, 1], color=color,
                    alpha=th.orbit_alpha, lw=0.9, linestyle=":", zorder=2)
        ax.plot(arc[:, 0], arc[:, 1], color=color, alpha=0.9, lw=1.3,
                zorder=4,
                label=name_ru(bid) if bid in labels else None)
    shown = {bid for bid, _ in visible}
    ends: dict[int, np.ndarray] = {bid: arc[-1] for bid, arc in visible}
    for bid in scene.display.bodies:
        end = ecliptic_au(scene.body(bid, times[-1:]))[0]
        if abs(end[0]) > half_x or abs(end[1]) > half_y:
            continue
        ends.setdefault(bid, end)
    for bid, end in ends.items():
        color = colors.get(bid) or _body_color_for(th, bid)
        colors[bid] = color
        radius = _body(ax, end[0], end[1], color, spec(bid).marker, th,
                       zorder=9)
        obstacles.append(((float(end[0]), float(end[1])), radius))
        if bid in labels:
            requests.append(LabelRequest(
                bid, (float(end[0]), float(end[1])), name_ru(bid),
                ranks.get(bid, 9)))
    if th.gradient:
        _gradient(ax, sc[:, :2], th.trajectory_lw, th, zorder=6)
    else:
        _line(ax, sc[:, 0], sc[:, 1], th.trajectory, th.trajectory_lw,
              th, zorder=6)
    ax.plot([], [], color=th.trajectory, lw=th.trajectory_lw, label="КА")
    if scene.viz.display.include_sun:
        _sun(ax, th)
        obstacles.append(((0.0, 0.0), 9.0 * th.body_scale))
    start_r = _body(ax, sc[0, 0], sc[0, 1], th.accent, marks.start, th,
                    zorder=11)
    obstacles.append(((float(sc[0, 0]), float(sc[0, 1])), start_r))
    ca = ecliptic_au(scene.spacecraft(np.array([scene.t_ca]))[:, :3])[0]
    ca_r = _body(ax, ca[0], ca[1], th.warn, marks.periapsis, th,
                 zorder=12, marker="*")
    obstacles.append(((float(ca[0]), float(ca[1])), ca_r))
    _tags(ax, th, requests, obstacles, colors)
    _note(ax, (sc[0, 0], sc[0, 1]),
          f"Старт\n{_utc(scene.start_et)}", th, notes.start, th.accent)
    _note(ax, (ca[0], ca[1]),
          f"Перицентр {scene.periapsis_m / 1e3:.0f} км\n{_utc(scene.t_ca)}",
          th, notes.transfer_periapsis, th.warn)
    _info(ax, _summary(scene), th, cfg.info_panel, (0.02, 0.03))
    _legend(ax, th, "upper right", ncols=1)
    _save(fig, path, th)


def plot_speed(scene: Scene, path: Path,
               theme: str | Theme | None = None) -> None:
    """
    Рисует гелиоцентрическую скорость за полет и у системы цели
    Args:
        scene: Данные траектории и настроек
        path: Путь сохраняемого PNG
        theme: Оформление; None - из конфигурации
    Returns:
        None
    """
    th = _theme_for(scene, theme)
    cfg = scene.viz.plots
    notes = cfg.notes
    half = scene.viz.windows.speed_zoom_tau * scene.scales.tau_s
    primary = name_ru(scene.primary_id)
    primary_gen = name_ru_gen(scene.primary_id)
    times = np.linspace(scene.t[0], scene.t[-1], cfg.speed.samples[0])
    speed = np.linalg.norm(scene.spacecraft(times)[:, 3:], axis=1) / 1e3
    days = scene.days(times)
    ca_day = float(scene.days(np.array([scene.t_ca]))[0])
    fig, axes = _canvas(th, "Гелиоцентрическая скорость аппарата",
                        cfg.speed.figsize, ncols=2)
    for ax in axes[0]:
        _backdrop(ax, th, scene.viz.animation.seed)
    ax = axes[0, 0]
    _style(ax, th, "Сутки от старта", "|v|, км/с", "Весь перелет")
    ax.fill_between(days, speed, speed.min() * 0.9, color=th.trajectory,
                    alpha=th.fill_alpha, zorder=3)
    _line(ax, days, speed, th.trajectory, th.trajectory_lw, th, zorder=6)
    ax.axvline(ca_day, color=th.warn, lw=1.1, linestyle="--", alpha=0.9,
               zorder=5)
    ax.set_xlim(days[0], days[-1])
    ax2 = axes[0, 1]
    _style(ax2, th, "Сутки от старта", "|v|, км/с",
           f"Окрестность {primary_gen} - +/-{half / DAY:.3g} сут")
    win = np.linspace(scene.t_ca - half, scene.t_ca + half,
                      cfg.speed.samples[0])
    v_sc = np.linalg.norm(scene.spacecraft(win)[:, 3:], axis=1) / 1e3
    v_pri = np.linalg.norm(
        np.array([scene.ephemeris.state(float(t), scene.primary_id)[3:]
                  for t in win]), axis=1) / 1e3
    w_days = scene.days(win)
    ax2.fill_between(w_days, v_sc, max(v_pri.min() * 0.95, 0.0),
                     color=th.trajectory, alpha=th.fill_alpha, zorder=3)
    _line(ax2, w_days, v_sc, th.trajectory, th.trajectory_lw, th, zorder=6)
    primary_color = _body_color_for(th, scene.primary_id)
    _line(ax2, w_days, v_pri, primary_color, 1.4, th, zorder=5,
          linestyle="--")
    ax2.plot([], [], color=th.trajectory, lw=th.trajectory_lw, label="КА")
    ax2.plot([], [], color=primary_color, lw=1.4, linestyle="--",
             label=primary)
    ax2.axvline(ca_day, color=th.warn, lw=1.1, linestyle=":",
                label="Сближение", zorder=5)
    ax2.set_xlim(w_days[0], w_days[-1])
    _layout(fig)
    i_max, i_min = int(np.argmax(speed)), int(np.argmin(speed))
    _note(ax, (days[i_max], speed[i_max]),
          f"max {speed[i_max]:.2f} км/с", th, notes.speed_max, th.accent)
    _note(ax, (days[i_min], speed[i_min]),
          f"min {speed[i_min]:.2f} км/с", th, notes.speed_min, th.warn)
    _legend(ax2, th, "upper right")
    _save(fig, path, th)


def plot_distance(scene: Scene, path: Path,
                  theme: str | Theme | None = None) -> None:
    """
    Рисует трехмерное расстояние до цели в логарифмическом масштабе
    Args:
        scene: Данные траектории и настроек
        path: Путь сохраняемого PNG
        theme: Оформление; None - из конфигурации
    Returns:
        None
    """
    th = _theme_for(scene, theme)
    cfg = scene.viz.plots
    n_out, n_zoom, n_tail = cfg.distance.samples
    half = scene.viz.windows.approach_tau * scene.scales.tau_s
    target_name = name_ru(scene.target_id)
    target_gen = name_ru_gen(scene.target_id)
    times = np.concatenate([
        np.linspace(scene.t[0], scene.t_ca - half, n_out),
        np.linspace(scene.t_ca - half, scene.t_ca + half, n_zoom),
        np.linspace(scene.t_ca + half, scene.t[-1], n_tail)])
    dist = scene.distance(scene.target_id, times) / 1e3
    days = scene.days(times)
    target = find(scene.catalog, scene.target_id)
    peri_km = scene.periapsis_m / 1e3
    ca_day = float(scene.days(np.array([scene.t_ca]))[0])
    fig, axes = _canvas(th, f"Расстояние аппарат - {target_name}",
                        cfg.distance.figsize)
    ax = axes[0, 0]
    _style(ax, th, "Сутки от старта", "Расстояние, км",
           "Трехмерное расстояние - логарифмическая шкала")
    _backdrop(ax, th, scene.viz.animation.seed)
    ax.set_yscale("log")
    ax.axvspan(ca_day - half / DAY, ca_day + half / DAY, color=th.warn,
               alpha=0.12 if th.glow else 0.07, zorder=2)
    ax.fill_between(days, dist, peri_km * 0.6, color=th.trajectory,
                    alpha=th.fill_alpha, zorder=3)
    _line(ax, days, dist, th.trajectory, th.trajectory_lw, th, zorder=6)
    ax.axhline(peri_km, color=th.warn, lw=1.3, linestyle="--", zorder=5,
               label=f"Перицентр {peri_km:.1f} км")
    ax.axhline(target.radius / 1e3, color=th.text_dim, lw=1.2,
               linestyle=":", zorder=5,
               label=f"Радиус {target_gen} {target.radius / 1e3:.0f} км")
    _body(ax, ca_day, peri_km, th.warn, cfg.markers.distance_periapsis,
          th, zorder=12, marker="*")
    ax.set_xlim(days[0], days[-1])
    ax.set_ylim(peri_km * 0.55, dist.max() * 2.2)
    _layout(fig)
    _note(ax, (ca_day, peri_km),
          f"{peri_km:.1f} км\nвысота "
          f"{(scene.periapsis_m - target.radius) / 1e3:.0f} км",
          th, cfg.notes.distance_periapsis, th.warn)
    _info(ax, _summary(scene), th, cfg.info_panel, (0.02, 0.04))
    _legend(ax, th, "upper right")
    _save(fig, path, th)


def plot_system(scene: Scene, path: Path,
                theme: str | Theme | None = None) -> None:
    """
    Рисует пролет в системе центрального тела относительно его центра.
    Кадр строится по орбите цели вокруг центрального тела: орбита
    заполняет кадр, подписи разводятся раскладчиком
    Args:
        scene: Данные траектории и настроек
        path: Путь сохраняемого PNG
        theme: Оформление; None - из конфигурации
    Returns:
        None
    """
    th = _theme_for(scene, theme)
    cfg = scene.viz.plots
    half = scene.viz.windows.system_zoom_tau * scene.scales.tau_s
    primary = name_ru(scene.primary_id)
    primary_gen = name_ru_gen(scene.primary_id)
    target_name = name_ru(scene.target_id)
    target_gen = name_ru_gen(scene.target_id)
    win = np.linspace(scene.t_ca - half, scene.t_ca + half,
                      cfg.system.samples[0])
    pri = scene.body(scene.primary_id, win)
    scale = AU / 1e9
    sc_rel = ecliptic_au(scene.spacecraft(win)[:, :3] - pri) * scale
    tgt_rel = ecliptic_au(scene.body(scene.target_id, win) - pri) * scale
    ca_rel = ecliptic_au(
        scene.spacecraft(np.array([scene.t_ca]))[:, :3]
        - scene.body(scene.primary_id, np.array([scene.t_ca]))) * scale
    fig, axes = _canvas(th, f"Пролет в системе {primary_gen}",
                        cfg.system.figsize)
    ax = axes[0, 0]
    _style(ax, th, f"X относительно {primary_gen}, млн км",
           f"Y относительно {primary_gen}, млн км",
           f"Окно +/-{half / DAY:.3g} сут от максимального сближения")
    _backdrop(ax, th, scene.viz.animation.seed)
    _layout(fig)
    orbit = scene.scales.target_orbit_au * AU / 1e9
    span = cfg.system_margin * max(orbit,
                                   float(np.max(np.abs(tgt_rel))))
    _equal_frame(ax, span)
    tgt_color = _body_color_for(th, scene.target_id)
    primary_color = _body_color_for(th, scene.primary_id)
    _line(ax, tgt_rel[:, 0], tgt_rel[:, 1], tgt_color, 1.5, th, zorder=5)
    if th.gradient:
        _gradient(ax, sc_rel[:, :2], th.trajectory_lw, th, zorder=6)
    else:
        _line(ax, sc_rel[:, 0], sc_rel[:, 1], th.trajectory,
              th.trajectory_lw, th, zorder=6)
    ax.plot([], [], color=tgt_color, lw=1.5, label=target_name)
    ax.plot([], [], color=th.trajectory, lw=th.trajectory_lw, label="КА")
    ax.plot([], [], marker="o", color="none",
            markerfacecolor=primary_color, markersize=7, label=primary)
    if th.glow:
        _rings(ax, span, scene.primary_id)
    obstacles: list[tuple[tuple[float, float], float]] = []
    radius = _body(ax, 0.0, 0.0, primary_color, cfg.markers.primary, th,
                   zorder=8)
    obstacles.append(((0.0, 0.0), radius))
    tgt_ca = ecliptic_au(
        scene.body(scene.target_id, np.array([scene.t_ca]))
        - scene.body(scene.primary_id, np.array([scene.t_ca]))) * scale
    radius = _body(ax, tgt_ca[0, 0], tgt_ca[0, 1], tgt_color,
                   cfg.markers.target, th, zorder=10)
    obstacles.append(((float(tgt_ca[0, 0]), float(tgt_ca[0, 1])), radius))
    ca_r = _body(ax, ca_rel[0, 0], ca_rel[0, 1], th.warn,
                 cfg.markers.system_periapsis, th, zorder=12, marker="*")
    obstacles.append(((float(ca_rel[0, 0]), float(ca_rel[0, 1])), ca_r))
    requests = [
        LabelRequest(scene.target_id,
                     (float(tgt_ca[0, 0]), float(tgt_ca[0, 1])),
                     target_name, 0),
        LabelRequest(scene.primary_id, (0.0, 0.0), primary, 1),
    ]
    _tags(ax, th, requests, obstacles,
          {scene.target_id: tgt_color, scene.primary_id: primary_color})
    _note(ax, (ca_rel[0, 0], ca_rel[0, 1]),
          f"Перицентр\n{scene.periapsis_m / 1e3:.0f} км "
          f"от центра {target_gen}",
          th, cfg.notes.system_periapsis, th.warn)
    _info(ax, _summary(scene), th, cfg.info_panel, (0.02, 0.03))
    _legend(ax, th, "upper right")
    _save(fig, path, th)


def make_all(scene: Scene, out_dir: Path | None = None,
             theme: str | Theme | None = None) -> list[Path]:
    """
    Строит все четыре графика в заданном оформлении
    Args:
        scene: Данные траектории и настроек
        out_dir: Каталог для PNG; None - из конфигурации
        theme: Оформление; None - из конфигурации
    Returns:
        Список путей созданных файлов
    """
    cfg = scene.viz.plots
    th = _theme_for(scene, theme)
    base = Path(cfg.out_dir if out_dir is None else out_dir)
    jobs = ((cfg.transfer.filename, plot_transfer),
            (cfg.speed.filename, plot_speed),
            (cfg.distance.filename, plot_distance),
            (cfg.system.filename, plot_system))
    paths: list[Path] = []
    for name, func in jobs:
        path = base / name
        func(scene, path, th)
        paths.append(path)
    return paths
