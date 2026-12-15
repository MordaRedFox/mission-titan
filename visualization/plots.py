"""
Статические графики перелета в двух оформлениях.
Научная тема (science) - светлая. Космическая (cosmic) - темная, со свечением
и туманностью. Геометрия и данные одинаковы, различается только оформление
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import spiceypy as spice
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse, FancyBboxPatch
from dynamics.bodies import find
from .scene import AU, DAY, Scene, ecliptic_au
from .space import (BODY_STYLE, HUD_ACCENT, HUD_DIM, HUD_TEXT, HUD_WARN,
                    SPACE_BLACK, TRAIL_CMAP, make_stars, nebula_image,
                    sun_layers)


_PLANETS = (1, 2, 399, 4, 5, 699)
_NAMES = {1: "Меркурий", 2: "Венера", 399: "Земля", 301: "Луна",
          4: "Марс", 5: "Юпитер", 699: "Сатурн", 606: "Титан"}
_PRINT_BODIES = {
    1: "#8C7853", 2: "#C9A227", 399: "#2E6F9E", 301: "#7F8C8D",
    4: "#A63D2F", 5: "#B07D3B", 699: "#BFA46F", 606: "#C1662F",
}
_INFO_PAD = 9.0
_INFO_VAL_X = 152.0
_INFO_UNIT_X = 159.0
_INFO_W = 196.0
_INFO_LS = 1.60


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
        body_colors: Цвета тел по NAIF ID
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
    body_colors: dict[int, str]
    title_size: float
    label_size: float
    tick_size: float


SCIENCE = Theme(
    name="science", fig_face="#FFFFFF", axes_face="#FFFFFF",
    text="#16202A", text_dim="#5A6672", accent="#1F6FB2",
    warn="#C0392B", trajectory="#B03A2E", trajectory_lw=1.9,
    grid_color="#B8C4CE", grid_alpha=0.45, spine_color="#93A0AB",
    hide_spines=True, orbit_alpha=0.42, body_edge="#FFFFFF",
    body_scale=1.0, glow=False, nebula=False, star_count=0,
    gradient=False, dpi=180, mono=False, panel_face="#FFFFFF",
    fill_alpha=0.12, body_colors=_PRINT_BODIES,
    title_size=13.5, label_size=11.0, tick_size=9.5)
COSMIC = Theme(
    name="cosmic", fig_face="#000000", axes_face=SPACE_BLACK,
    text=HUD_TEXT, text_dim=HUD_DIM, accent=HUD_ACCENT, warn=HUD_WARN,
    trajectory="#00E5FF", trajectory_lw=2.3,
    grid_color="#123048", grid_alpha=0.35, spine_color="#1B3550",
    hide_spines=False, orbit_alpha=0.24, body_edge="#FFFFFF",
    body_scale=1.3, glow=True, nebula=True, star_count=520,
    gradient=True, dpi=170, mono=True, panel_face="#050B16",
    fill_alpha=0.20, body_colors={k: v[0] for k, v in BODY_STYLE.items()},
    title_size=15.5, label_size=11.0, tick_size=9.0)
_THEMES = {"science": SCIENCE, "cosmic": COSMIC}


def get_theme(theme: str | Theme) -> Theme:
    """
    Возвращает объект темы по имени или пропускает готовый объект
    Args:
        theme: Имя темы ('science', 'cosmic') либо объект Theme
    Returns:
        Объект Theme
    Raises:
        ValueError: Если имя темы неизвестно
    """
    if isinstance(theme, Theme):
        return theme
    if theme not in _THEMES:
        raise ValueError(f"Неизвестная тема: {theme}")
    return _THEMES[theme]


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
    Рисует космический фон в координатах осей.
    Привязка к transAxes делает фон независимым от масштаба данных,
    в том числе логарифмического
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
          theme: Theme, zorder: float = 8.0, marker: str = "o") -> None:
    """
    Рисует тело с гало и обводкой
    Args:
        ax: Оси matplotlib
        x: Абсцисса
        y: Ордината
        color: Цвет тела
        size: Площадь маркера
        theme: Оформление
        zorder: Порядок отрисовки
        marker: Форма маркера
    Returns:
        None
    """
    size *= theme.body_scale
    if theme.glow:
        ax.scatter([x], [y], s=size * 8.0, color=color, alpha=0.10,
                   linewidths=0.0, zorder=zorder - 0.2)
        ax.scatter([x], [y], s=size * 2.8, color=color, alpha=0.26,
                   linewidths=0.0, zorder=zorder - 0.1)
    ax.scatter([x], [y], s=size, color=color, marker=marker,
               edgecolors=theme.body_edge, linewidths=0.7, zorder=zorder)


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


def _note(ax: Any, xy: tuple[float, float], text: str, theme: Theme,
          offset: tuple[float, float], color: str | None = None) -> None:
    """
    Добавляет аннотацию с выноской, удерживая ее внутри осей.
    Смещение задается в пунктах и не зависит от масштаба данных.
    Если точка привязки стоит у края кадра, направление смещения
    разворачивается внутрь, чтобы текст не выходил за оси и не
    накладывался на заголовок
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
          loc: tuple[float, float] = (0.02, 0.03)) -> None:
    """
    Рисует плашку параметров с выравниванием по колонкам.
    Подписи, числа и единицы рисуются тремя отдельными блоками с одним
    кеглем и одним межстрочным интервалом. Числа прижаты вправо по общей
    оси, поэтому разряды стоят друг под другом независимо от того,
    моноширинный шрифт или пропорциональный.
    Args:
        ax: Оси matplotlib
        rows: Строки вида (подпись, число, единица)
        theme: Оформление
        loc: Положение левого нижнего угла в долях осей
    Returns:
        None
    """
    sx, sy = _pt_scale(ax)
    row_pt = theme.tick_size * _INFO_LS
    height_pt = 2.0 * _INFO_PAD + len(rows) * row_pt
    x0, y0 = loc
    aspect = float(ax.bbox.height) / max(float(ax.bbox.width), 1.0)
    ax.add_patch(FancyBboxPatch(
        (x0, y0), _INFO_W * sx, height_pt * sy,
        transform=ax.transAxes, mutation_aspect=aspect,
        boxstyle=f"round,pad=0,rounding_size={6.0 * sx:.6f}",
        facecolor=theme.panel_face,
        edgecolor=theme.accent if theme.glow else theme.spine_color,
        linewidth=0.9, alpha=0.94, zorder=29, clip_on=False))
    top = y0 + (height_pt - _INFO_PAD) * sy
    common = dict(transform=ax.transAxes, va="top",
                  fontsize=theme.tick_size, family=_font(theme),
                  linespacing=_INFO_LS, zorder=30)
    ax.text(x0 + _INFO_PAD * sx, top,
            "\n".join(r[0] for r in rows),
            ha="left", color=theme.text_dim, **common)
    ax.text(x0 + _INFO_VAL_X * sx, top,
            "\n".join(r[1] for r in rows),
            ha="right", color=theme.text, fontweight="bold", **common)
    ax.text(x0 + _INFO_UNIT_X * sx, top,
            "\n".join(r[2] for r in rows),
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
    st = scene.spacecraft(np.array([scene.t_ca]))[0]
    titan = scene.ephemeris.state(scene.t_ca, scene.target_id)
    v_rel = float(np.linalg.norm(st[3:] - titan[3:])) / 1e3
    tof = (scene.t_ca - scene.start_et) / DAY
    target = find(scene.catalog, scene.target_id)
    alt = (scene.periapsis_m - target.radius) / 1e3
    return [
        ("Время перелета", f"{tof:.1f}", "сут"),
        ("Перицентр", f"{scene.periapsis_m / 1e3:.1f}", "км"),
        ("Высота", f"{alt:.1f}", "км"),
        ("v отн. Титана", f"{v_rel:.3f}", "км/с"),
    ]


def _save(fig: Any, path: Path, theme: Theme) -> None:
    """
    Сохраняет фигуру с компоновкой и фоном темы
    Args:
        fig: Фигура matplotlib
        path: Путь файла
        theme: Оформление
    Returns:
        None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(path, dpi=theme.dpi, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_transfer(scene: Scene, path: Path,
                  theme: str | Theme = SCIENCE) -> None:
    """
    Рисует траекторию перелета в проекции на плоскость эклиптики
    Args:
        scene: Данные траектории и эфемерид
        path: Путь сохраняемого PNG
        theme: Оформление: 'science' или 'cosmic'
    Returns:
        None
    """
    th = get_theme(theme)
    times = np.linspace(scene.t[0], scene.t[-1], 1600)
    sc = ecliptic_au(scene.spacecraft(times)[:, :3])
    mu_sun = find(scene.catalog, 10).gm
    fig, axes = _canvas(th, "Перелет Луна – Титан", (11.5, 8.6))
    ax = axes[0, 0]
    _style(ax, th, "X, а.е.", "Y, а.е.",
           "Проекция на плоскость эклиптики · эпоха J2000")
    _backdrop(ax, th)
    for bid in _PLANETS:
        color = th.body_colors[bid]
        st0 = scene.ephemeris.state(scene.start_et, bid)
        ellipse = osculating_ellipse(st0[:3], st0[3:], mu_sun, 500)
        if ellipse is not None:
            xy = ecliptic_au(ellipse)
            ax.plot(xy[:, 0], xy[:, 1], color=color,
                    alpha=th.orbit_alpha, lw=0.9, linestyle=":", zorder=2)
        arc = ecliptic_au(scene.body(bid, times))
        ax.plot(arc[:, 0], arc[:, 1], color=color, alpha=0.9, lw=1.3,
                zorder=4, label=_NAMES[bid])
        _body(ax, arc[-1, 0], arc[-1, 1], color, 52.0, th, zorder=9)
        ax.text(arc[-1, 0] + 0.30, arc[-1, 1] + 0.30, _NAMES[bid],
                color=color, fontsize=th.tick_size - 0.5,
                family=_font(th), zorder=10)
    if th.gradient:
        _gradient(ax, sc[:, :2], th.trajectory_lw, th, zorder=6)
    else:
        _line(ax, sc[:, 0], sc[:, 1], th.trajectory, th.trajectory_lw,
              th, zorder=6)
    ax.plot([], [], color=th.trajectory, lw=th.trajectory_lw, label="КА")
    _sun(ax, th)
    _body(ax, sc[0, 0], sc[0, 1], th.accent, 70.0, th, zorder=11)
    ca = ecliptic_au(scene.spacecraft(np.array([scene.t_ca]))[:, :3])[0]
    _body(ax, ca[0], ca[1], th.warn, 210.0, th, zorder=12, marker="*")
    _note(ax, (sc[0, 0], sc[0, 1]),
          f"Старт\n{_utc(scene.start_et)}", th, (18.0, -30.0), th.accent)
    _note(ax, (ca[0], ca[1]),
          f"Перицентр {scene.periapsis_m / 1e3:.0f} км\n{_utc(scene.t_ca)}",
          th, (-70.0, -34.0), th.warn)
    _info(ax, _summary(scene), th, (0.02, 0.03))
    _legend(ax, th, "upper right", ncols=1)
    ax.set_aspect("equal")
    limit = float(np.max(np.abs(sc))) * 1.18
    ax.set_xlim(-limit * 1.15, limit * 1.15)
    ax.set_ylim(-limit, limit)
    _save(fig, path, th)


def plot_speed(scene: Scene, path: Path,
               theme: str | Theme = SCIENCE) -> None:
    """
    Рисует гелиоцентрическую скорость за полет и у системы Сатурна
    Args:
        scene: Данные траектории и эфемерид
        path: Путь сохраняемого PNG
        theme: Оформление: 'science' или 'cosmic'
    Returns:
        None
    """
    th = get_theme(theme)
    times = np.linspace(scene.t[0], scene.t[-1], 3000)
    speed = np.linalg.norm(scene.spacecraft(times)[:, 3:], axis=1) / 1e3
    days = scene.days(times)
    ca_day = float(scene.days(np.array([scene.t_ca]))[0])
    fig, axes = _canvas(th, "Гелиоцентрическая скорость аппарата",
                        (14.0, 5.6), ncols=2)
    for ax in axes[0]:
        _backdrop(ax, th)
    ax = axes[0, 0]
    _style(ax, th, "Сутки от старта", "|v|, км/с", "Весь перелет")
    ax.fill_between(days, speed, speed.min() * 0.9, color=th.trajectory,
                    alpha=th.fill_alpha, zorder=3)
    _line(ax, days, speed, th.trajectory, th.trajectory_lw, th, zorder=6)
    ax.axvline(ca_day, color=th.warn, lw=1.1, linestyle="--", alpha=0.9,
               zorder=5)
    i_max, i_min = int(np.argmax(speed)), int(np.argmin(speed))
    _note(ax, (days[i_max], speed[i_max]),
          f"max {speed[i_max]:.2f} км/с", th, (16.0, -14.0), th.accent)
    _note(ax, (days[i_min], speed[i_min]),
          f"min {speed[i_min]:.2f} км/с", th, (-16.0, 14.0), th.warn)
    ax.set_xlim(days[0], days[-1])
    ax = axes[0, 1]
    _style(ax, th, "Сутки от старта", "|v|, км/с",
           "Окрестность системы Сатурна · ±5 суток")
    win = np.linspace(scene.t_ca - 5 * DAY, scene.t_ca + 5 * DAY, 2200)
    v_sc = np.linalg.norm(scene.spacecraft(win)[:, 3:], axis=1) / 1e3
    v_sat = np.linalg.norm(
        np.array([scene.ephemeris.state(float(t), scene.primary_id)[3:]
                  for t in win]), axis=1) / 1e3
    w_days = scene.days(win)
    ax.fill_between(w_days, v_sc, v_sat.min() * 0.95,
                    color=th.trajectory, alpha=th.fill_alpha, zorder=3)
    _line(ax, w_days, v_sc, th.trajectory, th.trajectory_lw, th, zorder=6)
    _line(ax, w_days, v_sat, th.body_colors[699], 1.4, th, zorder=5,
          linestyle="--")
    ax.plot([], [], color=th.trajectory, lw=th.trajectory_lw, label="КА")
    ax.plot([], [], color=th.body_colors[699], lw=1.4, linestyle="--",
            label="Сатурн")
    ax.axvline(ca_day, color=th.warn, lw=1.1, linestyle=":",
               label="Сближение", zorder=5)
    _legend(ax, th, "upper right")
    ax.set_xlim(w_days[0], w_days[-1])
    _save(fig, path, th)


def plot_distance(scene: Scene, path: Path,
                  theme: str | Theme = SCIENCE) -> None:
    """
    Рисует трехмерное расстояние до Титана в логарифмическом масштабе
    Args:
        scene: Данные траектории и эфемерид
        path: Путь сохраняемого PNG
        theme: Оформление: 'science' или 'cosmic'
    Returns:
        None
    """
    th = get_theme(theme)
    times = np.concatenate([
        np.linspace(scene.t[0], scene.t_ca - 2 * DAY, 2200),
        np.linspace(scene.t_ca - 2 * DAY, scene.t_ca + 2 * DAY, 2600),
        np.linspace(scene.t_ca + 2 * DAY, scene.t[-1], 500)])
    dist = scene.distance(scene.target_id, times) / 1e3
    days = scene.days(times)
    target = find(scene.catalog, scene.target_id)
    peri_km = scene.periapsis_m / 1e3
    ca_day = float(scene.days(np.array([scene.t_ca]))[0])
    fig, axes = _canvas(th, "Расстояние аппарат – Титан", (11.5, 7.0))
    ax = axes[0, 0]
    _style(ax, th, "Сутки от старта", "Расстояние, км",
           "Трехмерное расстояние · логарифмическая шкала")
    _backdrop(ax, th)
    ax.set_yscale("log")
    ax.axvspan(ca_day - 2.0, ca_day + 2.0, color=th.warn,
               alpha=0.12 if th.glow else 0.07, zorder=2)
    ax.fill_between(days, dist, peri_km * 0.6, color=th.trajectory,
                    alpha=th.fill_alpha, zorder=3)
    _line(ax, days, dist, th.trajectory, th.trajectory_lw, th, zorder=6)
    ax.axhline(peri_km, color=th.warn, lw=1.3, linestyle="--", zorder=5,
               label=f"Перицентр {peri_km:.1f} км")
    ax.axhline(target.radius / 1e3, color=th.text_dim, lw=1.2,
               linestyle=":", zorder=5,
               label=f"Поверхность Титана {target.radius / 1e3:.0f} км")
    _body(ax, ca_day, peri_km, th.warn, 190.0, th, zorder=12, marker="*")
    _note(ax, (ca_day, peri_km),
          f"{peri_km:.1f} км\nвысота "
          f"{(scene.periapsis_m - target.radius) / 1e3:.0f} км",
          th, (-18.0, 20.0), th.warn)
    _info(ax, _summary(scene), th, (0.02, 0.04))
    _legend(ax, th, "upper right")
    ax.set_xlim(days[0], days[-1])
    ax.set_ylim(peri_km * 0.55, dist.max() * 2.2)
    _save(fig, path, th)


def plot_saturn_system(scene: Scene, path: Path,
                       theme: str | Theme = SCIENCE) -> None:
    """
    Рисует пролет в системе Сатурна относительно его центра
    Args:
        scene: Данные траектории и эфемерид
        path: Путь сохраняемого PNG
        theme: Оформление: 'science' или 'cosmic'
    Returns:
        None
    """
    th = get_theme(theme)
    win = np.linspace(scene.t_ca - 8 * DAY, scene.t_ca + 8 * DAY, 3200)
    sat = scene.body(scene.primary_id, win)
    scale = AU / 1e9
    sc_rel = ecliptic_au(scene.spacecraft(win)[:, :3] - sat) * scale
    titan_rel = ecliptic_au(scene.body(scene.target_id, win) - sat) * scale
    ca_rel = ecliptic_au(
        scene.spacecraft(np.array([scene.t_ca]))[:, :3]
        - scene.body(scene.primary_id, np.array([scene.t_ca]))) * scale
    fig, axes = _canvas(th, "Пролет в системе Сатурна", (10.5, 8.6))
    ax = axes[0, 0]
    _style(ax, th, "X относительно Сатурна, млн км",
           "Y относительно Сатурна, млн км",
           "Окно ±8 суток от максимального сближения")
    _backdrop(ax, th)
    _line(ax, titan_rel[:, 0], titan_rel[:, 1], th.body_colors[606],
          1.5, th, zorder=5)
    if th.gradient:
        _gradient(ax, sc_rel[:, :2], th.trajectory_lw, th, zorder=6)
    else:
        _line(ax, sc_rel[:, 0], sc_rel[:, 1], th.trajectory,
              th.trajectory_lw, th, zorder=6)
    ax.plot([], [], color=th.body_colors[606], lw=1.5, label="Титан")
    ax.plot([], [], color=th.trajectory, lw=th.trajectory_lw, label="КА")
    span = float(np.max(np.abs(np.vstack([sc_rel, titan_rel])))) * 1.15
    if th.glow:
        for mult, alpha, lw in ((1.0, 0.75, 1.9), (0.66, 0.45, 1.1)):
            ax.add_patch(Ellipse((0.0, 0.0), span * 0.20 * mult,
                                 span * 0.070 * mult, angle=-18.0,
                                 fill=False, edgecolor="#F2D9A0",
                                 linewidth=lw, alpha=alpha, zorder=7))
    _body(ax, 0.0, 0.0, th.body_colors[699], 200.0, th, zorder=8)
    ax.text(span * 0.055, span * 0.055, "Сатурн",
            color=th.body_colors[699], fontsize=th.tick_size,
            family=_font(th), zorder=10)
    titan_ca = ecliptic_au(
        scene.body(scene.target_id, np.array([scene.t_ca]))
        - scene.body(scene.primary_id, np.array([scene.t_ca]))) * scale
    _body(ax, titan_ca[0, 0], titan_ca[0, 1], th.body_colors[606],
          90.0, th, zorder=10)
    _body(ax, ca_rel[0, 0], ca_rel[0, 1], th.warn, 230.0, th,
          zorder=12, marker="*")
    _note(ax, (ca_rel[0, 0], ca_rel[0, 1]),
          f"Перицентр\n{scene.periapsis_m / 1e3:.0f} км от центра Титана",
          th, (20.0, -20.0), th.warn)
    _info(ax, _summary(scene), th, (0.02, 0.03))
    _legend(ax, th, "upper right")
    ax.set_aspect("equal")
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    _save(fig, path, th)


def make_all(scene: Scene, out_dir: Path,
             theme: str | Theme = SCIENCE) -> list[Path]:
    """
    Строит все четыре графика в заданном оформлении
    Args:
        scene: Данные траектории и эфемерид
        out_dir: Каталог для сохранения PNG
        theme: Оформление: 'science' или 'cosmic'
    Returns:
        Список путей созданных файлов
    """
    th = get_theme(theme)
    out_dir = Path(out_dir)
    jobs = (("transfer_ecliptic.png", plot_transfer),
            ("speed_profile.png", plot_speed),
            ("titan_distance.png", plot_distance),
            ("saturn_system.png", plot_saturn_system))
    paths: list[Path] = []
    for name, func in jobs:
        path = out_dir / name
        func(scene, path, th)
        paths.append(path)
    return paths
