"""
Интерактивная 2D-анимация перелета с навигацией по сцене.
Все списки тел, масштабы видов, окна кадров, геометрия табло и пороги
приходят из конфигурации отображения (Scene.viz) и производной геометрии
(Scene.scales).
Подписи тел раскладываются один раз при инициализации: смещение каждой
подписи от своего тела заморожено в пунктах и дальше не пересчитывается,
поэтому при проигрывании и зуме ничего не перескакивает
"""

import time
from pathlib import Path
from typing import Any, Iterator
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import (Circle, Ellipse, FancyBboxPatch, Polygon,
                                Rectangle)
from core.catalog import SUN_ID, has_rings, name_ru, spec
from core.config import VIEW_NAMES
from dynamics.bodies import find
from .labels import LabelPlacement, LabelPlacer, LabelRequest
from .scene import AU, DAY, Scene, ecliptic_au
from .plots import osculating_ellipse
from .space import (HUD_ACCENT, HUD_DIM, HUD_TEXT, HUD_WARN, RING_COLOR,
                    SPACE_BLACK, VOID_EDGE, body_core_color,
                    body_glow_color, make_stars, nebula_image, sun_layers)


_HULL: np.ndarray = np.array(
    [[1.20, 0.0], [-0.55, 0.60], [-0.18, 0.0], [-0.55, -0.60]])
_PANELS: np.ndarray = np.array([[[0.05, 0.34], [0.05, 1.02]],
                                [[0.05, -0.34], [0.05, -1.02]]])
_BANDS: tuple[tuple[str, float, float], ...] = (
    ("#7A1FA2", 0.35, 1.2), ("#FF2D95", 0.62, 1.9),
          ("#7FF3FF", 0.95, 2.6))
_LABEL_FS: float = 7.0


def frame_times(scene: Scene, n_frames: int | None = None,
                cruise_fraction: float | None = None,
                approach_fraction: float | None = None) -> np.ndarray:
    """
    Строит трехуровневую сетку кадров: крейсер, подход, пролет.
    Окна подхода и пролета задаются множителями масштаба пролета
    tau = r_peri / v_rel, поэтому переносятся на любую миссию
    Args:
        scene: Данные траектории и настроек
        n_frames: Общее число кадров; None - из конфигурации
        cruise_fraction: Доля кадров крейсера; None - из конфигурации
        approach_fraction: Доля кадров подхода; None - из конфигурации
    Returns:
        Возрастающий массив моментов времени, с TDB
    """
    anim = scene.viz.animation
    win = scene.viz.windows
    total = int(anim.frames if n_frames is None else n_frames)
    f_cruise = float(anim.cruise_fraction if cruise_fraction is None
                     else cruise_fraction)
    f_appr = float(anim.approach_fraction if approach_fraction is None
                   else approach_fraction)
    approach = win.approach_tau * scene.scales.tau_s
    flyby = win.flyby_tau * scene.scales.tau_s
    t0, t1 = float(scene.t[0]), float(scene.t[-1])
    ca = float(scene.t_ca)
    a_lo = max(t0, ca - approach)
    a_hi = min(t1, ca + approach)
    f_lo = max(a_lo, ca - flyby)
    f_hi = min(a_hi, ca + flyby)
    n_cruise = max(2, int(total * f_cruise))
    n_appr = max(2, int(total * f_appr))
    n_fly = max(2, total - n_cruise - n_appr)
    cruise = np.concatenate([
        np.linspace(t0, a_lo, n_cruise // 2, endpoint=False),
        np.linspace(a_hi, t1, n_cruise - n_cruise // 2)])
    approach_grid = np.concatenate([
        np.linspace(a_lo, f_lo, n_appr // 2, endpoint=False),
        np.linspace(f_hi, a_hi, n_appr - n_appr // 2)])
    flyby_grid = np.linspace(f_lo, f_hi, n_fly)
    return np.unique(np.concatenate([cruise, approach_grid, flyby_grid]))


class SparkPool:
    """
    Пул частиц двигателя с переиспользованием слотов
    """

    def __init__(self, capacity: int, seed: int = 3) -> None:
        """
        Выделяет буферы частиц
        Args:
            capacity: Максимальное число живых частиц
            seed: Зерно генератора
        Returns:
            None
        """
        self._rng = np.random.default_rng(seed)
        self.pos = np.zeros((capacity, 2))
        self._vel = np.zeros((capacity, 2))
        self._life = np.zeros(capacity)
        self._span = np.ones(capacity)
        self._cursor = 0

    def emit(self, origin: np.ndarray, heading: float, count: int,
             scale: float) -> None:
        """
        Выпускает частицы назад вдоль курса зонда
        Args:
            origin: Точка выпуска, а.е.
            heading: Курс зонда, рад
            count: Число выпускаемых частиц
            scale: Пространственный масштаб текущего кадра, а.е.
        Returns:
            None
        """
        back = heading + np.pi
        for _ in range(count):
            i = self._cursor % len(self._life)
            self._cursor += 1
            angle = back + self._rng.normal(0.0, 0.42)
            speed = scale * self._rng.uniform(0.004, 0.013)
            self.pos[i] = origin
            self._vel[i] = [speed * np.cos(angle), speed * np.sin(angle)]
            self._span[i] = self._rng.uniform(12.0, 22.0)
            self._life[i] = self._span[i]

    def step(self) -> None:
        """
        Продвигает частицы на один кадр и гасит истекшие
        Returns:
            None
        """
        self.pos += self._vel
        self._vel *= 0.955
        self._life = np.maximum(self._life - 1.0, 0.0)

    def render(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Готовит массивы для отображения частиц
        Returns:
            Кортеж (положения (n, 2), площади (n,), прозрачности (n,))
        """
        frac = self._life / self._span
        return self.pos, 24.0 * frac ** 1.4, 0.85 * frac ** 1.2


def _au_per_point(ax: Any, fig: Any) -> float:
    """
    Вычисляет, сколько а.е. приходится на пункт при текущем виде
    Args:
        ax: Оси matplotlib
        fig: Фигура matplotlib
    Returns:
        Масштаб а.е. на пункт; 0 при вырожденном преобразовании
    """
    p0 = ax.transData.transform((0.0, 0.0))
    p1 = ax.transData.transform((1.0, 0.0))
    px = abs(float(p1[0] - p0[0]))
    return (72.0 / fig.dpi) / px if px > 1e-9 else 0.0


def _marker_sizes(radii: np.ndarray, fallback: np.ndarray,
                  apt: float, cap: float) -> np.ndarray:
    """
    Площади маркеров тел по физическим радиусам и масштабу кадра
    Args:
        radii: Радиусы тел, а.е.
        fallback: Базовые площади маркеров, пункты^2
        apt: Масштаб а.е. на пункт
        cap: Потолок площади маркера, пункты^2
    Returns:
        Массив площадей маркеров, пункты^2
    """
    radius_pt = radii / max(apt, 1e-18)
    return np.clip(np.pi * radius_pt ** 2, fallback * 0.35, cap)


def _group(value: float) -> str:
    """
    Форматирует целое с пробелами между разрядами
    Args:
        value: Число
    Returns:
        Строка с пробелами-разделителями
    """
    return f"{value:,.0f}".replace(",", " ")


def _dist_parts(km: float) -> tuple[str, str]:
    """
    Разбирает расстояние на число и единицу для табло
    Args:
        km: Расстояние, км
    Returns:
        Пара (число, единица)
    """
    if km >= 1.0e6:
        return f"{km / 1e6:.3f}", "млн км"
    if km >= 1.0e4:
        return _group(km), "км"
    return f"{km:.1f}", "км"


def _span_parts(au: float) -> tuple[str, str]:
    """
    Разбирает ширину кадра на число и единицу
    Args:
        au: Ширина кадра, а.е.
    Returns:
        Пара (число, единица)
    """
    if au >= 0.1:
        return f"{au:.2f}", "а.е."
    km = au * AU / 1e3
    if km >= 1.0e6:
        return f"{km / 1e6:.2f}", "млн км"
    return f"{km / 1e3:.1f}", "тыс. км"


def _zoom_parts(factor: float) -> tuple[str, str]:
    """
    Разбирает кратность увеличения на число и единицу
    Args:
        factor: Кратность увеличения относительно обзора
    Returns:
        Пара (число, единица)
    """
    if factor >= 100.0:
        return _group(factor), "x"
    return f"{factor:.1f}", "x"


def _nice_length(value: float) -> float:
    """
    Округляет длину масштабной линейки до 1, 2 или 5 порядков
    Args:
        value: Исходная длина, а.е.
    Returns:
        Округленная длина, а.е.
    """
    if value <= 0.0:
        return 1.0
    decade = 10.0 ** np.floor(np.log10(value))
    mant = value / decade
    step = 1.0 if mant < 1.5 else (2.0 if mant < 3.5 else 5.0)
    return float(step * decade)


def _fmt_au(value: float) -> str:
    """
    Форматирует расстояние в а.е., млн км или тыс. км
    Args:
        value: Расстояние, а.е.
    Returns:
        Строка с числом и единицей
    """
    km = value * AU / 1e3
    if value >= 0.1:
        return f"{value:.3g} а.е."
    if km >= 1e6:
        return f"{km / 1e6:.3g} млн км"
    return f"{km:,.0f} тыс. км".replace(",", " ")


def _spikes(xy: np.ndarray, sizes: np.ndarray, length: float,
            n_bright: int = 8) -> list[np.ndarray]:
    """
    Строит дифракционные лучи для ярчайших звезд
    Args:
        xy: Положения звезд, (n, 2), а.е.
        sizes: Площади маркеров, (n,)
        length: Базовая длина луча, а.е.
        n_bright: Сколько звезд получает лучи
    Returns:
        Список отрезков для LineCollection
    """
    if len(sizes) == 0:
        return []
    order = np.argsort(sizes)[-n_bright:]
    out: list[np.ndarray] = []
    for i in order:
        x, y = xy[i]
        arm = length * float(np.sqrt(sizes[i]))
        out.append(np.array([[x - arm, y], [x + arm, y]]))
        out.append(np.array([[x, y - arm], [x, y + arm]]))
    return out


def _presets(scene: Scene, overview: float
             ) -> tuple[tuple[str, str, str, float], ...]:
    """
    Строит пресеты видов из геометрии миссии и множителей конфига
    Args:
        scene: Данные траектории и настроек
        overview: Полувысота обзорного вида, а.е.
    Returns:
        Кортеж (клавиша, подпись, режим, полувысота в а.е.)
    """
    views = scene.viz.views
    sc = scene.scales
    primary = min(views.primary_orbit_factor * sc.target_orbit_au,
                  views.primary_max_fraction * overview)
    target = views.target_radius_factor * sc.target_radius_au
    return (
        ("1", "ОБЗОР", "overview", overview),
        ("2", "ВНУТРЕННИЕ", "inner", views.inner_au),
        ("3", name_ru(scene.primary_id).upper(), "primary", primary),
        ("4", name_ru(scene.target_id).upper(), "target", target),
    )


def animate(scene: Scene, n_frames: int | None = None,
            interval_ms: int | None = None, save_path: Path | None = None,
            fps: int | None = None, stars: int | None = None,
            nebula: bool | None = None, trail: bool | None = None,
            glow: bool | None = None, labels: bool | None = None,
            sparks: bool | None = None, twinkle: int | None = None,
            seed: int | None = None, dpi: int | None = None,
            blit: bool | None = None, view: str | None = None,
            speed: float | None = None, autopause: bool | None = None,
            figsize: tuple[float, float] | None = None) -> FuncAnimation:
    """
    Создает интерактивную 2D-анимацию перелета.
    Навигация: колесо - зум к курсору, перетаскивание - панорама,
    1-4 - пресеты, F - следование, 0 - сброс вида. Проигрывание:
    пробел, R, стрелки, +/-, A - автопауза, T, G, L, P, S
    Args:
        scene: Данные траектории и настроек
        n_frames: Число кадров; None - из конфигурации
        interval_ms: Интервал между кадрами, мс; None - из конфигурации
        save_path: Путь GIF; None - интерактивный показ
        fps: Частота кадров при сохранении; None - из конфигурации
        stars: Число звезд фона; None - из конфигурации
        nebula: Рисовать туманность; None - из конфигурации
        trail: Рисовать хвост зонда; None - из конфигурации
        glow: Рисовать свечение тел; None - из конфигурации
        labels: Подписывать тела; None - из конфигурации
        sparks: Включить частицы двигателя; None - из конфигурации
        twinkle: Число мерцающих звезд; None - из конфигурации
        seed: Зерно генератора фона; None - из конфигурации
        dpi: Разрешение фигуры; None - из конфигурации
        blit: Использовать блиттинг; None - из конфигурации
        view: Начальный вид камеры; None - из конфигурации
        speed: Темп проигрывания; None - из конфигурации
        autopause: Остановка на сближении; None - из конфигурации
        figsize: Размер фигуры; None - из конфигурации
    Returns:
        Объект FuncAnimation
    """
    anim = scene.viz.animation
    views = scene.viz.views
    win = scene.viz.windows
    hud = anim.hud
    geo = scene.scales
    n_frames = int(anim.frames if n_frames is None else n_frames)
    interval_ms = int(anim.interval_ms if interval_ms is None
                      else interval_ms)
    fps = int(anim.fps if fps is None else fps)
    stars = int(anim.stars if stars is None else stars)
    twinkle = int(anim.twinkle if twinkle is None else twinkle)
    seed = int(anim.seed if seed is None else seed)
    dpi = int(anim.dpi if dpi is None else dpi)
    speed = float(anim.speed if speed is None else speed)
    figsize = tuple(anim.figsize if figsize is None else figsize)
    nebula = anim.nebula if nebula is None else nebula
    trail = anim.trail if trail is None else trail
    glow = anim.glow if glow is None else glow
    labels = anim.labels if labels is None else labels
    sparks = anim.sparks if sparks is None else sparks
    blit = anim.blit if blit is None else blit
    autopause = anim.autopause if autopause is None else autopause
    view = anim.view if view is None else view
    if view not in VIEW_NAMES:
        view = "overview"
    bodies = tuple(scene.display.bodies)
    labelled = tuple(b for b in scene.display.labels if b in bodies)
    index = {b: k for k, b in enumerate(bodies)}
    idx_target = index[scene.target_id]
    idx_primary = index.get(scene.primary_id)
    roles = (scene.target_id, scene.primary_id, scene.departure_id)
    ranks = {b: roles.index(b) if b in roles else len(roles)
             for b in bodies}
    times = frame_times(scene, n_frames)
    states = scene.spacecraft(times)
    sc = ecliptic_au(states[:, :3])
    speed_kms = np.linalg.norm(states[:, 3:], axis=1) / 1e3
    tracks = {b: ecliptic_au(scene.body(b, times)) for b in bodies}
    dist_km = scene.distance(scene.target_id, times) / 1e3
    dist_au = dist_km * 1e3 / AU
    days = scene.days(times)
    mu_sun = find(scene.catalog, SUN_ID).gm
    radii_arr = np.array([find(scene.catalog, b).radius / AU
                          for b in bodies])
    total = len(times)
    idx_ca = int(np.argmin(dist_km))
    overview = views.overview_margin * geo.overview_au
    presets = _presets(scene, overview)
    vmin = views.zoom_min_radius_factor * geo.target_radius_au
    vmax = views.zoom_max_factor * overview
    follow_min = views.follow_min_radius_factor * geo.target_radius_au
    follow_max = views.follow_max_fraction * overview
    near_km = win.near_radius_factor * geo.target_radius_au * AU / 1e3
    dep_up = name_ru(scene.departure_id).upper()
    tgt_up = name_ru(scene.target_id).upper()
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    if save_path is not None:
        fig.set_dpi(min(dpi, 80))
    fig.patch.set_facecolor(VOID_EDGE)
    ax.set_facecolor(SPACE_BLACK)
    for spine in ax.spines.values():
        spine.set_color("#1B3550")
    ax.tick_params(colors=HUD_DIM, labelsize=8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X, а.е.", color=HUD_DIM, fontsize=9)
    ax.set_ylabel("Y, а.е.", color=HUD_DIM, fontsize=9)
    ax.grid(True, color="#123048", alpha=0.30, linestyle=":", linewidth=0.6)
    fig.suptitle(f"МИССИЯ  {dep_up} -> {tgt_up}", color=HUD_TEXT,
                 fontsize=16, fontweight="bold", y=0.972)
    ax.set_title("Проекция на плоскость эклиптики J2000",
                 color=HUD_DIM, fontsize=9, pad=8)
    fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.95))
    aspect = float(ax.bbox.width) / max(float(ax.bbox.height), 1.0)
    target = {"cx": 0.0, "cy": 0.0, "h": overview}
    cur = dict(target)
    applied = {"cx": np.nan, "cy": np.nan, "h": np.nan, "aspect": np.nan}
    use_blit = bool(blit) and save_path is None
    anim_ref: dict[str, Any] = {"obj": None}
    # Статичный слой
    nebula_img = None
    if nebula:
        nebula_img = ax.imshow(
            nebula_image(size=anim.nebula_size, seed=seed), origin="lower",
            extent=(-overview * aspect, overview * aspect,
                    -overview, overview),
            interpolation="bilinear", zorder=0, aspect="auto")
    field = make_stars(stars, (0.0, 1.0), (0.0, 1.0), seed=seed + 4)
    star_norm = field.xy
    star_sc = ax.scatter(np.zeros(len(star_norm)), np.zeros(len(star_norm)),
                         s=field.sizes, c=field.colors, alpha=field.alphas,
                         linewidths=0.0, zorder=1)
    spike_lc = LineCollection([], colors=[(0.85, 0.93, 1.0, 0.20)],
                              linewidths=0.6, zorder=2)
    ax.add_collection(spike_lc)
    for body_id in scene.display.orbits:
        state0 = scene.ephemeris.state(scene.start_et, body_id)
        ellipse = osculating_ellipse(state0[:3], state0[3:], mu_sun, 400)
        if ellipse is not None:
            xy = ecliptic_au(ellipse)
            ax.plot(xy[:, 0], xy[:, 1], color=body_glow_color(body_id),
                    alpha=0.20, linewidth=0.8, linestyle=(0, (1, 3)),
                    zorder=3)
    ax.plot(sc[:, 0], sc[:, 1], color="#4E7FA8", alpha=0.32,
            linewidth=0.9, zorder=3)
    if scene.viz.display.include_sun:
        sun_colors, sun_sizes, sun_alphas = sun_layers()
        ax.scatter(np.zeros(len(sun_sizes)), np.zeros(len(sun_sizes)),
                   s=sun_sizes, c=sun_colors, alpha=sun_alphas,
                   linewidths=0.0, zorder=6)
    # Динамический слой
    tw_n = max(0, min(int(twinkle), len(star_norm)))
    if tw_n:
        tw_idx = np.random.default_rng(seed).choice(
            len(star_norm), size=tw_n, replace=False)
        tw_size = field.sizes[tw_idx]
        tw_color = field.colors[tw_idx]
        tw_alpha = field.alphas[tw_idx]
    else:
        tw_idx = np.empty(0, dtype=int)
        tw_size = np.zeros(1)
        tw_color = np.zeros((1, 3))
        tw_alpha = np.zeros(1)
    tw_phase = np.random.default_rng(seed + 1).uniform(
        0.0, 2.0 * np.pi, tw_n)
    twinkle_sc = ax.scatter(np.zeros(max(tw_n, 1)), np.zeros(max(tw_n, 1)),
                            s=tw_size, c=tw_color, alpha=tw_alpha,
                            linewidths=0.0, zorder=2)
    twinkle_sc.set_visible(tw_n > 0)
    core_colors = np.array([to_rgb(body_core_color(b)) for b in bodies])
    glow_colors = np.array([to_rgb(body_glow_color(b)) for b in bodies])
    base_sizes = np.array([spec(b).marker for b in bodies]) * 0.85
    zeros = np.zeros((len(bodies), 2))
    planet_glow = ax.scatter(zeros[:, 0], zeros[:, 1], s=base_sizes * 6.0,
                             c=glow_colors, alpha=0.11, linewidths=0.0,
                             zorder=4)
    planet_core = ax.scatter(zeros[:, 0], zeros[:, 1], s=base_sizes,
                             c=core_colors, linewidths=0.7,
                             edgecolors=[(1.0, 1.0, 1.0, 0.55)], zorder=8)
    planet_spec = ax.scatter(zeros[:, 0], zeros[:, 1], s=base_sizes * 0.2,
                             color=(1.0, 1.0, 1.0), alpha=0.70,
                             linewidths=0.0, zorder=9)
    rings: dict[int, tuple[Any, Any]] = {}
    for body_id in bodies:
        if not has_rings(body_id):
            continue
        outer = Ellipse((0.0, 0.0), 1.0, 0.4, angle=-18.0, fill=False,
                        edgecolor=RING_COLOR, linewidth=1.9, alpha=0.75,
                        zorder=7)
        inner = Ellipse((0.0, 0.0), 0.7, 0.26, angle=-18.0, fill=False,
                        edgecolor=RING_COLOR, linewidth=1.0, alpha=0.45,
                        zorder=7)
        ax.add_patch(outer)
        ax.add_patch(inner)
        rings[body_id] = (outer, inner)
    ring_artists = [a for pair in rings.values() for a in pair]
    trail_glow, = ax.plot([], [], color="#00E5FF", alpha=0.10,
                          linewidth=7.0, solid_capstyle="round", zorder=9)
    trail_bands = [ax.plot([], [], color=c, alpha=a, linewidth=w,
                           solid_capstyle="round", zorder=10)[0]
                   for c, a, w in _BANDS]
    pool = SparkPool(anim.spark_capacity, seed=seed + 3)
    pxy, psize, palpha = pool.render()
    spark_sc = ax.scatter(pxy[:, 0], pxy[:, 1], s=psize,
                          color=(0.55, 0.95, 1.0), alpha=palpha,
                          linewidths=0.0, zorder=10)
    spark_sc.set_visible(sparks)
    craft_halo = ax.scatter(np.zeros(2), np.zeros(2), s=[700.0, 260.0],
                            color=[(0.0, 0.9, 1.0), (1.0, 1.0, 1.0)],
                            alpha=[0.11, 0.26], linewidths=0.0, zorder=11)
    craft_body = Polygon(np.zeros((4, 2)), closed=True,
                         facecolor="#EAFBFF", edgecolor=HUD_ACCENT,
                         linewidth=1.0, zorder=12)
    ax.add_patch(craft_body)
    craft_panels = LineCollection([], colors=[(0.25, 0.85, 1.0, 0.95)],
                                  linewidths=2.4, zorder=12)
    ax.add_collection(craft_panels)
    label_texts = {
        b: ax.text(0.0, 0.0, name_ru(b).upper(),
                   color=body_core_color(b), fontsize=_LABEL_FS,
                   fontweight="bold", alpha=0.9, zorder=14,
                   bbox=dict(boxstyle="round,pad=0.2",
                             facecolor="#050B16", edgecolor="none",
                             alpha=0.72))
        for b in labelled}
    label_leaders = LineCollection([], linewidths=0.7, zorder=13)
    ax.add_collection(label_leaders)
    placer = LabelPlacer(ax, _LABEL_FS, "DejaVu Sans")
    placer.measure([name_ru(b).upper() for b in labelled])
    label_plan: dict[int, LabelPlacement] = {}
    leader_bodies: list[int] = []
    encounter_ring = Circle((0.0, 0.0), 1.0, fill=False,
                            edgecolor=HUD_WARN, linewidth=1.3,
                            alpha=0.0, zorder=14)
    ax.add_patch(encounter_ring)
    encounter_text = ax.text(0.0, 0.0, "", color=HUD_WARN, fontsize=8.0,
                             fontweight="bold", alpha=0.0, zorder=15)
    # Табло телеметрии
    hs = hud.scale
    hud_bottom = hud.y - hud.height * hs
    pad = hud.pad * hs
    round_box = (f"round,pad={0.004 * hs:.5f},"
                 f"rounding_size={0.012 * hs:.5f}")
    m_aspect = 1.0 / max(aspect, 1e-6)
    ax.add_patch(FancyBboxPatch(
        (hud.x, hud_bottom), hud.width * hs, hud.height * hs,
        transform=ax.transAxes, boxstyle=round_box,
        mutation_aspect=m_aspect, facecolor="#050B16", edgecolor=hud.edge,
        linewidth=max(0.7, 1.1 * hs), alpha=0.88, zorder=20,
        clip_on=False))
    hud_stripe = Rectangle((hud.x + 0.006 * hs, hud_bottom + 0.014 * hs),
                           0.0035 * hs, hud.height * hs - 0.028 * hs,
                           transform=ax.transAxes, facecolor=HUD_ACCENT,
                           edgecolor="none", zorder=21, clip_on=False)
    ax.add_patch(hud_stripe)
    ax.text(hud.x + pad, hud.y - 0.026 * hs, "ТЕЛЕМЕТРИЯ",
            transform=ax.transAxes, color=HUD_ACCENT,
            fontsize=hud.title_font * hs, fontweight="bold",
            family="DejaVu Sans Mono", va="center", ha="left", zorder=22)
    ax.add_line(plt.Line2D(
        [hud.x + pad, hud.x + hud.width * hs - 0.018 * hs],
        [hud.y - 0.046 * hs, hud.y - 0.046 * hs],
        transform=ax.transAxes, color=hud.edge,
        linewidth=max(0.6, 0.9 * hs), zorder=22))
    hud_rows = ("ДЕНЬ", f"ДО {tgt_up}", "СКОРОСТЬ", "МАСШТАБ", "ОБЗОР")
    ax.text(hud.x + pad, hud.y - 0.058 * hs, "\n".join(hud_rows),
            transform=ax.transAxes, color=HUD_DIM,
            fontsize=hud.font * hs, family="DejaVu Sans Mono", va="top",
            ha="left", linespacing=hud.linespacing, zorder=22)
    hud_values = ax.text(
        hud.x + hud.value_x * hs, hud.y - 0.058 * hs, "",
        transform=ax.transAxes, color=HUD_TEXT, fontsize=hud.font * hs,
        fontweight="bold", family="DejaVu Sans Mono", va="top",
        ha="right", linespacing=hud.linespacing, zorder=22)
    hud_units = ax.text(
        hud.x + hud.unit_x * hs, hud.y - 0.058 * hs, "",
        transform=ax.transAxes, color=hud.unit_color,
        fontsize=hud.font * hs, family="DejaVu Sans Mono", va="top",
        ha="left", linespacing=hud.linespacing, zorder=22)
    hud_badge = FancyBboxPatch(
        (hud.x + 0.018 * hs, hud_bottom + 0.048 * hs),
        hud.width * hs - 0.036 * hs, 0.032 * hs, transform=ax.transAxes,
        boxstyle=round_box, mutation_aspect=m_aspect,
        facecolor="#0A2233", edgecolor=HUD_ACCENT,
        linewidth=max(0.7, 1.0 * hs), zorder=21, clip_on=False)
    ax.add_patch(hud_badge)
    hud_phase = ax.text(
        hud.x + hud.width * hs / 2.0, hud_bottom + 0.064 * hs, "",
        transform=ax.transAxes, color=HUD_ACCENT,
        fontsize=hud.phase_font * hs, fontweight="bold",
        family="DejaVu Sans Mono", va="center", ha="center", zorder=22)
    hud_footer = ax.text(
        hud.x + pad, hud_bottom + 0.022 * hs, "", transform=ax.transAxes,
        color=HUD_DIM, fontsize=hud.foot_font * hs,
        family="DejaVu Sans Mono", va="center", ha="left", zorder=22)
    # Нижняя панель
    ax.add_patch(Rectangle((0.02, 0.020), 0.96, 0.009,
                           transform=ax.transAxes, facecolor="#12283C",
                           edgecolor="none", zorder=20, clip_on=False))
    ca_frac = 0.02 + 0.96 * (idx_ca + 1) / total
    ax.add_patch(Rectangle((ca_frac - 0.0015, 0.016), 0.003, 0.017,
                           transform=ax.transAxes, facecolor=HUD_WARN,
                           edgecolor="none", zorder=21, clip_on=False))
    bar_fill = Rectangle((0.02, 0.020), 0.0, 0.009,
                         transform=ax.transAxes, facecolor=HUD_ACCENT,
                         edgecolor="none", zorder=22, clip_on=False)
    ax.add_patch(bar_fill)
    hint = ax.text(0.02, 0.042, "", transform=ax.transAxes, color=HUD_DIM,
                   fontsize=6.8, family="DejaVu Sans Mono", va="bottom",
                   zorder=20)
    buttons: dict[str, Any] = {}
    for x, (key, cap, mode, _) in zip(anim.button_x, presets):
        buttons[mode] = ax.text(
            x, 0.108, f"{key} {cap}", transform=ax.transAxes,
            fontsize=7.2, family="DejaVu Sans Mono", ha="left",
            va="center", zorder=23, picker=True,
            bbox=dict(boxstyle="round,pad=0.34", facecolor="#071523",
                      edgecolor="#2A5A7A", linewidth=0.9))
    buttons["follow"] = ax.text(
        anim.button_x[5], 0.108, "F СЛЕДИТЬ", transform=ax.transAxes,
        fontsize=7.2, family="DejaVu Sans Mono", ha="left", va="center",
        zorder=23, picker=True,
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#071523",
                  edgecolor="#2A5A7A", linewidth=0.9))
    btn_auto = ax.text(
        anim.autopause_x, 0.108, "A АВТОПАУЗА", transform=ax.transAxes,
        fontsize=7.2, family="DejaVu Sans Mono", ha="left", va="center",
        zorder=23, picker=True,
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#071523",
                  edgecolor="#2A5A7A", linewidth=0.9))
    scale_line = plt.Line2D([], [], transform=ax.transAxes,
                            color=HUD_ACCENT, linewidth=1.6, zorder=23)
    ax.add_line(scale_line)
    scale_text = ax.text(0.965, 0.150, "", transform=ax.transAxes,
                         color=HUD_TEXT, fontsize=7.6, ha="right",
                         va="bottom", family="DejaVu Sans Mono",
                         zorder=23)
    legend_items: list[tuple[Any, str]] = []
    for b in labelled:
        core = body_core_color(b)
        legend_items.append((
            plt.Line2D([0], [0], marker="o", color="none",
                       markerfacecolor=core,
                       markeredgecolor=body_glow_color(b),
                       markeredgewidth=1.3, markersize=8,
                       label=name_ru(b)), core))
    legend_items.append((
        plt.Line2D([0], [0], marker="^", color="none",
                   markerfacecolor="#EAFBFF", markeredgecolor=HUD_ACCENT,
                   markeredgewidth=1.3, markersize=9, label="Зонд"),
        "#EAFBFF"))
    legend_items.append((
        plt.Line2D([0], [0], color="#7FF3FF", linewidth=2.2, alpha=0.9,
                   label="Траектория"), "#7FF3FF"))
    legend = ax.legend(
        handles=[item[0] for item in legend_items], loc="upper right",
        fontsize=8.4, title="ТЕЛА МИССИИ", title_fontsize=7.4,
        framealpha=0.74, facecolor="#050B16", edgecolor=HUD_ACCENT,
        labelcolor=HUD_TEXT, borderpad=0.85, labelspacing=0.60,
        handletextpad=0.9, borderaxespad=0.9)
    legend.set_zorder(19)
    legend.get_frame().set_linewidth(1.0)
    legend.get_title().set_color(HUD_ACCENT)
    legend.get_title().set_fontweight("bold")
    for text, item in zip(legend.get_texts(), legend_items):
        text.set_color(item[1])
    for artist, flag in ((planet_glow, glow), (craft_halo, glow),
                         (trail_glow, trail),
                         *[(band, trail) for band in trail_bands]):
        artist.set_visible(flag)
    for text in label_texts.values():
        text.set_visible(labels)
    label_leaders.set_visible(labels)
    state = {"frame": 0, "phase": 0.0, "paused": False, "tick": 0,
             "rate": float(np.clip(speed, anim.rate_min, anim.rate_max)),
             "last": -1, "trail": trail, "glow": glow, "labels": labels,
             "sparks": sparks, "autopause": bool(autopause), "mode": view}
    clock = {"t": time.perf_counter(), "fps": 0.0}
    drag = {"on": False, "x": 0.0, "y": 0.0, "cx": 0.0, "cy": 0.0,
            "inv": None}

    def style_buttons() -> None:
        """
        Подсвечивает активный пресет, следование и автопаузу
        Returns:
            None
        """
        for mode, text in buttons.items():
            active = state["mode"] == mode
            box = text.get_bbox_patch()
            box.set_facecolor(HUD_ACCENT if active else "#071523")
            box.set_edgecolor(HUD_ACCENT if active else "#2A5A7A")
            text.set_color("#04121C" if active else HUD_TEXT)
        box = btn_auto.get_bbox_patch()
        box.set_facecolor(HUD_WARN if state["autopause"] else "#071523")
        box.set_edgecolor(HUD_WARN if state["autopause"] else "#2A5A7A")
        btn_auto.set_color("#1A1000" if state["autopause"] else HUD_TEXT)

    def set_mode(mode: str) -> None:
        """
        Переключает режим камеры
        Args:
            mode: overview, inner, primary, target, follow или free
        Returns:
            None
        """
        state["mode"] = mode
        for _, _, name, half in presets:
            if name == mode:
                target["h"] = half
        style_buttons()

    def seek(frame: int, pause: bool = True) -> None:
        """
        Перематывает проигрывание на заданный кадр
        Args:
            frame: Целевой индекс кадра
            pause: Ставить ли на паузу
        Returns:
            None
        """
        idx = int(np.clip(frame, 0, total - 1))
        state["frame"] = idx
        state["phase"] = float(idx)
        if pause:
            state["paused"] = True

    def relayout() -> None:
        """
        Раскладывает подписи по текущему кадру и замораживает смещения.
        Вызывается один раз при инициализации и по клавише P. Покадрово
        не вызывается: иначе выбор направления менялся бы от кадра к
        кадру и подписи мельтешили бы вокруг тел
        Returns:
            None
        """
        if not labelled:
            return
        frame = state["frame"]
        apt = _au_per_point(ax, fig)
        pos = np.array([tracks[b][frame] for b in bodies])[:, :2]
        sizes = _marker_sizes(radii_arr, base_sizes, apt, anim.size_cap)
        head = sc[frame, :2]
        requests = [
            LabelRequest(b, (float(pos[index[b], 0]),
                             float(pos[index[b], 1])),
                         name_ru(b).upper(), ranks[b])
            for b in labelled]
        obstacles = [((float(pos[k, 0]), float(pos[k, 1])),
                      float(np.sqrt(sizes[k] / np.pi)))
                     for k in range(len(bodies))]
        obstacles.append(((float(head[0]), float(head[1])),
                          cur["h"] * anim.craft_scale / max(apt, 1e-18)))
        plan = placer.place(requests, obstacles)
        fallback = (_LABEL_FS, _LABEL_FS)
        leader_bodies.clear()
        for body_id, text in label_texts.items():
            place = plan.get(body_id)
            if place is None:
                place = LabelPlacement(body_id, fallback, "left",
                                       "bottom", False)
            label_plan[body_id] = place
            text.set_ha(place.ha)
            text.set_va(place.va)
            if place.leader:
                leader_bodies.append(body_id)

    def apply_view() -> None:
        """
        Применяет вид к осям и переснимает фон блиттинга
        Returns:
            None
        """
        half = cur["h"]
        x0, x1 = cur["cx"] - half * aspect, cur["cx"] + half * aspect
        y0, y1 = cur["cy"] - half, cur["cy"] + half
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        if nebula_img is not None:
            nebula_img.set_extent((x0, x1, y0, y1))
        mx, my = (x1 - x0) * 0.06, (y1 - y0) * 0.06
        xy = np.column_stack([
            x0 - mx + star_norm[:, 0] * (x1 - x0 + 2.0 * mx),
            y0 - my + star_norm[:, 1] * (y1 - y0 + 2.0 * my)])
        star_sc.set_offsets(xy)
        if tw_n:
            twinkle_sc.set_offsets(xy[tw_idx])
        spike_lc.set_segments(_spikes(xy, field.sizes, half * 0.006))
        applied.update(cx=cur["cx"], cy=cur["cy"], h=half, aspect=aspect)
        obj = anim_ref["obj"]
        if use_blit and obj is not None:
            fig.canvas.draw()
            cache = getattr(obj, "_blit_cache", None)
            if isinstance(cache, dict):
                cache.clear()

    def update(frame: int) -> list:
        """
        Отрисовывает один кадр сцены
        Args:
            frame: Индекс кадра
        Returns:
            Список обновленных художников
        """
        nonlocal aspect
        now = time.perf_counter()
        gap = now - clock["t"]
        clock["t"] = now
        if gap > 1e-6:
            instant = min(1.0 / gap, 240.0)
            clock["fps"] = (instant if clock["fps"] == 0.0
                            else 0.85 * clock["fps"] + 0.15 * instant)
        moved = frame != state["last"]
        state["last"] = frame
        state["tick"] += 1
        tick = state["tick"]
        pos = np.array([tracks[b][frame] for b in bodies])[:, :2]
        head = sc[frame, :2]
        mode = state["mode"]
        if mode == "follow":
            target["cx"], target["cy"] = head
            target["h"] = float(np.clip(
                dist_au[frame] / views.follow_distance_divisor,
                follow_min, follow_max))
        elif mode == "primary":
            centre = (pos[idx_primary] if idx_primary is not None
                      else np.zeros(2))
            target["cx"], target["cy"] = centre
        elif mode == "target":
            target["cx"], target["cy"] = pos[idx_target]
        elif mode in ("inner", "overview"):
            target["cx"], target["cy"] = 0.0, 0.0
        box = ax.bbox
        aspect = float(box.width) / max(float(box.height), 1.0)
        for key in ("cx", "cy", "h"):
            cur[key] += (target[key] - cur[key]) * views.damping
        if (abs(target["h"] - cur["h"]) < cur["h"] * 2e-3
                and abs(target["cx"] - cur["cx"]) < cur["h"] * 2e-3
                and abs(target["cy"] - cur["cy"]) < cur["h"] * 2e-3):
            cur.update(target)
        if (not np.isfinite(applied["h"])
                or abs(cur["h"] - applied["h"]) > applied["h"] * 1e-4
                or abs(cur["cx"] - applied["cx"]) > applied["h"] * 1e-4
                or abs(cur["cy"] - applied["cy"]) > applied["h"] * 1e-4
                or abs(aspect - applied["aspect"]) > 1e-3):
            apply_view()
        vh = cur["h"]
        apt = _au_per_point(ax, fig)
        sizes = _marker_sizes(radii_arr, base_sizes, apt, anim.size_cap)
        r_data = np.sqrt(sizes / np.pi) * apt
        if tw_n:
            pulse = 0.55 + 0.45 * np.sin(tw_phase + tick * 0.21)
            twinkle_sc.set_alpha(tw_alpha * pulse)
        planet_glow.set_offsets(pos)
        planet_glow.set_sizes(np.minimum(sizes * 4.0, anim.glow_cap))
        planet_core.set_offsets(pos)
        planet_core.set_sizes(sizes)
        planet_spec.set_sizes(sizes * 0.2)
        norms = np.maximum(np.linalg.norm(pos, axis=1), 1e-18)
        planet_spec.set_offsets(
            pos - (pos / norms[:, None]) * (r_data * 0.42)[:, None])
        for body_id, (outer, inner) in rings.items():
            k = index[body_id]
            radius = float(r_data[k])
            outer.set_center(pos[k])
            outer.set_width(radius * 5.6)
            outer.set_height(radius * 2.0)
            inner.set_center(pos[k])
            inner.set_width(radius * 3.7)
            inner.set_height(radius * 1.3)
        delta = head - sc[max(frame - 1, 0), :2]
        heading = (float(np.arctan2(delta[1], delta[0]))
                   if np.linalg.norm(delta) > 1e-15 else 0.0)
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
        craft_scale = vh * anim.craft_scale
        if state["trail"] and frame > 1:
            win_pts = sc[max(0, frame - anim.trail_window):frame + 1, :2]
            trail_glow.set_data(win_pts[:, 0], win_pts[:, 1])
            edges = np.linspace(0, len(win_pts) - 1,
                                len(_BANDS) + 1).astype(int)
            for band, a, b in zip(trail_bands, edges[:-1], edges[1:]):
                seg = win_pts[a:b + 1]
                band.set_data(seg[:, 0], seg[:, 1])
        if state["sparks"]:
            if moved:
                pool.emit(
                    head - np.array([cos_h, sin_h]) * craft_scale * 0.9,
                    heading, 1, vh)
                pool.step()
            sxy, ssize, salpha = pool.render()
            spark_sc.set_offsets(sxy)
            spark_sc.set_sizes(ssize)
            spark_sc.set_alpha(salpha)
        craft_body.set_xy(head + (_HULL * craft_scale) @ rot.T)
        craft_panels.set_segments(
            list((_PANELS * craft_scale) @ rot.T + head))
        craft_halo.set_offsets(np.vstack([head, head]))
        # Смещения подписей заморожены: только параллельный перенос
        if state["labels"] and label_plan:
            for body_id, text in label_texts.items():
                place = label_plan[body_id]
                tip = pos[index[body_id]] + np.asarray(place.offset) * apt
                text.set_position((float(tip[0]), float(tip[1])))
            segments: list[np.ndarray] = []
            seg_colors: list[Any] = []
            for body_id in leader_bodies:
                anchor = pos[index[body_id]]
                tip = anchor + np.asarray(label_plan[body_id].offset) * apt
                segments.append(np.array([anchor, tip]))
                seg_colors.append((*to_rgb(body_core_color(body_id)), 0.5))
            label_leaders.set_segments(segments)
            if seg_colors:
                label_leaders.set_color(seg_colors)
        at_ca = frame == idx_ca
        near = dist_km[frame] < near_km
        tgt_pos = pos[idx_target]
        if near:
            beat = 0.5 + 0.5 * np.sin(tick * 0.35)
            encounter_ring.set_center(tgt_pos)
            encounter_ring.set_radius(
                max(r_data[idx_target] * 2.4, vh * 0.05)
                * (1.0 + 0.12 * beat))
            encounter_ring.set_alpha(0.35 + 0.45 * beat)
            encounter_text.set_position((tgt_pos[0] + vh * 0.10,
                                         tgt_pos[1] - vh * 0.14))
            title = "МАКС. СБЛИЖЕНИЕ" if at_ca else "СБЛИЖЕНИЕ"
            encounter_text.set_text(
                f"{title}\n{_group(dist_km[frame])} км")
            encounter_text.set_alpha(1.0)
        else:
            encounter_ring.set_alpha(0.0)
            encounter_text.set_alpha(0.0)
        span = _nice_length(2.0 * vh * aspect * 0.22)
        frac = span / (2.0 * vh * aspect)
        scale_line.set_data([0.965 - frac, 0.965], [0.140, 0.140])
        scale_text.set_text(_fmt_au(span))
        d_val, d_unit = _dist_parts(dist_km[frame])
        z_val, z_unit = _zoom_parts(overview / vh)
        w_val, w_unit = _span_parts(2.0 * vh)
        hud_values.set_text("\n".join([
            f"{days[frame]:.2f}", d_val, f"{speed_kms[frame]:.2f}",
            z_val, w_val]))
        hud_units.set_text("\n".join([
            "сут", d_unit, "км/с", z_unit, w_unit]))
        if at_ca and state["paused"]:
            phase, tone, fill = "МАКС. СБЛИЖЕНИЕ - ПАУЗА", HUD_WARN, "#3A2708"
        elif near:
            phase, tone, fill = "СБЛИЖЕНИЕ", HUD_WARN, "#2A1E08"
        else:
            phase, tone, fill = "КРЕЙСЕРСКИЙ ПОЛЕТ", HUD_ACCENT, "#0A2233"
        hud_phase.set_text(phase)
        hud_phase.set_color(tone)
        hud_badge.set_facecolor(fill)
        hud_badge.set_edgecolor(tone)
        hud_stripe.set_facecolor(tone)
        hud_footer.set_text(
            f"КАДР {frame + 1}/{total} - {days[frame] / 365.25:.2f} г "
            f"- {clock['fps']:.0f} FPS")
        bar_fill.set_width(0.96 * (frame + 1) / total)
        bar_fill.set_facecolor(HUD_WARN if near else HUD_ACCENT)
        rate = "ПАУЗА" if state["paused"] else f"x{state['rate']:g}"
        auto = "вкл" if state["autopause"] else "выкл"
        hint.set_text(
            "колесо - зум к курсору - перетаскивание - панорама - "
            "1-4 виды - F следить - 0 сброс\n"
            f"ПРОБЕЛ пауза - R заново - <-/-> кадр - +/- {rate} - "
            f"A автопауза:{auto} - T хвост - G свечение - L подписи - "
            "P разложить - S PNG")
        return [twinkle_sc, planet_glow, planet_core, planet_spec,
                *ring_artists, trail_glow, *trail_bands, spark_sc,
                craft_body, craft_panels, craft_halo, hud_stripe,
                hud_values, hud_units, hud_badge, hud_phase, hud_footer,
                bar_fill, hint, encounter_ring, encounter_text,
                scale_line, scale_text, btn_auto, label_leaders,
                *buttons.values(), *label_texts.values()]

    def on_scroll(event: Any) -> None:
        """
        Масштабирует вид к курсору
        Args:
            event: Событие колеса мыши
        Returns:
            None
        """
        if event.inaxes is not ax or event.xdata is None:
            return
        factor = views.wheel_in if event.button == "up" else views.wheel_out
        new_h = float(np.clip(target["h"] * factor, vmin, vmax))
        ratio = new_h / target["h"]
        target["cx"] = event.xdata + (target["cx"] - event.xdata) * ratio
        target["cy"] = event.ydata + (target["cy"] - event.ydata) * ratio
        target["h"] = new_h
        if state["mode"] != "free":
            state["mode"] = "free"
            style_buttons()

    def on_press(event: Any) -> None:
        """
        Начинает панорамирование вне панели интерфейса
        Args:
            event: Событие нажатия кнопки мыши
        Returns:
            None
        """
        if event.inaxes is not ax or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return
        _, fy = ax.transAxes.inverted().transform((event.x, event.y))
        if fy < anim.ui_band:
            return
        drag.update(on=True, x=event.xdata, y=event.ydata,
                    cx=target["cx"], cy=target["cy"],
                    inv=ax.transData.inverted())
        if state["mode"] != "free":
            state["mode"] = "free"
            style_buttons()

    def on_motion(event: Any) -> None:
        """
        Сдвигает камеру вслед за указателем
        Args:
            event: Событие перемещения мыши
        Returns:
            None
        """
        if not drag["on"] or event.x is None or event.y is None:
            return
        now_xy = drag["inv"].transform((event.x, event.y))
        target["cx"] = drag["cx"] - (now_xy[0] - drag["x"])
        target["cy"] = drag["cy"] - (now_xy[1] - drag["y"])

    def on_release(event: Any) -> None:
        """
        Завершает панорамирование
        Args:
            event: Событие отпускания кнопки мыши
        Returns:
            None
        """
        drag["on"] = False

    def on_pick(event: Any) -> None:
        """
        Обрабатывает щелчок по кнопке интерфейса
        Args:
            event: Событие выбора художника
        Returns:
            None
        """
        if event.artist is btn_auto:
            state["autopause"] = not state["autopause"]
            style_buttons()
            return
        for mode, text in buttons.items():
            if event.artist is text:
                set_mode(mode)
                return

    def on_key(event: Any) -> None:
        """
        Обрабатывает горячие клавиши
        Args:
            event: Событие клавиатуры matplotlib
        Returns:
            None
        """
        key = (event.key or "").lower()
        preset = {k: m for k, _, m, _ in presets}
        if key in preset:
            set_mode(preset[key])
        elif key == "f":
            set_mode("free" if state["mode"] == "follow" else "follow")
        elif key == "0":
            set_mode("overview")
        elif key == "a":
            state["autopause"] = not state["autopause"]
            style_buttons()
        elif key == " ":
            state["paused"] = not state["paused"]
        elif key == "r":
            seek(0, pause=False)
        elif key == "right":
            seek(state["frame"] + 1)
        elif key == "left":
            seek(state["frame"] - 1)
        elif key in ("+", "="):
            state["rate"] = min(state["rate"] * 2.0, anim.rate_max)
        elif key in ("-", "_"):
            state["rate"] = max(state["rate"] / 2.0, anim.rate_min)
        elif key == "t":
            state["trail"] = not state["trail"]
            for artist in (trail_glow, *trail_bands):
                artist.set_visible(state["trail"])
        elif key == "g":
            state["glow"] = not state["glow"]
            planet_glow.set_visible(state["glow"])
            craft_halo.set_visible(state["glow"])
        elif key == "l":
            state["labels"] = not state["labels"]
            label_leaders.set_visible(state["labels"])
            for text in label_texts.values():
                text.set_visible(state["labels"])
        elif key == "p":
            relayout()
        elif key == "s":
            out = Path("images") / f"frame_{state['frame']:04d}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, facecolor=fig.get_facecolor(), dpi=140)
            print(f"Кадр сохранен: {out}")
        else:
            return
        update(state["frame"])
        fig.canvas.draw_idle()

    def frames_iter() -> Iterator[int]:
        """
        Генерирует кадры с дробным темпом и автопаузой у перицентра
        Returns:
            Итератор индексов кадров
        """
        while True:
            if not state["paused"]:
                prev = state["frame"]
                phase = state["phase"] + state["rate"]
                nxt = int(round(phase))
                if nxt >= total - 1:
                    nxt, phase = total - 1, float(total - 1)
                    state["paused"] = True
                if state["autopause"] and prev < idx_ca <= nxt:
                    nxt, phase = idx_ca, float(idx_ca)
                    state["paused"] = True
                    print(f"Автопауза: максимальное сближение "
                          f"{_group(dist_km[idx_ca])} км, "
                          f"день {days[idx_ca]:.2f}")
                state["phase"] = phase
                state["frame"] = nxt
            yield state["frame"]

    set_mode(state["mode"])
    cur.update(target)
    apply_view()
    fig.canvas.draw()
    relayout()
    if save_path is not None:
        ani = FuncAnimation(fig, update, frames=range(total),
                            interval=interval_ms, blit=False, repeat=False)
        anim_ref["obj"] = ani
        save_path.parent.mkdir(parents=True, exist_ok=True)
        ani.save(str(save_path), writer="pillow", fps=fps)
        plt.close(fig)
        return ani
    ani = FuncAnimation(fig, update, frames=frames_iter,
                        interval=interval_ms, blit=use_blit,
                        repeat=False, cache_frame_data=False)
    anim_ref["obj"] = ani
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("pick_event", on_pick)
    print(f"Анимация: {total} кадров, ~{total * interval_ms / 1000:.0f} с, "
          f"темп x{state['rate']:g}, blit={use_blit}")
    print(f"Тел на сцене: {len(bodies)}, подписей: {len(label_texts)}, "
          f"колец: {len(rings)}, выносок: {len(leader_bodies)}")
    print(f"Автопауза на кадре {idx_ca + 1}: сближение "
          f"{_group(dist_km[idx_ca])} км, день {days[idx_ca]:.2f}")
    print("Подписи разложены однократно; P - переразложить по текущему кадру")
    plt.show()
    return ani
