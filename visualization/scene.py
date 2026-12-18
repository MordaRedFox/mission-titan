"""
Загрузка траектории, эфемерид и производной геометрии для визуализации.
Единый источник данных для графиков и анимации (DRY): оба потребителя
получают один объект Scene, который несет конфигурацию отображения,
разрешенные списки тел и масштабы, выведенные из геометрии миссии
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable
import numpy as np
from core.config import (DEFAULT_CONFIG_FILE, DisplaySelection, MissionConfig,
                         VisualizationConfig, load_config,
                         load_visualization_config)
from dynamics.bodies import Body, find
from dynamics.ephemeris import ChebyshevEphemeris
from dynamics.frames import to_ecliptic
from dynamics.mission import prepare
from scipy.interpolate import make_interp_spline


AU: float = 1.495978707e11
DAY: float = 86400.0


@dataclass(frozen=True, slots=True)
class SceneScales:
    """
    Масштабы, выведенные из геометрии конкретной миссии
    Args:
        tau_s: Масштаб пролета r_peri / v_rel, с
        target_radius_au: Экваториальный радиус цели, а.е.
        primary_radius_au: Экваториальный радиус центрального тела, а.е.
        target_orbit_au: Большая полуось орбиты цели вокруг центра, а.е.
        overview_au: Максимальное гелиоцентрическое расстояние КА, а.е.
        v_rel_m_s: Скорость подлета относительно цели, м/с
    Returns:
        None
    """

    tau_s: float
    target_radius_au: float
    primary_radius_au: float
    target_orbit_au: float
    overview_au: float
    v_rel_m_s: float


@dataclass(frozen=True, slots=True)
class Scene:
    """
    Траектория КА вместе с эфемеридами и настройками отображения
    Args:
        t: Узлы времени траектории, с TDB
        states: Состояния КА в узлах, (n, 6), (м, м/с)
        interpolator: Непрерывная аппроксимация состояния по времени
        ephemeris: Таблица эфемерид тел
        catalog: Каталог тел с цветами и радиусами
        viz: Конфигурация отображения из YAML
        scales: Производные масштабы миссии
        display: Разрешенные списки отображаемых тел
        start_et: Эпоха старта, с TDB
        target_id: NAIF ID целевого тела
        primary_id: NAIF ID центрального тела цели
        departure_id: NAIF ID тела отлета
        t_ca: Эпоха максимального сближения, с TDB
        periapsis_m: Расстояние в перицентре, м
        mission_name: Имя миссии из расчета
    Returns:
        None
    """

    t: np.ndarray
    states: np.ndarray
    interpolator: Callable[[np.ndarray], np.ndarray]
    ephemeris: ChebyshevEphemeris
    catalog: tuple[Body, ...]
    viz: VisualizationConfig
    scales: SceneScales
    display: DisplaySelection
    start_et: float
    target_id: int
    primary_id: int
    departure_id: int
    t_ca: float
    periapsis_m: float
    mission_name: str = ""

    def spacecraft(self, times: np.ndarray) -> np.ndarray:
        """
        Состояния КА в произвольные моменты времени
        Args:
            times: Моменты времени, с TDB
        Returns:
            Массив состояний (n, 6), (м, м/с)
        """
        return np.asarray(self.interpolator(times), dtype=float)

    def body(self, naif_id: int, times: np.ndarray) -> np.ndarray:
        """
        Гелиоцентрические положения тела в экваториальной СК J2000
        Args:
            naif_id: NAIF ID тела
            times: Моменты времени, с TDB
        Returns:
            Массив положений (n, 3), м
        """
        return np.array([self.ephemeris.state(float(t), naif_id)[:3]
                         for t in times])

    def distance(self, naif_id: int, times: np.ndarray) -> np.ndarray:
        """
        Трехмерное расстояние от КА до тела
        Args:
            naif_id: NAIF ID тела
            times: Моменты времени, с TDB
        Returns:
            Массив расстояний, м
        """
        delta = (self.spacecraft(times)[:, :3]
                 - self.body(naif_id, times))
        return np.linalg.norm(delta, axis=1)

    def days(self, times: np.ndarray) -> np.ndarray:
        """
        Сутки от эпохи старта
        Args:
            times: Моменты времени, с TDB
        Returns:
            Массив времен в сутках
        """
        return (np.asarray(times, dtype=float) - self.start_et) / DAY

    def name_of(self, naif_id: int) -> str:
        """
        Русское имя тела из каталога сцены
        Args:
            naif_id: NAIF ID тела
        Returns:
            Имя в именительном падеже
        """
        return find(self.catalog, naif_id).name_ru

    def genitive_of(self, naif_id: int) -> str:
        """
        Русское имя тела в родительном падеже
        Args:
            naif_id: NAIF ID тела
        Returns:
            Имя в родительном падеже
        """
        return find(self.catalog, naif_id).name_ru_gen


def _scales(scene_states: np.ndarray, eph: ChebyshevEphemeris,
            catalog: tuple[Body, ...], spline: Callable,
            t_ca: float, periapsis_m: float,
            target_id: int, primary_id: int) -> SceneScales:
    """
    Вычисляет производные масштабы миссии
    Args:
        scene_states: Состояния КА в узлах, (n, 6)
        eph: Таблица эфемерид
        catalog: Каталог тел
        spline: Аппроксимация состояния КА по времени
        t_ca: Эпоха сближения, с TDB
        periapsis_m: Радиус перицентра, м
        target_id: NAIF ID цели
        primary_id: NAIF ID центрального тела цели
    Returns:
        Объект SceneScales
    """
    st_ca = np.asarray(spline(np.array([t_ca])), dtype=float)[0]
    tgt = eph.state(t_ca, target_id)
    par = eph.state(t_ca, primary_id)
    v_rel = float(np.linalg.norm(st_ca[3:] - tgt[3:]))
    tau = periapsis_m / v_rel if v_rel > 0.0 else DAY
    r_rel = float(np.linalg.norm(tgt[:3] - par[:3]))
    v_orb = float(np.linalg.norm(tgt[3:] - par[3:]))
    mu = find(catalog, primary_id).gm
    inv_a = 2.0 / max(r_rel, 1.0) - v_orb * v_orb / mu
    orbit = 1.0 / inv_a if inv_a > 0.0 else r_rel
    overview = float(np.max(np.linalg.norm(scene_states[:, :3], axis=1)))
    return SceneScales(
        tau_s=float(tau),
        target_radius_au=find(catalog, target_id).radius / AU,
        primary_radius_au=find(catalog, primary_id).radius / AU,
        target_orbit_au=orbit / AU,
        overview_au=overview / AU,
        v_rel_m_s=v_rel,
    )


def load_scene(trajectory_file: Path, cfg: MissionConfig | None = None,
               viz: VisualizationConfig | None = None,
               config_path: Path = DEFAULT_CONFIG_FILE) -> Scene:
    """
    Загружает траекторию и строит согласованные с ней эфемериды.
    Состав тел, эпоха и роли берутся из самой траектории, поэтому
    картинка остается согласованной с расчетом даже если YAML правили.
    Списки отображения разрешаются относительно каталога сцены
    Args:
        trajectory_file: Путь к файлу .npz с траекторией
        cfg: Готовая конфигурация расчета; None - загрузить из YAML
        viz: Готовая конфигурация отображения; None - загрузить из YAML
        config_path: Путь к YAML при отсутствии готовых конфигураций
    Returns:
        Объект Scene
    """
    base = load_config(config_path) if cfg is None else cfg
    visual = load_visualization_config(config_path) if viz is None else viz
    with np.load(trajectory_file) as data:
        t = np.asarray(data["t"], dtype=float)
        states = np.asarray(data["states"], dtype=float)
        start_et = float(data["start_et"])
        end_et = float(data["end_et"])
        target_id = int(data["target_id"])
        primary_id = int(data["primary_id"])
        departure_id = int(data["departure_id"])
        t_ca = float(data["closest_approach_et"])
        periapsis = float(data["min_distance"])
        bodies = (tuple(int(v) for v in np.asarray(data["bodies"]).ravel())
                  if "bodies" in data else base.bodies)
        start_utc = str(data["start_utc"])
        mission_name = (str(data["mission_name"])
                        if "mission_name" in data else base.name)
    cfg = replace(base, start_utc=start_utc, bodies=bodies,
                  target_id=target_id, primary_id=primary_id,
                  departure_id=departure_id)
    horizon = (end_et - start_et) / DAY + cfg.margin_days
    ctx = prepare(cfg, horizon)
    spline = make_interp_spline(t, states, k=min(3, len(t) - 1))
    scales = _scales(states, ctx.ephemeris, ctx.catalog, spline,
                     t_ca, periapsis, target_id, primary_id)
    display = visual.resolve_display(
        [b.naif_id for b in ctx.catalog],
        (departure_id, target_id, primary_id),
    )
    return Scene(
        t=t, states=states, interpolator=spline,
        ephemeris=ctx.ephemeris, catalog=ctx.catalog,
        viz=visual, scales=scales, display=display,
        start_et=start_et, target_id=target_id, primary_id=primary_id,
        departure_id=departure_id, t_ca=t_ca, periapsis_m=periapsis,
        mission_name=mission_name,
    )


def ecliptic_au(vectors: np.ndarray) -> np.ndarray:
    """
    Переводит положения в эклиптическую СК и астрономические единицы
    Args:
        vectors: Массив положений (n, 3) в экваториальной СК J2000, м
    Returns:
        Массив (n, 3) в эклиптической СК, а.е.
    """
    return to_ecliptic(np.asarray(vectors, dtype=float)) / AU
