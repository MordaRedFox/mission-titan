"""
Загрузка траектории и эфемерид для визуализации.
Единый источник данных для графиков и анимации (DRY): оба потребителя
получают один и тот же объект Scene
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable
import numpy as np
from dynamics.bodies import Body
from dynamics.config import MissionConfig
from dynamics.ephemeris import ChebyshevEphemeris
from dynamics.frames import to_ecliptic
from dynamics.mission import prepare
from scipy.interpolate import make_interp_spline


AU = 1.495978707e11
DAY = 86400.0


@dataclass(frozen=True, slots=True)
class Scene:
    """
    Траектория КА вместе с эфемеридами тел
    Args:
        t: Узлы времени траектории, с TDB
        states: Состояния КА в узлах, (n, 6), (м, м/с)
        interpolator: Непрерывная аппроксимация состояния по времени
        ephemeris: Таблица эфемерид тел
        catalog: Каталог тел с цветами и радиусами
        start_et: Эпоха старта, с TDB
        target_id: NAIF ID целевого тела
        primary_id: NAIF ID центрального тела цели
        departure_id: NAIF ID тела отлета
        t_ca: Эпоха максимального сближения, с TDB
        periapsis_m: Расстояние в перицентре, м
    Returns:
        None
    """

    t: np.ndarray
    states: np.ndarray
    interpolator: Callable[[np.ndarray], np.ndarray]
    ephemeris: ChebyshevEphemeris
    catalog: tuple[Body, ...]
    start_et: float
    target_id: int
    primary_id: int
    departure_id: int
    t_ca: float
    periapsis_m: float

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


def load_scene(trajectory_file: Path,
               cfg: MissionConfig | None = None) -> Scene:
    """
    Загружает траекторию и строит согласованные с ней эфемериды
    Args:
        trajectory_file: Путь к файлу .npz с траекторией
        cfg: Базовая конфигурация; None - значения по умолчанию
    Returns:
        Объект Scene
    """
    base = MissionConfig() if cfg is None else cfg
    with np.load(trajectory_file) as data:
        t = np.asarray(data["t"], dtype=float)
        states = np.asarray(data["states"], dtype=float)
        start_et = float(data["start_et"])
        end_et = float(data["end_et"])
        cfg = replace(base, start_utc=str(data["start_utc"]))
        target_id = int(data["target_id"])
        primary_id = int(data["primary_id"])
        departure_id = int(data["departure_id"])
        t_ca = float(data["closest_approach_et"])
        periapsis = float(data["min_distance"])
    horizon = (end_et - start_et) / DAY + 30.0
    ctx = prepare(cfg, horizon)
    spline = make_interp_spline(t, states, k=min(3, len(t) - 1))
    return Scene(
        t=t, states=states, interpolator=spline,
        ephemeris=ctx.ephemeris, catalog=ctx.catalog,
        start_et=start_et, target_id=target_id, primary_id=primary_id,
        departure_id=departure_id, t_ca=t_ca, periapsis_m=periapsis,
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
