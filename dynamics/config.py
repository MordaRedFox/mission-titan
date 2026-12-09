"""
Конфигурация миссии: единый источник параметров вместо глобалов
"""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class MissionConfig:
    """
    Параметры сценария перелета и численного решения
    Args:
        start_utc: Эпоха старта в UTC (ISO 8601)
        flight_days: Номинальное время перелета по Ламберту, сут
        post_flight_days: Запас интегрирования после прицеливания, сут
        parking_altitude: Высота парковочной орбиты тела отлета, м
        departure_id: NAIF ID тела отлета
        target_id: NAIF ID целевого тела
        primary_id: NAIF ID центрального тела цели (для сферы Хилла)
        aim_altitude: Желаемая высота перицентра у цели, м; None - попадание
        b_plane_angle: Угол точки прицеливания в B-плоскости, рад.
        aim_refine_iters: Число внешних уточнений радиуса перицентра
        continuation_start: Начальный радиус лестницы продолжения, м
        capture_apoapsis: Апоцентр целевой орбиты захвата, м
        rtol: Относительный допуск интегратора. Значение 1e-13 выбрано
            по измерениям: при 1e-10 ошибка перицентра достигает 11 км,
            а расчет идет в 4 раза дольше из-за срывов метода Ньютона
        correction_tol_m: Допустимая невязка пристрелки, м
        max_iterations: Максимум итераций Ньютона на этап
        max_dv: Ограничение нормы поправки скорости за итерацию, м/с
        relativity: Учитывать 1PN поправку Солнца
        oblateness: Учитывать J2 планет
        segment_days: Интервал аппроксимации эфемерид, сут
        degree: Минимальная степень полинома Чебышева
        kernel_dir: Каталог кернелов
        cache_dir: Каталог кэша таблиц
        output_file: Путь сохраняемой траектории (.npz)
        report_file: Путь текстового отчета
        mode: Баллистическая схема ('flyby' или 'orbiter')
    Returns:
        None
    """

    start_utc: str = "2027-08-01T00:00:00"
    flight_days: float = 870.0
    post_flight_days: float = 30.0
    parking_altitude: float = 10_000e3
    departure_id: int = 301
    target_id: int = 606
    primary_id: int = 699
    aim_altitude: float | None = 1_000e3
    b_plane_angle: float = 0.0
    aim_refine_iters: int = 2
    continuation_start: float = 500_000e3
    capture_apoapsis: float = 20_000e3
    rtol: float = 1e-13
    correction_tol_m: float = 1.0e3
    max_iterations: int = 12
    max_dv: float = 1_000.0
    relativity: bool = True
    oblateness: bool = True
    segment_days: float = 2.0
    degree: int = 8
    kernel_dir: Path = Path("data/ephemeris")
    cache_dir: Path = Path("data/cache")
    output_file: Path = Path("data/trajectory/trajectory.npz")
    report_file: Path = Path("data/reports/titan_flight_report.txt")
    mode: Literal["flyby", "orbiter"] = "flyby"

    @classmethod
    def from_json(cls, path: Path) -> "MissionConfig":
        """
        Загружает конфигурацию из JSON поверх значений по умолчанию
        Args:
            path: Путь к JSON-файлу
        Returns:
            Экземпляр MissionConfig
        Raises:
            ValueError: Если в файле есть неизвестные поля
        """
        raw: dict[str, Any] = json.loads(Path(path).read_text("utf-8"))
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Неизвестные поля конфигурации: {unknown}")
        for key in ("kernel_dir", "cache_dir", "output_file", "report_file"):
            if key in raw:
                raw[key] = Path(raw[key])
        return cls(**raw)
