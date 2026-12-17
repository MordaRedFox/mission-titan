"""
Конфигурация миссии: схема, загрузка YAML и валидация.
Внутренний контракт плоский: СИ и радианы. Вложенный YAML с километрами
и градусами разбирается загрузчиком, который единственной точкой знает
про единицы. Данных конкретной миссии модуль не содержит: обязательные
поля приходят из файла
"""

import difflib
import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal
import yaml
from .catalog import REFERENCE, default_model_ids


DEFAULT_CONFIG_FILE: Path = Path("mission.yaml")
_MISSION_KEYS: frozenset[str] = frozenset({
    "name", "mode", "start_utc", "flight_days", "post_flight_days",
    "prograde", "departure_id", "parking_altitude_km", "departure_normal",
    "target_id", "primary_id", "aim_altitude_km", "b_plane_angle_deg",
    "capture_apoapsis_km",
})
_MISSION_REQUIRED: frozenset[str] = frozenset({
    "start_utc", "flight_days", "departure_id", "target_id", "primary_id",
    "parking_altitude_km", "aim_altitude_km", "capture_apoapsis_km",
})
_MODEL_KEYS: frozenset[str] = frozenset({
    "bodies", "relativity", "oblateness",
})
_NUMERICS_KEYS: frozenset[str] = frozenset({
    "rtol", "correction_tol_m", "max_iterations", "max_dv",
    "aim_refine_iters", "continuation_start_km", "continuation_ratio",
    "guard_radius_factor", "floor_radius_factor", "impact_radius_factor",
    "periapsis_tol_rel", "periapsis_tol_min_m", "lambert_check_tol",
    "segment_days", "degree", "margin_days",
})
_PATHS_KEYS: frozenset[str] = frozenset({
    "kernel_dir", "cache_dir", "output_file", "report_file",
})
_SECTIONS: frozenset[str] = frozenset({
    "mission", "model", "numerics", "paths",
})


@dataclass(frozen=True)
class MissionConfig:
    """
    Разрешенные параметры сценария в СИ и радианах
    Args:
        start_utc: Эпоха старта в UTC (ISO 8601)
        flight_days: Номинальное время перелета по Ламберту, сут
        departure_id: NAIF ID тела отлета
        target_id: NAIF ID целевого тела
        primary_id: NAIF ID центрального тела цели
        parking_altitude: Высота парковочной орбиты отлета, м
        aim_altitude: Желаемая высота перицентра у цели, м; None - попадание
        capture_apoapsis: Апоцентр целевой орбиты захвата, м
        bodies: NAIF ID притягивающих тел в порядке вычисления
        name: Человекочитаемое имя миссии
        mode: Баллистическая схема ('flyby' или 'orbiter')
        prograde: Прямая ветвь переноса в задаче Ламберта
        post_flight_days: Запас интегрирования после прицеливания, сут
        b_plane_angle: Угол точки прицеливания в B-плоскости, рад
        departure_normal: Нормаль плоскости отлета; None - выбор по умолчанию
        relativity: Учитывать 1PN поправку Солнца
        oblateness: Учитывать J2 планет
        rtol: Относительный допуск интегратора
        correction_tol_m: Допустимая невязка пристрелки, м
        max_iterations: Максимум итераций Ньютона на этап
        max_dv: Ограничение нормы поправки скорости за итерацию, м/с
        aim_refine_iters: Число внешних уточнений радиуса перицентра
        continuation_start: Начальный радиус лестницы продолжения, м
        continuation_ratio: Делитель радиуса на ступень лестницы
        guard_radius_factor: Доля радиуса цели для защитного события
        floor_radius_factor: Доля радиуса цели как минимальный радиус
        impact_radius_factor: Доля радиуса цели для события столкновения
        periapsis_tol_rel: Допуск перицентра относительно целевой высоты
        periapsis_tol_min_m: Нижний порог допуска перицентра, м
        lambert_check_tol: Порог проверки инвариантов Ламберта
        segment_days: Интервал аппроксимации эфемерид, сут
        degree: Минимальная степень полинома Чебышева
        margin_days: Поля покрытия эфемерид, сут
        kernel_dir: Каталог кернелов
        cache_dir: Каталог кэша таблиц
        output_file: Путь сохраняемой траектории (.npz)
        report_file: Путь текстового отчета
    Returns:
        None
    """

    start_utc: str
    flight_days: float
    departure_id: int
    target_id: int
    primary_id: int
    parking_altitude: float
    aim_altitude: float | None
    capture_apoapsis: float
    bodies: tuple[int, ...] = default_model_ids()
    name: str = ""
    mode: Literal["flyby", "orbiter"] = "flyby"
    prograde: bool = True
    post_flight_days: float = 30.0
    b_plane_angle: float = 0.0
    departure_normal: tuple[float, float, float] | None = None
    relativity: bool = True
    oblateness: bool = True
    rtol: float = 1e-13
    correction_tol_m: float = 1.0e3
    max_iterations: int = 12
    max_dv: float = 1.0e3
    aim_refine_iters: int = 2
    continuation_start: float = 500_000e3
    continuation_ratio: float = 20.0
    guard_radius_factor: float = 0.7
    floor_radius_factor: float = 0.9
    impact_radius_factor: float = 0.98
    periapsis_tol_rel: float = 0.02
    periapsis_tol_min_m: float = 1.0e3
    lambert_check_tol: float = 1.0e-8
    segment_days: float = 2.0
    degree: int = 8
    margin_days: float = 30.0
    kernel_dir: Path = Path("data/ephemeris")
    cache_dir: Path = Path("data/cache")
    output_file: Path = Path("data/trajectory/trajectory.npz")
    report_file: Path = Path("data/reports/mission.txt")

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_CONFIG_FILE) -> "MissionConfig":
        """
        Загружает конфигурацию из YAML
        Args:
            path: Путь к YAML-файлу
        Returns:
            Экземпляр MissionConfig
        """
        return load_config(path)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MissionConfig":
        """
        Собирает конфигурацию из плоского словаря в СИ
        Args:
            raw: Отображение имен полей на значения
        Returns:
            Экземпляр MissionConfig
        Raises:
            ValueError: Если есть неизвестные поля
        """
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Неизвестные поля конфигурации: {sorted(unknown)}")
        data = dict(raw)
        for key in ("kernel_dir", "cache_dir", "output_file", "report_file"):
            if key in data:
                data[key] = Path(data[key])
        if "bodies" in data:
            data["bodies"] = tuple(int(v) for v in data["bodies"])
        if data.get("departure_normal") is not None:
            data["departure_normal"] = tuple(
                float(v) for v in data["departure_normal"])
        cfg = cls(**data)
        validate(cfg)
        return cfg

    @classmethod
    def from_json(cls, path: Path) -> "MissionConfig":
        """
        Загружает плоскую конфигурацию в СИ из JSON
        Args:
            path: Путь к JSON-файлу
        Returns:
            Экземпляр MissionConfig
        """
        raw = json.loads(Path(path).read_text("utf-8"))
        return cls.from_dict(raw)


def _as_float(value: Any, key: str) -> float:
    """
    Приводит значение к float, включая научную нотацию из YAML.
    PyYAML отдает '1e-13' строкой, поэтому строки тоже принимаются
    Args:
        value: Исходное значение
        key: Имя ключа для сообщения об ошибке
    Returns:
        Число с плавающей точкой
    Raises:
        ValueError: Если значение не число
    """
    if isinstance(value, bool):
        raise ValueError(f"{key}: ожидалось число, получено логическое")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            pass
    raise ValueError(f"{key}: ожидалось число, получено {value!r}")


def _as_int(value: Any, key: str) -> int:
    """
    Приводит значение к целому
    Args:
        value: Исходное значение
        key: Имя ключа для сообщения об ошибке
    Returns:
        Целое число
    Raises:
        ValueError: Если значение не целое
    """
    number = _as_float(value, key)
    if abs(number - round(number)) > 1e-9:
        raise ValueError(f"{key}: ожидалось целое, получено {value!r}")
    return int(round(number))


def _as_bool(value: Any, key: str) -> bool:
    """
    Приводит значение к логическому
    Args:
        value: Исходное значение
        key: Имя ключа для сообщения об ошибке
    Returns:
        Логическое значение
    Raises:
        ValueError: Если значение не логическое
    """
    if isinstance(value, bool):
        return value
    raise ValueError(f"{key}: ожидалось true или false, получено {value!r}")


def _section(raw: dict[str, Any], name: str, allowed: frozenset[str],
             required: frozenset[str] = frozenset()) -> dict[str, Any]:
    """
    Извлекает раздел конфига с проверкой ключей
    Args:
        raw: Полный словарь конфига
        name: Имя раздела
        allowed: Допустимые ключи раздела
        required: Обязательные ключи раздела
    Returns:
        Словарь раздела
    Raises:
        ValueError: При неизвестных или отсутствующих ключах
    """
    block = raw.get(name)
    if block is None:
        if required:
            raise ValueError(f"Отсутствует обязательный раздел '{name}'")
        return {}
    if not isinstance(block, dict):
        raise ValueError(f"Раздел '{name}' должен быть отображением")
    unknown = set(block) - allowed
    if unknown:
        hints = []
        for key in sorted(unknown):
            close = difflib.get_close_matches(key, sorted(allowed), n=1)
            hints.append(f"{key} (возможно, {close[0]})" if close else key)
        raise ValueError(
            f"Неизвестные ключи в '{name}': " + ", ".join(hints))
    missing = required - set(block)
    if missing:
        raise ValueError(
            f"В разделе '{name}' не хватает ключей: {sorted(missing)}")
    return block


def _normal(value: Any) -> tuple[float, float, float] | None:
    """
    Разбирает нормаль плоскости отлета
    Args:
        value: Строка 'auto' либо список из трех чисел
    Returns:
        Кортеж из трех компонент либо None для автоматического выбора
    Raises:
        ValueError: При неверном формате или нулевой длине
    """
    if value is None or (isinstance(value, str)
                         and value.strip().lower() == "auto"):
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(
            "departure_normal: ожидалось 'auto' или список из трех чисел")
    vec = tuple(_as_float(v, "departure_normal") for v in value)
    if sum(v * v for v in vec) <= 0.0:
        raise ValueError("departure_normal: нулевой вектор")
    return vec


def load_config(path: Path = DEFAULT_CONFIG_FILE) -> MissionConfig:
    """
    Читает YAML, переводит единицы и проверяет конфигурацию
    Args:
        path: Путь к YAML-файлу
    Returns:
        Экземпляр MissionConfig в СИ и радианах
    Raises:
        FileNotFoundError: Если файл не найден
        ValueError: При ошибках структуры или значений
    """
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"Конфигурация не найдена: {file}")
    raw = yaml.safe_load(file.read_text("utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Корень конфигурации должен быть отображением")
    unknown = set(raw) - _SECTIONS
    if unknown:
        raise ValueError(f"Неизвестные разделы: {sorted(unknown)}")
    m = _section(raw, "mission", _MISSION_KEYS, _MISSION_REQUIRED)
    mo = _section(raw, "model", _MODEL_KEYS, frozenset({"bodies"}))
    nu = _section(raw, "numerics", _NUMERICS_KEYS)
    pa = _section(raw, "paths", _PATHS_KEYS)
    ids = mo["bodies"]
    if not isinstance(ids, (list, tuple)) or not ids:
        raise ValueError("model.bodies: ожидался непустой список NAIF ID")
    aim = m["aim_altitude_km"]
    data: dict[str, Any] = {
        "start_utc": str(m["start_utc"]),
        "flight_days": _as_float(m["flight_days"], "flight_days"),
        "departure_id": _as_int(m["departure_id"], "departure_id"),
        "target_id": _as_int(m["target_id"], "target_id"),
        "primary_id": _as_int(m["primary_id"], "primary_id"),
        "parking_altitude":
            _as_float(m["parking_altitude_km"], "parking_altitude_km") * 1e3,
        "aim_altitude":
            None if aim is None else _as_float(aim, "aim_altitude_km") * 1e3,
        "capture_apoapsis":
            _as_float(m["capture_apoapsis_km"], "capture_apoapsis_km") * 1e3,
        "bodies": tuple(_as_int(v, "model.bodies") for v in ids),
        "name": str(m.get("name", "")),
        "mode": str(m.get("mode", "flyby")),
        "prograde": _as_bool(m.get("prograde", True), "prograde"),
        "post_flight_days":
            _as_float(m.get("post_flight_days", 30.0), "post_flight_days"),
        "b_plane_angle":
            _as_float(m.get("b_plane_angle_deg", 0.0),
                      "b_plane_angle_deg") * 3.141592653589793 / 180.0,
        "departure_normal": _normal(m.get("departure_normal", "auto")),
        "relativity": _as_bool(mo.get("relativity", True), "relativity"),
        "oblateness": _as_bool(mo.get("oblateness", True), "oblateness"),
    }
    if "rtol" in nu:
        data["rtol"] = _as_float(nu["rtol"], "rtol")
    if "correction_tol_m" in nu:
        data["correction_tol_m"] = _as_float(
            nu["correction_tol_m"], "correction_tol_m")
    if "max_iterations" in nu:
        data["max_iterations"] = _as_int(nu["max_iterations"],
                                         "max_iterations")
    if "max_dv" in nu:
        data["max_dv"] = _as_float(nu["max_dv"], "max_dv")
    if "aim_refine_iters" in nu:
        data["aim_refine_iters"] = _as_int(nu["aim_refine_iters"],
                                           "aim_refine_iters")
    if "continuation_start_km" in nu:
        data["continuation_start"] = _as_float(
            nu["continuation_start_km"], "continuation_start_km") * 1e3
    for key in ("continuation_ratio", "guard_radius_factor",
                "floor_radius_factor", "impact_radius_factor",
                "periapsis_tol_rel", "periapsis_tol_min_m",
                "lambert_check_tol", "segment_days", "margin_days"):
        if key in nu:
            data[key] = _as_float(nu[key], key)
    if "degree" in nu:
        data["degree"] = _as_int(nu["degree"], "degree")
    for key in ("kernel_dir", "cache_dir", "output_file", "report_file"):
        if key in pa:
            data[key] = Path(str(pa[key]))
    cfg = MissionConfig(**data)
    validate(cfg)
    return cfg


def validate(cfg: MissionConfig) -> None:
    """
    Проверяет физический и численный смысл конфигурации
    Args:
        cfg: Разрешенная конфигурация
    Returns:
        None
    Raises:
        ValueError: При недопустимых значениях
    """
    if cfg.mode not in ("flyby", "orbiter"):
        raise ValueError(f"mode: ожидалось flyby или orbiter, got {cfg.mode}")
    if cfg.flight_days <= 0.0:
        raise ValueError("flight_days должно быть положительным")
    if cfg.post_flight_days < 0.0:
        raise ValueError("post_flight_days не может быть отрицательным")
    if cfg.parking_altitude <= 0.0:
        raise ValueError("parking_altitude_km должно быть положительным")
    if cfg.aim_altitude is not None and cfg.aim_altitude < 0.0:
        raise ValueError("aim_altitude_km не может быть отрицательным")
    if cfg.capture_apoapsis <= 0.0:
        raise ValueError("capture_apoapsis_km должно быть положительным")
    if not cfg.bodies:
        raise ValueError("model.bodies не может быть пустым")
    for body in cfg.bodies:
        if body not in REFERENCE:
            raise ValueError(f"model.bodies: тело {body} не в справочнике")
    if len(set(cfg.bodies)) != len(cfg.bodies):
        raise ValueError("model.bodies содержит повторы")
    if 10 not in cfg.bodies:
        raise ValueError("model.bodies должен включать Солнце (10)")
    for role, body in (("departure_id", cfg.departure_id),
                       ("target_id", cfg.target_id),
                       ("primary_id", cfg.primary_id)):
        if body not in cfg.bodies:
            raise ValueError(
                f"{role}={body} отсутствует в model.bodies: "
                f"тело обязано притягивать")
    if cfg.departure_id == cfg.target_id:
        raise ValueError("departure_id и target_id совпадают")
    if cfg.target_id == cfg.primary_id:
        raise ValueError("target_id и primary_id совпадают")
    if not 0.0 < cfg.guard_radius_factor < cfg.floor_radius_factor:
        raise ValueError("ожидается 0 < guard_radius_factor < "
                         "floor_radius_factor")
    if not cfg.floor_radius_factor < cfg.impact_radius_factor <= 1.0:
        raise ValueError("ожидается floor_radius_factor < "
                         "impact_radius_factor <= 1")
    if cfg.continuation_ratio <= 1.0:
        raise ValueError("continuation_ratio должно быть больше единицы")
    if cfg.continuation_start <= 0.0:
        raise ValueError("continuation_start_km должно быть положительным")
    if cfg.max_iterations < 1 or cfg.aim_refine_iters < 0:
        raise ValueError("недопустимое число итераций")
    if cfg.max_dv <= 0.0 or cfg.correction_tol_m <= 0.0:
        raise ValueError("допуски коррекции должны быть положительными")
    if cfg.rtol <= 0.0:
        raise ValueError("rtol должно быть положительным")
    if cfg.segment_days <= 0.0 or cfg.degree < 1:
        raise ValueError("недопустимые параметры эфемерид")
    if cfg.margin_days < 0.0:
        raise ValueError("margin_days не может быть отрицательным")
