"""
Конфигурация миссии и визуализации: схема, загрузка YAML, валидация.
Внутренний контракт расчета плоский: СИ и радианы. Вложенный YAML с
километрами и градусами разбирается загрузчиком, который единственной
точкой знает про единицы.
Визуализация читается отдельным загрузчиком из того же файла: раздел
visualization описывается деревом dataclasses с умолчаниями, поэтому
в YAML можно переопределить любое подмножество полей
"""

import difflib
import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import (Any, Literal, Sequence, Union, get_args,
                    get_origin, get_type_hints)
import yaml
from .catalog import REFERENCE, SUN_ID, default_model_ids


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
    "mission", "model", "numerics", "paths", "visualization",
})
THEME_NAMES: tuple[str, ...] = ("science", "cosmic")
VIEW_NAMES: tuple[str, ...] = (
    "overview", "inner", "primary", "target", "follow", "free",
)
_AUTO_WORDS: frozenset[str] = frozenset({"auto", "automatic"})


# Расчет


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
        Загружает конфигурацию расчета из YAML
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
            raise ValueError(
                f"Неизвестные поля конфигурации: {sorted(unknown)}")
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


# Визуализация


@dataclass(frozen=True)
class DisplayConfig:
    """
    Выбор отображаемых тел.
    Автоматический выбор задается как null, так и строкой 'auto'
    Args:
        bodies: NAIF ID рисуемых тел; auto/null - все тела модели кроме Солнца
        labels: NAIF ID подписываемых тел; auto/null - планеты и роли миссии
        orbits: NAIF ID тел с рисуемой орбитой; auto/null - тела вокруг Солнца
        include_sun: Рисовать ли Солнце отдельными слоями свечения
    Returns:
        None
    """

    bodies: tuple[int, ...] | None = None
    labels: tuple[int, ...] | None = None
    orbits: tuple[int, ...] | None = None
    include_sun: bool = True


@dataclass(frozen=True)
class ViewsConfig:
    """
    Множители масштабов камеры
    Args:
        overview_margin: Полувысота обзора в долях максимального |r_КА|
        inner_au: Полувысота вида внутренней системы, а.е.
        primary_orbit_factor: Полувысота системного вида в радиусах орбиты
            цели вокруг ее центрального тела
        primary_max_fraction: Потолок системного вида в долях обзора
        target_radius_factor: Полувысота вида цели в радиусах цели
        zoom_min_radius_factor: Минимальная полувысота зума в радиусах цели
        zoom_max_factor: Максимальная полувысота зума в долях обзора
        follow_distance_divisor: Делитель расстояния до цели при следовании
        follow_min_radius_factor: Нижний предел следования в радиусах цели
        follow_max_fraction: Верхний предел следования в долях обзора
        damping: Коэффициент демпфирования камеры за кадр
        wheel_in: Множитель полувысоты при прокрутке вверх
        wheel_out: Множитель полувысоты при прокрутке вниз
    Returns:
        None
    """

    overview_margin: float = 1.20
    inner_au: float = 2.0
    primary_orbit_factor: float = 17.0
    primary_max_fraction: float = 0.9
    target_radius_factor: float = 14.0
    zoom_min_radius_factor: float = 1.5
    zoom_max_factor: float = 3.0
    follow_distance_divisor: float = 6.0
    follow_min_radius_factor: float = 3.5
    follow_max_fraction: float = 0.5
    damping: float = 0.30
    wheel_in: float = 0.80
    wheel_out: float = 1.25


@dataclass(frozen=True)
class WindowsConfig:
    """
    Временные окна в масштабах пролета.
    Масштаб пролета tau = r_peri / v_rel вычисляется из траектории.
    Все окна - множители tau, поэтому переносятся на любую миссию
    Args:
        approach_tau: Полуширина окна подхода в tau
        flyby_tau: Полуширина окна пролета в tau
        speed_zoom_tau: Полуширина врезки скорости в tau
        system_zoom_tau: Полуширина системного окна в tau
        near_radius_factor: Порог близости к цели в радиусах цели
    Returns:
        None
    """

    approach_tau: float = 1000.0
    flyby_tau: float = 16.0
    speed_zoom_tau: float = 1600.0
    system_zoom_tau: float = 2600.0
    near_radius_factor: float = 800.0


@dataclass(frozen=True)
class HudConfig:
    """
    Геометрия табло телеметрии в долях осей до масштаба
    Args:
        scale: Общий множитель размеров табло
        x: Левый край табло
        y: Верхний край табло
        width: Базовая ширина
        height: Базовая высота
        font: Базовый кегль строк
        linespacing: Межстрочный интервал строк
        pad: Базовый внутренний отступ по горизонтали
        value_x: Базовая правая граница колонки чисел
        unit_x: Базовая левая граница колонки единиц
        title_font: Базовый кегль заголовка
        phase_font: Базовый кегль плашки фазы
        foot_font: Базовый кегль подвала
        edge: Цвет рамки и разделителя
        unit_color: Цвет колонки единиц
    Returns:
        None
    """

    scale: float = 1.0 / 1.2
    x: float = 0.018
    y: float = 0.972
    width: float = 0.250
    height: float = 0.292
    font: float = 8.4
    linespacing: float = 1.70
    pad: float = 0.020
    value_x: float = 0.168
    unit_x: float = 0.178
    title_font: float = 7.8
    phase_font: float = 7.4
    foot_font: float = 7.0
    edge: str = "#1E4A66"
    unit_color: str = "#5F86A3"


@dataclass(frozen=True)
class AnimationConfig:
    """
    Параметры интерактивной анимации
    Args:
        frames: Общее число кадров
        fps: Частота кадров при сохранении GIF
        interval_ms: Интервал между кадрами, мс
        speed: Начальный темп, кадров за такт
        rate_min: Минимальный темп
        rate_max: Максимальный темп
        autopause: Останавливаться на максимальном сближении
        blit: Использовать блиттинг
        dpi: Разрешение фигуры
        figsize: Размер фигуры в дюймах
        seed: Зерно генератора фона
        stars: Число звезд фона
        twinkle: Число мерцающих звезд
        nebula: Рисовать туманность
        nebula_size: Сторона растра туманности, пиксели
        trail: Рисовать хвост зонда
        trail_window: Длина хвоста в кадрах
        glow: Рисовать свечение тел
        labels: Подписывать тела на сцене
        sparks: Включить частицы двигателя
        spark_capacity: Емкость пула частиц
        craft_scale: Размер силуэта зонда в долях полувысоты кадра
        size_cap: Потолок площади маркера тела, пункты^2
        glow_cap: Потолок площади свечения, пункты^2
        cruise_fraction: Доля кадров на крейсерский участок
        approach_fraction: Доля кадров на окно подхода
        view: Начальный вид камеры
        ui_band: Нижняя полоса интерфейса, доля осей
        button_x: Горизонтальные позиции кнопок видов
        autopause_x: Горизонтальная позиция кнопки автопаузы
        fast_stars: Число звезд в облегченном режиме
        hud: Геометрия табло телеметрии
    Returns:
        None
    """

    frames: int = 1800
    fps: int = 25
    interval_ms: int = 40
    speed: float = 1.0
    rate_min: float = 0.125
    rate_max: float = 8.0
    autopause: bool = True
    blit: bool = True
    dpi: int = 90
    figsize: tuple[float, float] = (12.0, 8.5)
    seed: int = 11
    stars: int = 600
    twinkle: int = 60
    nebula: bool = True
    nebula_size: int = 240
    trail: bool = True
    trail_window: int = 90
    glow: bool = True
    labels: bool = True
    sparks: bool = False
    spark_capacity: int = 36
    craft_scale: float = 0.018
    size_cap: float = 40000.0
    glow_cap: float = 60000.0
    cruise_fraction: float = 0.45
    approach_fraction: float = 0.25
    view: str = "overview"
    ui_band: float = 0.155
    button_x: tuple[float, ...] = (
        0.030, 0.150, 0.300, 0.415, 0.520, 0.665)
    autopause_x: float = 0.790
    fast_stars: int = 220
    hud: HudConfig = HudConfig()


@dataclass(frozen=True)
class FigureConfig:
    """
    Параметры одного статического графика
    Args:
        figsize: Размер фигуры в дюймах
        samples: Числа точек выборки; для графика расстояния три значения
            (крейсер, окно сближения, хвост), для остальных одно
        filename: Имя сохраняемого PNG
    Returns:
        None
    """

    figsize: tuple[float, float]
    samples: tuple[int, ...]
    filename: str


@dataclass(frozen=True)
class InfoPanelConfig:
    """
    Геометрия информационной плашки графиков в пунктах
    Args:
        pad: Внутренний отступ
        value_x: Правая граница колонки чисел
        unit_x: Левая граница колонки единиц
        width: Ширина плашки
        linespacing: Межстрочный интервал
    Returns:
        None
    """

    pad: float = 9.0
    value_x: float = 152.0
    unit_x: float = 159.0
    width: float = 196.0
    linespacing: float = 1.60


@dataclass(frozen=True)
class PlotMarkersConfig:
    """
    Площади маркеров на графиках, пункты^2
    Args:
        start: Маркер точки старта
        periapsis: Маркер перицентра на обзорном графике
        distance_periapsis: Маркер перицентра на графике расстояния
        system_periapsis: Маркер перицентра на системном графике
        primary: Маркер центрального тела
        target: Маркер цели на системном графике
    Returns:
        None
    """

    start: float = 70.0
    periapsis: float = 210.0
    distance_periapsis: float = 190.0
    system_periapsis: float = 230.0
    primary: float = 200.0
    target: float = 90.0


@dataclass(frozen=True)
class PlotNotesConfig:
    """
    Смещения выносок в пунктах
    Args:
        start: Выноска точки старта
        transfer_periapsis: Выноска перицентра на обзорном графике
        speed_max: Выноска максимума скорости
        speed_min: Выноска минимума скорости
        distance_periapsis: Выноска перицентра на графике расстояния
        system_periapsis: Выноска перицентра на системном графике
    Returns:
        None
    """

    start: tuple[float, float] = (18.0, -30.0)
    transfer_periapsis: tuple[float, float] = (-70.0, -34.0)
    speed_max: tuple[float, float] = (16.0, -14.0)
    speed_min: tuple[float, float] = (-16.0, 14.0)
    distance_periapsis: tuple[float, float] = (-18.0, 20.0)
    system_periapsis: tuple[float, float] = (20.0, -20.0)


@dataclass(frozen=True)
class PlotsConfig:
    """
    Параметры статических графиков
    Args:
        theme: Тема по умолчанию: science или cosmic
        out_dir: Каталог сохраняемых PNG
        cosmic_subdir: Подкаталог для космической темы при выводе обеих
        transfer: Обзорный график траектории
        speed: График гелиоцентрической скорости
        distance: График расстояния до цели
        system: График пролета в системе центрального тела
        overview_margin: Отступ кадра обзорного графика
        system_margin: Отступ кадра системного графика
        markers: Площади маркеров
        notes: Смещения выносок
        info_panel: Геометрия информационной плашки
    Returns:
        None
    """

    theme: str = "science"
    out_dir: Path = Path("images")
    cosmic_subdir: str = "cosmic"
    transfer: FigureConfig = FigureConfig(
        (11.5, 8.6), (1600,), "transfer_ecliptic.png")
    speed: FigureConfig = FigureConfig(
        (14.0, 5.6), (3000,), "speed_profile.png")
    distance: FigureConfig = FigureConfig(
        (11.5, 7.0), (2200, 2600, 500), "target_distance.png")
    system: FigureConfig = FigureConfig(
        (10.5, 8.6), (3200,), "primary_system.png")
    overview_margin: float = 1.18
    system_margin: float = 1.15
    markers: PlotMarkersConfig = PlotMarkersConfig()
    notes: PlotNotesConfig = PlotNotesConfig()
    info_panel: InfoPanelConfig = InfoPanelConfig()


@dataclass(frozen=True)
class VisualizationConfig:
    """
    Полная конфигурация отображения
    Args:
        display: Выбор отображаемых тел
        views: Множители масштабов камеры
        windows: Временные окна в масштабах пролета
        animation: Параметры интерактивной анимации
        plots: Параметры статических графиков
        themes: Точечные переопределения полей тем оформления
    Returns:
        None
    """

    display: DisplayConfig = DisplayConfig()
    views: ViewsConfig = ViewsConfig()
    windows: WindowsConfig = WindowsConfig()
    animation: AnimationConfig = AnimationConfig()
    plots: PlotsConfig = PlotsConfig()
    themes: dict[str, dict[str, Any]] = field(default_factory=dict)

    def resolve_display(self, catalog_ids: Sequence[int],
                        roles: Sequence[int] = ()) -> "DisplaySelection":
        """
        Разрешает списки отображения относительно каталога сцены.
        Списки, заданные как auto/null, выводятся из состава каталога:
        тела - все кроме Солнца, подписи и орбиты - тела, обращающиеся
        вокруг Солнца. Роли миссии всегда попадают в тела и подписи.
        В орбиты роли добавляются только для тел вокруг Солнца:
        гелиоцентрическая орбита спутника волнистая и ее эллипс
        повторял бы орбиту планеты
        Args:
            catalog_ids: NAIF ID тел, доступных в каталоге сцены
            roles: NAIF ID тел с ролью в миссии (отлет, цель, центр)
        Returns:
            Объект DisplaySelection с тремя согласованными списками
        """
        available = tuple(int(i) for i in catalog_ids)
        present = set(available)
        role_ids = tuple(int(i) for i in roles if int(i) in present)

        def pick(explicit: tuple[int, ...] | None,
                 auto: tuple[int, ...],
                 forced: tuple[int, ...]) -> tuple[int, ...]:
            base = auto if explicit is None else tuple(
                int(i) for i in explicit if int(i) in present)
            out = list(base)
            for role in forced:
                if role != SUN_ID and role not in out:
                    out.append(role)
            return tuple(out)

        bodies_auto = tuple(i for i in available if i != SUN_ID)
        planets = tuple(
            i for i in bodies_auto
            if REFERENCE[i].parent_id in (None, SUN_ID))
        orbit_roles = tuple(
            i for i in role_ids
            if REFERENCE[i].parent_id in (None, SUN_ID))
        return DisplaySelection(
            bodies=pick(self.display.bodies, bodies_auto, role_ids),
            labels=pick(self.display.labels, planets, role_ids),
            orbits=pick(self.display.orbits, planets, orbit_roles),
        )


@dataclass(frozen=True, slots=True)
class DisplaySelection:
    """
    Разрешенные списки отображаемых тел
    Args:
        bodies: Тела, рисуемые маркерами
        labels: Тела с текстовыми подписями
        orbits: Тела с рисуемой орбитой
    Returns:
        None
    """

    bodies: tuple[int, ...]
    labels: tuple[int, ...]
    orbits: tuple[int, ...]


# Разбор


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


def _unknown_hint(unknown: set[str], allowed: set[str],
                  where: str) -> ValueError:
    """
    Строит сообщение о неизвестных ключах с подсказкой
    Args:
        unknown: Найденные неизвестные ключи
        allowed: Допустимые ключи
        where: Путь к разделу для сообщения
    Returns:
        Исключение ValueError с перечислением и подсказками
    """
    hints = []
    for key in sorted(unknown):
        close = difflib.get_close_matches(key, sorted(allowed), n=1)
        hints.append(f"{key} (возможно, {close[0]})" if close else key)
    return ValueError(f"Неизвестные ключи в '{where}': " + ", ".join(hints))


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
        raise _unknown_hint(unknown, set(allowed), name)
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
                         and value.strip().lower() in _AUTO_WORDS):
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(
            "departure_normal: ожидалось 'auto' или список из трех чисел")
    vec = tuple(_as_float(v, "departure_normal") for v in value)
    if sum(v * v for v in vec) <= 0.0:
        raise ValueError("departure_normal: нулевой вектор")
    return vec


def _coerce(value: Any, tp: Any, where: str) -> Any:
    """
    Приводит значение YAML к объявленному типу поля.
    У необязательного поля (X | None) строка 'auto' означает None:
    автоматический выбор значения на стороне потребителя
    Args:
        value: Исходное значение
        tp: Объявленный тип поля dataclass
        where: Путь к полю для сообщения об ошибке
    Returns:
        Значение приведенного типа
    Raises:
        ValueError: При несоответствии типа или длины кортежа
    """
    if tp is Any:
        return value
    origin = get_origin(tp)
    if origin in (Union, UnionType):
        args = get_args(tp)
        if value is None:
            return None
        optional = type(None) in args
        if (optional and isinstance(value, str)
                and value.strip().lower() in _AUTO_WORDS):
            return None
        real = [a for a in args if a is not type(None)]
        return _coerce(value, real[0], where)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{where}: ожидался список, получено {value!r}")
        args = get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(v, args[0], where) for v in value)
        if len(value) != len(args):
            raise ValueError(
                f"{where}: ожидалось {len(args)} значений, "
                f"получено {len(value)}")
        return tuple(_coerce(v, a, where) for v, a in zip(value, args))
    if origin is dict:
        if not isinstance(value, dict):
            raise ValueError(f"{where}: ожидалось отображение")
        return value
    if tp is float:
        return _as_float(value, where)
    if tp is int:
        return _as_int(value, where)
    if tp is bool:
        return _as_bool(value, where)
    if tp is str:
        return str(value)
    if tp is Path:
        return Path(str(value))
    return value


def _build(cls: type, raw: dict[str, Any], where: str) -> Any:
    """
    Рекурсивно собирает dataclass из словаря поверх умолчаний
    Args:
        cls: Класс dataclass
        raw: Словарь переопределений
        where: Путь к разделу для сообщений об ошибках
    Returns:
        Экземпляр cls с примененными переопределениями
    Raises:
        ValueError: При неизвестных ключах или неверных типах
    """
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: ожидалось отображение")
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise _unknown_hint(unknown, known, where)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in raw:
            continue
        tp = hints[f.name]
        path = f"{where}.{f.name}"
        if isinstance(tp, type) and is_dataclass(tp):
            kwargs[f.name] = _build(tp, raw[f.name], path)
        else:
            kwargs[f.name] = _coerce(raw[f.name], tp, path)
    return cls(**kwargs)


def _read_yaml(path: Path) -> dict[str, Any]:
    """
    Читает YAML и проверяет состав верхнеуровневых разделов
    Args:
        path: Путь к YAML-файлу
    Returns:
        Словарь разделов конфигурации
    Raises:
        FileNotFoundError: Если файл не найден
        ValueError: При неверной структуре корня или неизвестных разделах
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
    return raw


def load_config(path: Path = DEFAULT_CONFIG_FILE) -> MissionConfig:
    """
    Читает YAML, переводит единицы и проверяет конфигурацию расчета
    Args:
        path: Путь к YAML-файлу
    Returns:
        Экземпляр MissionConfig в СИ и радианах
    Raises:
        FileNotFoundError: Если файл не найден
        ValueError: При ошибках структуры или значений
    """
    raw = _read_yaml(path)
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


def load_visualization_config(
        path: Path = DEFAULT_CONFIG_FILE) -> VisualizationConfig:
    """
    Читает раздел visualization поверх умолчаний схемы.
    Раздел необязателен: при его отсутствии возвращаются умолчания.
    Имена полей тем проверяются на стороне визуализации, поскольку
    описание темы принадлежит слою отображения, а не расчету
    Args:
        path: Путь к YAML-файлу
    Returns:
        Экземпляр VisualizationConfig
    Raises:
        FileNotFoundError: Если файл не найден
        ValueError: При ошибках структуры или значений
    """
    raw = _read_yaml(path)
    block = raw.get("visualization") or {}
    if not isinstance(block, dict):
        raise ValueError("Раздел 'visualization' должен быть отображением")
    cfg = _build(VisualizationConfig, block, "visualization")
    validate_visualization(cfg)
    return cfg


def validate(cfg: MissionConfig) -> None:
    """
    Проверяет физический и численный смысл конфигурации расчета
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
    if SUN_ID not in cfg.bodies:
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


def validate_visualization(cfg: VisualizationConfig) -> None:
    """
    Проверяет смысл параметров отображения
    Args:
        cfg: Разрешенная конфигурация визуализации
    Returns:
        None
    Raises:
        ValueError: При недопустимых значениях
    """
    for group in (cfg.display.bodies, cfg.display.labels, cfg.display.orbits):
        if group is None:
            continue
        for body in group:
            if body not in REFERENCE:
                raise ValueError(
                    f"visualization.display: тело {body} не в справочнике")
    v = cfg.views
    if v.overview_margin <= 1.0:
        raise ValueError("views.overview_margin должно быть больше единицы")
    for name in ("inner_au", "primary_orbit_factor", "target_radius_factor",
                 "zoom_min_radius_factor", "follow_distance_divisor",
                 "follow_min_radius_factor"):
        if getattr(v, name) <= 0.0:
            raise ValueError(f"views.{name} должно быть положительным")
    if not 0.0 < v.damping <= 1.0:
        raise ValueError("views.damping должно лежать в (0, 1]")
    if not 0.0 < v.wheel_in < 1.0:
        raise ValueError("views.wheel_in должно лежать в (0, 1)")
    if v.wheel_out <= 1.0:
        raise ValueError("views.wheel_out должно быть больше единицы")
    if v.zoom_max_factor <= 1.0:
        raise ValueError("views.zoom_max_factor должно быть больше единицы")
    for name in ("primary_max_fraction", "follow_max_fraction"):
        if not 0.0 < getattr(v, name) <= 1.0:
            raise ValueError(f"views.{name} должно лежать в (0, 1]")
    w = cfg.windows
    for name in ("approach_tau", "flyby_tau", "speed_zoom_tau",
                 "system_zoom_tau", "near_radius_factor"):
        if getattr(w, name) <= 0.0:
            raise ValueError(f"windows.{name} должно быть положительным")
    if w.flyby_tau >= w.approach_tau:
        raise ValueError("windows.flyby_tau должно быть меньше approach_tau")
    a = cfg.animation
    if a.frames < 8:
        raise ValueError("animation.frames должно быть не меньше 8")
    if a.fps < 1 or a.interval_ms < 1:
        raise ValueError(
            "animation.fps и interval_ms должны быть положительными")
    if not 0.0 < a.rate_min <= a.rate_max:
        raise ValueError("ожидается 0 < animation.rate_min <= rate_max")
    if a.cruise_fraction + a.approach_fraction >= 1.0:
        raise ValueError(
            "сумма долей кадров крейсера и подхода должна быть < 1")
    if a.cruise_fraction <= 0.0 or a.approach_fraction <= 0.0:
        raise ValueError("доли кадров должны быть положительными")
    if a.stars < 0 or a.twinkle < 0 or a.fast_stars < 0:
        raise ValueError("число звезд не может быть отрицательным")
    if a.nebula_size < 32:
        raise ValueError("animation.nebula_size должно быть не меньше 32")
    if a.trail_window < 2:
        raise ValueError("animation.trail_window должно быть не меньше 2")
    if a.spark_capacity < 1:
        raise ValueError("animation.spark_capacity должно быть положительным")
    if a.craft_scale <= 0.0 or a.size_cap <= 0.0 or a.glow_cap <= 0.0:
        raise ValueError("размеры зонда и потолки должны быть положительными")
    if a.view not in VIEW_NAMES:
        raise ValueError(f"animation.view: допустимы {VIEW_NAMES}")
    if not 0.0 < a.ui_band < 1.0:
        raise ValueError("animation.ui_band должно лежать в (0, 1)")
    if len(a.button_x) < 6:
        raise ValueError("animation.button_x: нужно не менее 6 позиций")
    if not 0.0 < a.autopause_x < 1.0:
        raise ValueError("animation.autopause_x должно лежать в (0, 1)")
    if a.dpi < 20:
        raise ValueError("animation.dpi должно быть не меньше 20")
    if len(a.figsize) != 2 or min(a.figsize) <= 0.0:
        raise ValueError("animation.figsize: два положительных числа")
    h = a.hud
    if h.scale <= 0.0:
        raise ValueError("animation.hud.scale должно быть положительным")
    for name in ("width", "height", "font", "linespacing", "pad",
                 "title_font", "phase_font", "foot_font"):
        if getattr(h, name) <= 0.0:
            raise ValueError(
                f"animation.hud.{name} должно быть положительным")
    if not h.pad < h.value_x < h.unit_x < h.width:
        raise ValueError(
            "animation.hud: ожидается pad < value_x < unit_x < width")
    p = cfg.plots
    if p.theme not in THEME_NAMES:
        raise ValueError(f"plots.theme: допустимы {THEME_NAMES}")
    for name in ("transfer", "speed", "distance", "system"):
        fig = getattr(p, name)
        if min(fig.figsize) <= 0.0:
            raise ValueError(f"plots.{name}.figsize: положительные числа")
        if not fig.samples or min(fig.samples) < 2:
            raise ValueError(f"plots.{name}.samples: значения не меньше 2")
        if not fig.filename:
            raise ValueError(f"plots.{name}.filename не может быть пустым")
    if len(p.distance.samples) != 3:
        raise ValueError(
            "plots.distance.samples: три значения (крейсер, окно, хвост)")
    for fig in (p.transfer, p.speed, p.system):
        if len(fig.samples) != 1:
            raise ValueError(
                "plots.*.samples: одно значение для этого графика")
    if p.overview_margin <= 1.0 or p.system_margin <= 1.0:
        raise ValueError("отступы кадра должны быть больше единицы")
    ip = p.info_panel
    if not 0.0 < ip.pad < ip.value_x < ip.unit_x < ip.width:
        raise ValueError(
            "plots.info_panel: ожидается pad < value_x < unit_x < width")
    if ip.linespacing <= 0.0:
        raise ValueError(
            "plots.info_panel.linespacing должно быть положительным")
    for name in ("start", "periapsis", "distance_periapsis",
                 "system_periapsis", "primary", "target"):
        if getattr(p.markers, name) <= 0.0:
            raise ValueError(
                f"plots.markers.{name} должно быть положительным")
    for theme, overrides in cfg.themes.items():
        if theme not in THEME_NAMES:
            raise ValueError(
                f"visualization.themes: допустимы {THEME_NAMES}")
        if not isinstance(overrides, dict):
            raise ValueError(
                f"visualization.themes.{theme}: ожидалось отображение")
