"""
Справочник небесных тел: константы и метаданные отображения.
Данные здесь справочные, а не параметры миссии: GM и радиусы согласованы
с DE440 и sat441 и служат резервом при отсутствии PCK. Выбор тел для
конкретной миссии задается в mission.yaml (раздел model.bodies), а выбор
отображаемых тел - в разделе visualization.display
"""

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True, slots=True)
class BodySpec:
    """
    Справочная запись о небесном теле
    Args:
        naif_id: NAIF ID центра тела, используемый в динамике
        name: Латинское имя, совместимое с SPICE
        name_ru: Русское имя в именительном падеже
        name_ru_gen: Русское имя в родительном падеже
        gm: Резервный гравитационный параметр, м^3/с^2
        radius: Резервный экваториальный радиус, м
        color: Цвет ядра в темной теме
        glow: Цвет свечения в темной теме
        print_color: Цвет для светлой темы и печати
        marker: Базовая площадь маркера, пункты^2
        j2: Второй зональный коэффициент (0.0 - точечная масса)
        pole_frame: Телофиксированная система для ориентации полюса
        param_alias: NAIF ID центра планеты для поиска констант
        parent_id: NAIF ID центрального тела обращения; None для Солнца
        has_rings: Рисовать ли кольца вокруг тела
    Returns:
        None
    """

    naif_id: int
    name: str
    name_ru: str
    name_ru_gen: str
    gm: float
    radius: float
    color: str
    glow: str
    print_color: str
    marker: float
    j2: float = 0.0
    pole_frame: str | None = None
    param_alias: int | None = None
    parent_id: int | None = None
    has_rings: bool = False


# Колонки: id, name, name_ru, name_ru_gen, gm, radius, color, glow,
#          print_color, marker, j2, pole_frame, param_alias, parent_id,
#          has_rings.
_ROWS: Final[tuple[tuple, ...]] = (
    (10, "Sun", "Солнце", "Солнца", 1.3271244004193938e20, 6.957e8,
     "#FFFDF5", "#FF7A00", "#F2C230", 180.0,
     0.0, None, None, None, False),
    (1, "Mercury", "Меркурий", "Меркурия", 2.2031868551e13, 2.4397e6,
     "#C2B2A3", "#8C7B6B", "#8C7853", 46.0,
     0.0, None, 199, 10, False),
    (2, "Venus", "Венера", "Венеры", 3.2485859200e14, 6.0518e6,
     "#FFD166", "#FF9F1C", "#C9A227", 84.0,
     0.0, None, 299, 10, False),
    (399, "Earth", "Земля", "Земли", 3.98600435507e14, 6.3781366e6,
     "#3FA9F5", "#00E5FF", "#2E6F9E", 98.0,
     1.08262668e-3, "IAU_EARTH", None, 10, False),
    (301, "Moon", "Луна", "Луны", 4.902800066e12, 1.7374e6,
     "#DDE3EE", "#8FA3C8", "#7F8C8D", 34.0,
     0.0, None, None, 399, False),
    (4, "Mars", "Марс", "Марса", 4.2828375816e13, 3.39619e6,
     "#FF5A36", "#FF2D00", "#A63D2F", 68.0,
     0.0, None, 499, 10, False),
    (5, "Jupiter", "Юпитер", "Юпитера", 1.26686531900e17, 7.1492e7,
     "#FFA94D", "#FF7B00", "#B07D3B", 205.0,
     1.4696430e-2, "IAU_JUPITER", 599, 10, False),
    (699, "Saturn", "Сатурн", "Сатурна", 3.7931206234e16, 6.0268e7,
     "#FFE08A", "#FFC247", "#BFA46F", 170.0,
     1.6290710e-2, "IAU_SATURN", None, 10, True),
    (603, "Tethys", "Тефия", "Тефии", 4.1213528e10, 5.311e5,
     "#DDDDDD", "#AAAAAA", "#9AA5AD", 30.0,
     0.0, None, None, 699, False),
    (604, "Dione", "Диона", "Дионы", 7.3116366e10, 5.614e5,
     "#DDDDDD", "#AAAAAA", "#9AA5AD", 32.0,
     0.0, None, None, 699, False),
    (605, "Rhea", "Рея", "Реи", 1.5394246e11, 7.635e5,
     "#DDDDDD", "#AAAAAA", "#9AA5AD", 36.0,
     0.0, None, None, 699, False),
    (606, "Titan", "Титан", "Титана", 8.978138376543e12, 2.57473e6,
     "#E8873A", "#FF9F1C", "#C1662F", 44.0,
     0.0, None, None, 699, False),
    (608, "Iapetus", "Япет", "Япета", 1.2051510e11, 7.343e5,
     "#DDDDDD", "#AAAAAA", "#9AA5AD", 34.0,
     0.0, None, None, 699, False),
    (7, "Uranus", "Уран", "Урана", 5.793951256e15, 2.5559e7,
     "#7FDBFF", "#39B7E0", "#5FA8C4", 120.0,
     0.0, None, 799, 10, False),
    (8, "Neptune", "Нептун", "Нептуна", 6.83509997e15, 2.4764e7,
     "#4169E1", "#2A4FC0", "#3B5FA8", 118.0,
     0.0, None, 899, 10, False),
    # Дополнительные тела: в модель по умолчанию не входят
    # Спутники Юпитера требуют кернела jup365.bsp
    (501, "Io", "Ио", "Ио", 5.959916033410404e12, 1.82149e6,
     "#FFD24A", "#FFA000", "#C9A227", 40.0,
     0.0, None, None, 5, False),
    (502, "Europa", "Европа", "Европы", 3.202738774922892e12, 1.5608e6,
     "#CDB79E", "#E8DCC8", "#A89684", 38.0,
     0.0, None, None, 5, False),
    (503, "Ganymede", "Ганимед", "Ганимеда", 9.887834453334144e12,
     2.6312e6, "#8B7D6B", "#B5A48E", "#7A6C5C", 46.0,
     0.0, None, None, 5, False),
    (504, "Callisto", "Каллисто", "Каллисто", 7.179289361397270e12,
     2.4103e6, "#6E5F4E", "#9C8B76", "#5E5142", 44.0,
     0.0, None, None, 5, False),
    (602, "Enceladus", "Энцелад", "Энцелада", 7.210367083338187e9,
     2.521e5, "#F0F8FF", "#C8E8FF", "#B8C8D4", 24.0,
     0.0, None, None, 699, False),
)


REFERENCE: dict[int, BodySpec] = {
    row[0]: BodySpec(*row) for row in _ROWS
}
# Состав модели по умолчанию: воспроизводит валидированный набор 15 тел
DEFAULT_MODEL_IDS: tuple[int, ...] = (
    10, 1, 2, 399, 301, 4, 5, 699, 603, 604, 605, 606, 608, 7, 8,
)
SUN_ID: int = 10


def spec(naif_id: int) -> BodySpec:
    """
    Возвращает справочную запись тела
    Args:
        naif_id: NAIF ID тела
    Returns:
        Объект BodySpec
    Raises:
        KeyError: Если тело отсутствует в справочнике
    """
    key = int(naif_id)
    if key not in REFERENCE:
        known = ", ".join(str(k) for k in sorted(REFERENCE))
        raise KeyError(
            f"Тело {key} отсутствует в справочнике. Доступны: {known}")
    return REFERENCE[key]


def name_ru(naif_id: int) -> str:
    """
    Возвращает русское имя тела в именительном падеже
    Args:
        naif_id: NAIF ID тела
    Returns:
        Русское имя либо строковое представление ID
    """
    entry = REFERENCE.get(int(naif_id))
    return entry.name_ru if entry is not None else str(naif_id)


def name_ru_gen(naif_id: int) -> str:
    """
    Возвращает русское имя тела в родительном падеже
    Args:
        naif_id: NAIF ID тела
    Returns:
        Имя в родительном падеже либо строковое представление ID
    """
    entry = REFERENCE.get(int(naif_id))
    return entry.name_ru_gen if entry is not None else str(naif_id)


def parent_of(naif_id: int) -> int | None:
    """
    Возвращает центральное тело обращения
    Args:
        naif_id: NAIF ID тела
    Returns:
        NAIF ID родителя либо None (Солнце или неизвестное тело)
    """
    entry = REFERENCE.get(int(naif_id))
    return entry.parent_id if entry is not None else None


def has_rings(naif_id: int) -> bool:
    """
    Признак наличия рисуемых колец
    Args:
        naif_id: NAIF ID тела
    Returns:
        True, если вокруг тела следует рисовать кольца
    """
    entry = REFERENCE.get(int(naif_id))
    return bool(entry.has_rings) if entry is not None else False


def default_model_ids() -> tuple[int, ...]:
    """
    Возвращает состав притягивающих тел по умолчанию
    Returns:
        Кортеж NAIF ID в каноническом порядке
    """
    return DEFAULT_MODEL_IDS
