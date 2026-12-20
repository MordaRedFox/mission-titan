"""
Каталог притягивающих тел миссии.
Строит объекты Body из справочника catalog.REFERENCE, уточняя GM и
радиусы по загруженным SPICE-кернелам. Состав тел приходит из конфигурации,
данных конкретной миссии модуль не содержит
"""

import logging
from dataclasses import dataclass
from typing import Sequence
import numpy as np
import spiceypy as spice
from spiceypy.utils.exceptions import SpiceyError
from core.catalog import BodySpec, spec
from .kernels import bodvrd


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Body:
    """
    Небесное тело как источник гравитационного поля
    Args:
        naif_id: NAIF ID центра тела, используемый в динамике
        name: Латинское имя
        gm: Гравитационный параметр GM, м^3/с^2
        radius: Экваториальный радиус, м
        color: Цвет ядра для темной темы
        j2: Коэффициент J2 (0.0 - точечная масса)
        pole: Единичный вектор полюса в J2000 либо None
        name_ru: Русское имя в именительном падеже
        glow: Цвет свечения для темной темы
        print_color: Цвет для светлой темы
        marker: Базовая площадь маркера, пункты^2
        name_ru_gen: Русское имя в родительном падеже
        parent_id: NAIF ID центрального тела обращения
        has_rings: Рисовать ли кольца вокруг тела
    Returns:
        None
    """

    naif_id: int
    name: str
    gm: float
    radius: float
    color: str
    j2: float = 0.0
    pole: np.ndarray | None = None
    name_ru: str = ""
    glow: str = ""
    print_color: str = ""
    marker: float = 60.0
    name_ru_gen: str = ""
    parent_id: int | None = None
    has_rings: bool = False


def _lookup(entry: BodySpec, item: str, maxn: int) -> list[float] | None:
    """
    Ищет параметр тела по его ID и по alias центра планеты
    Args:
        entry: Справочная запись тела
        item: Имя параметра SPICE
        maxn: Максимальное число значений
    Returns:
        Список значений либо None
    """
    values = bodvrd(entry.naif_id, item, maxn)
    if values is None and entry.param_alias is not None:
        values = bodvrd(entry.param_alias, item, maxn)
    return values


def _pole(frame: str | None, et_ref: float) -> np.ndarray | None:
    """
    Возвращает единичный вектор полюса тела в J2000.
    Ориентация берется на опорную эпоху: прецессия полюсов планет за
    время миссии пренебрежимо мала для члена J2.
    Args:
        frame: Имя телофиксированной системы либо None
        et_ref: Опорная эпоха TDB, с
    Returns:
        Единичный вектор полюса либо None, если система недоступна
    """
    if frame is None:
        return None
    try:
        rot = np.asarray(spice.pxform(frame, "J2000", et_ref), float)
        pole = rot[:, 2].copy()
        return pole / np.linalg.norm(pole)
    except SpiceyError:
        return None


def build_catalog(ids: Sequence[int], et_ref: float,
                  oblateness: bool = True) -> tuple[Body, ...]:
    """
    Собирает каталог тел по списку NAIF ID
    Args:
        ids: NAIF ID тел в порядке вычисления ускорения
        et_ref: Эпоха TDB для ориентации полюсов, с
        oblateness: Учитывать ли J2 планет
    Returns:
        Кортеж объектов Body в том же порядке
    """
    catalog: list[Body] = []
    for naif_id in ids:
        entry = spec(int(naif_id))
        gm_values = _lookup(entry, "GM", 1)
        gm = gm_values[0] * 1.0e9 if gm_values else entry.gm
        radii = _lookup(entry, "RADII", 3)
        radius = radii[0] * 1000.0 if radii else entry.radius
        j2 = entry.j2 if oblateness else 0.0
        pole = _pole(entry.pole_frame, et_ref) if j2 > 0.0 else None
        if j2 > 0.0 and pole is None:
            logger.warning("%s: полюс недоступен, J2 отключен", entry.name)
            j2 = 0.0
        catalog.append(Body(
            naif_id=entry.naif_id, name=entry.name, gm=gm, radius=radius,
            color=entry.color, j2=j2, pole=pole, name_ru=entry.name_ru,
            glow=entry.glow, print_color=entry.print_color,
            marker=entry.marker, name_ru_gen=entry.name_ru_gen,
            parent_id=entry.parent_id, has_rings=entry.has_rings,
        ))
    return tuple(catalog)


def find(catalog: Sequence[Body], naif_id: int) -> Body:
    """
    Находит тело в каталоге по NAIF ID
    Args:
        catalog: Каталог тел
        naif_id: Искомый NAIF ID
    Returns:
        Объект Body
    Raises:
        KeyError: Если тело отсутствует в каталоге
    """
    for body in catalog:
        if body.naif_id == naif_id:
            return body
    raise KeyError(f"Тело {naif_id} отсутствует в каталоге")
