"""
Аналитические эталоны и заглушки для тестов.
Заглушка эфемерид позволяет проверять гравитацию и интегратор против
точных формул двух тел, не обращаясь к SPICE
"""

from typing import Sequence
import numpy as np
from dynamics.bodies import Body
from dynamics.gravity import NBodyField


MU_SUN: float = 1.3271244004193938e20
AU: float = 1.495978707e11
DAY: float = 86400.0


class StaticEphemeris:
    """
    Провайдер с неподвижными телами в гелиоцентрической СК
    Args:
        positions: Отображение NAIF ID -> радиус-вектор, м
    Returns:
        None
    """

    def __init__(self, positions: dict[int, np.ndarray]) -> None:
        """
        Фиксирует положения тел на все эпохи
        Args:
            positions: Отображение NAIF ID -> радиус-вектор, м
        Returns:
            None
        """
        self._ids = tuple(int(k) for k in positions)
        self._pos = np.array([positions[k] for k in self._ids], dtype=float)
        self._index = {b: k for k, b in enumerate(self._ids)}

    @property
    def naif_ids(self) -> tuple[int, ...]:
        """
        Упорядоченные NAIF ID тел
        Returns:
            Кортеж идентификаторов
        """
        return self._ids

    def positions(self, et: float) -> np.ndarray:
        """
        Положения всех тел
        Args:
            et: Эфемеридное время, с (игнорируется)
        Returns:
            Массив (n, 3), м
        """
        return self._pos.copy()

    def state(self, et: float, naif_id: int) -> np.ndarray:
        """
        Состояние тела с нулевой скоростью
        Args:
            et: Эфемеридное время, с (игнорируется)
            naif_id: NAIF ID тела
        Returns:
            Вектор [r, v] длины 6, (м, м/с)
        """
        pos = self._pos[self._index[int(naif_id)]]
        return np.concatenate((pos, np.zeros(3)))


def make_body(naif_id: int, gm: float, radius: float = 1.0e6,
              j2: float = 0.0, pole: np.ndarray | None = None) -> Body:
    """
    Собирает тело с заданными физическими параметрами
    Args:
        naif_id: NAIF ID тела
        gm: Гравитационный параметр, м^3/с^2
        radius: Экваториальный радиус, м
        j2: Второй зональный коэффициент
        pole: Единичный вектор полюса либо None
    Returns:
        Объект Body
    """
    return Body(naif_id=naif_id, name=f"Body{naif_id}", gm=gm,
                radius=radius, color="#FFFFFF", j2=j2, pole=pole,
                name_ru=f"Тело{naif_id}", glow="#FFFFFF",
                print_color="#000000", marker=50.0)


def sun_only_field(mu: float = MU_SUN) -> tuple[NBodyField, StaticEphemeris]:
    """
    Поле единственного Солнца - точная задача двух тел
    Args:
        mu: Гравитационный параметр Солнца, м^3/с^2
    Returns:
        Пара (поле, провайдер эфемерид)
    """
    eph = StaticEphemeris({10: np.zeros(3)})
    bodies = (make_body(10, mu, radius=6.957e8),)
    field = NBodyField(eph, bodies, relativity=False, indirect=False)
    return field, eph


def circular_state(mu: float, radius: float,
                   phase: float = 0.0) -> np.ndarray:
    """
    Состояние на круговой орбите в плоскости XY
    Args:
        mu: Гравитационный параметр центра, м^3/с^2
        radius: Радиус орбиты, м
        phase: Начальная фаза, рад
    Returns:
        Вектор [r, v] длины 6, (м, м/с)
    """
    speed = float(np.sqrt(mu / radius))
    c, s = np.cos(phase), np.sin(phase)
    return np.array([radius * c, radius * s, 0.0,
                     -speed * s, speed * c, 0.0])


def orbital_period(mu: float, radius: float) -> float:
    """
    Период круговой орбиты
    Args:
        mu: Гравитационный параметр центра, м^3/с^2
        radius: Радиус орбиты, м
    Returns:
        Период, с
    """
    return float(2.0 * np.pi * np.sqrt(radius ** 3 / mu))


def specific_energy(r: np.ndarray, v: np.ndarray, mu: float) -> np.ndarray:
    """
    Удельная энергия вдоль траектории
    Args:
        r: Положения, (n, 3), м
        v: Скорости, (n, 3), м/с
        mu: Гравитационный параметр центра, м^3/с^2
    Returns:
        Массив энергий, Дж/кг
    """
    return (0.5 * np.einsum("ij,ij->i", v, v)
            - mu / np.linalg.norm(r, axis=1))


def momentum_norm(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Модуль удельного момента импульса
    Args:
        r: Положения, (n, 3), м
        v: Скорости, (n, 3), м/с
    Returns:
        Массив модулей момента, м^2/с
    """
    return np.linalg.norm(np.cross(r, v), axis=1)


def relative_deviation(actual: np.ndarray, expected: np.ndarray) -> float:
    """
    Относительное отклонение в норме Фробениуса
    Args:
        actual: Фактический массив
        expected: Эталонный массив
    Returns:
        Относительное отклонение; 0 при нулевом эталоне и нулевом факте
    """
    scale = float(np.linalg.norm(expected))
    diff = float(np.linalg.norm(np.asarray(actual) - np.asarray(expected)))
    return diff / scale if scale > 0.0 else diff


def fd_gradient(field: NBodyField, t: float, r: np.ndarray,
                v: np.ndarray, step: float = 1.0) -> np.ndarray:
    """
    Градиент da/dr центральными конечными разностями
    Args:
        field: Модель поля
        t: Эфемеридное время, с
        r: Радиус-вектор, м
        v: Скорость, м/с
        step: Шаг возмущения координаты, м
    Returns:
        Матрица 3x3, 1/с^2
    """
    jac = np.zeros((3, 3))
    for j in range(3):
        delta = np.zeros(3)
        delta[j] = step
        plus = field.acceleration(t, r + delta, v)
        minus = field.acceleration(t, r - delta, v)
        jac[:, j] = (plus - minus) / (2.0 * step)
    return jac


def max_rel_drift(values: np.ndarray) -> float:
    """
    Максимальное относительное отклонение от начального значения
    Args:
        values: Ряд значений величины
    Returns:
        Максимальное относительное отклонение
    """
    return float(np.max(np.abs(values / values[0] - 1.0)))


def ids_except(catalog: Sequence[Body], keep: int) -> list[int]:
    """
    NAIF ID всех тел каталога кроме указанного
    Args:
        catalog: Каталог тел
        keep: NAIF ID сохраняемого тела
    Returns:
        Список остальных идентификаторов
    """
    return [b.naif_id for b in catalog if b.naif_id != keep]
