"""
Системы координат: свойства поворота J2000 <-> эклиптика
"""

import math
import numpy as np
import pytest
from dynamics.frames import (ECLIPTIC_NORMAL, EQ_TO_ECL, OBLIQUITY_J2000,
                             to_ecliptic, to_equatorial)


def test_obliquity_value() -> None:
    """
    Наклон эклиптики равен 23.439291111 градуса
    Returns:
        None
    """
    assert math.degrees(OBLIQUITY_J2000) == pytest.approx(23.439291111,
                                                        abs=1e-9)


def test_rotation_orthogonal() -> None:
    """
    Матрица поворота ортогональна с определителем +1
    Returns:
        None
    """
    assert np.allclose(EQ_TO_ECL @ EQ_TO_ECL.T, np.eye(3), atol=1e-14)
    assert np.linalg.det(EQ_TO_ECL) == pytest.approx(1.0, abs=1e-14)


def test_normal_maps_to_pole() -> None:
    """
    Нормаль эклиптики переходит в единичный вектор Z
    Returns:
        None
    """
    assert np.allclose(to_ecliptic(ECLIPTIC_NORMAL), [0.0, 0.0, 1.0],
                       atol=1e-14)


def test_roundtrip() -> None:
    """
    Прямое и обратное преобразование взаимно обратны
    Returns:
        None
    """
    rng = np.random.default_rng(7)
    vectors = rng.normal(scale=1.0e12, size=(40, 3))
    assert np.allclose(to_equatorial(to_ecliptic(vectors)), vectors,
                       rtol=0.0, atol=1.0)


def test_norm_preserved() -> None:
    """
    Поворот сохраняет длину вектора
    Returns:
        None
    """
    rng = np.random.default_rng(11)
    vectors = rng.normal(scale=1.0e11, size=(25, 3))
    before = np.linalg.norm(vectors, axis=1)
    after = np.linalg.norm(to_ecliptic(vectors), axis=1)
    assert np.allclose(before, after, rtol=1e-14)


def test_shape_preserved() -> None:
    """
    Форма массива сохраняется, включая одиночный вектор
    Returns:
        None
    """
    assert to_ecliptic(np.zeros(3)).shape == (3,)
    assert to_ecliptic(np.zeros((5, 3))).shape == (5, 3)
