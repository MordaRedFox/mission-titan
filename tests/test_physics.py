"""
Эталонные физические проверки на реальных эфемеридах.
Четыре проверки, ранее составлявшие validate.py: интегралы движения,
обратимость, матрица чувствительности, воспроизведение эфемериды Марса
"""

from dataclasses import replace
import numpy as np
import pytest
from core.config import MissionConfig
from dynamics.bodies import find
from dynamics.gravity import NBodyField
from dynamics.mission import MissionContext
from dynamics.propagation import propagate
from targeting.corrector import StmPropagator
from tests.helpers import (DAY, ids_except, max_rel_drift, momentum_norm,
                           relative_deviation, specific_energy)


pytestmark = pytest.mark.kernels
RTOL: float = 1.0e-13
RTOL_FINE: float = 3.0e-14


def test_kepler_invariants(context: MissionContext, t0: float,
                           probe_state: np.ndarray) -> None:
    """
    Дрейф энергии и момента за два витка ниже 1e-10
    Args:
        context: Контекст расчета
        t0: Эпоха старта
        probe_state: Состояние пробной частицы
    Returns:
        None
    """
    field = NBodyField(context.ephemeris, context.catalog,
                       relativity=False, indirect=False,
                       exclude=ids_except(context.catalog, 10))
    mu = find(context.catalog, 10).gm
    prop = propagate(field, t0, probe_state, t0 + 730.0 * DAY,
                     rtol=RTOL, dense=False)
    energy = specific_energy(prop.y[:, :3], prop.y[:, 3:], mu)
    moment = momentum_norm(prop.y[:, :3], prop.y[:, 3:])
    assert max_rel_drift(energy) < 1.0e-10
    assert max_rel_drift(moment) < 1.0e-10


def test_reversibility_fine_tolerance(context: MissionContext, t0: float,
                                      probe_state: np.ndarray) -> None:
    """
    Возврат за 600 суток точнее 1 м на строгом допуске
    Args:
        context: Контекст расчета
        t0: Эпоха старта
        probe_state: Состояние пробной частицы
    Returns:
        None
    """
    field = NBodyField(context.ephemeris, context.catalog)
    span = 300.0 * DAY
    forward = propagate(field, t0, probe_state, t0 + span,
                        rtol=RTOL_FINE, dense=False)
    back = propagate(field, t0 + span, forward.y[-1], t0,
                     rtol=RTOL_FINE, dense=False)
    assert np.linalg.norm(back.y[-1][:3] - probe_state[:3]) < 1.0
    assert np.linalg.norm(back.y[-1][3:] - probe_state[3:]) < 1.0e-6


def test_reversibility_improves_with_tolerance(context: MissionContext, t0: float,
                                               probe_state: np.ndarray) -> None:
    """
    Невязка обратимости убывает при ужесточении допуска
    Args:
        context: Контекст расчета
        t0: Эпоха старта
        probe_state: Состояние пробной частицы
    Returns:
        None
    """
    field = NBodyField(context.ephemeris, context.catalog)
    span = 300.0 * DAY
    errors = []
    for tol in (RTOL, RTOL_FINE):
        fwd = propagate(field, t0, probe_state, t0 + span,
                        rtol=tol, dense=False)
        back = propagate(field, t0 + span, fwd.y[-1], t0,
                         rtol=tol, dense=False)
        errors.append(float(np.linalg.norm(back.y[-1][:3] - probe_state[:3])))
    assert errors[1] < errors[0]


def test_stm_matches_finite_differences(context: MissionContext, t0: float,
                                        probe_state: np.ndarray) -> None:
    """
    Матрица чувствительности совпадает с конечными разностями
    Args:
        context: Контекст расчета
        t0: Эпоха старта
        probe_state: Состояние пробной частицы
    Returns:
        None
    """
    field = NBodyField(context.ephemeris, context.catalog)
    t1 = t0 + 200.0 * DAY
    _, phi = StmPropagator(field).run(t0, probe_state, t1, rtol=RTOL)
    numeric = np.zeros((3, 3))
    step = 0.1
    for j in range(3):
        delta = np.zeros(6)
        delta[3 + j] = step
        plus = propagate(field, t0, probe_state + delta, t1,
                         rtol=RTOL, dense=False)
        minus = propagate(field, t0, probe_state - delta, t1,
                          rtol=RTOL, dense=False)
        numeric[:, j] = (plus.y[-1][:3] - minus.y[-1][:3]) / (2.0 * step)
    assert relative_deviation(phi[:3, 3:], numeric) < 1.0e-5


def test_mars_ephemeris_reproduced(context: MissionContext, t0: float) -> None:
    """
    Полная модель воспроизводит эфемериду Марса точнее 100 км
    Args:
        context: Контекст расчета
        t0: Эпоха старта
    Returns:
        None
    """
    mars = find(context.catalog, 4)
    catalog = tuple(replace(b, gm=b.gm + mars.gm) if b.naif_id == 10 else b
                    for b in context.catalog)
    field = NBodyField(context.ephemeris, catalog, relativity=True,
                       indirect=True, exclude=(4,))
    state0 = context.ephemeris.state(t0, 4)
    t1 = t0 + 400.0 * DAY
    times = np.linspace(t0, t1, 300)
    reference = np.array([context.ephemeris.state(float(t), 4)[:3]
                          for t in times])
    prop = propagate(field, t0, state0, t1, rtol=RTOL, dense=True)
    deviation = np.linalg.norm(prop.dense(times).T[:, :3] - reference, axis=1)
    assert float(deviation.max()) / 1000.0 < 100.0


def test_indirect_terms_are_essential(context: MissionContext, t0: float) -> None:
    """
    Без непрямых членов эфемерида Марса не воспроизводится
    Args:
        context: Контекст расчета
        t0: Эпоха старта
    Returns:
        None
    """
    mars = find(context.catalog, 4)
    catalog = tuple(replace(b, gm=b.gm + mars.gm) if b.naif_id == 10 else b
                    for b in context.catalog)
    state0 = context.ephemeris.state(t0, 4)
    t1 = t0 + 400.0 * DAY
    reference = context.ephemeris.state(t1, 4)[:3]
    deviations = {}
    for indirect in (True, False):
        field = NBodyField(context.ephemeris, catalog, relativity=True,
                           indirect=indirect, exclude=(4,))
        prop = propagate(field, t0, state0, t1, rtol=RTOL, dense=False)
        deviations[indirect] = float(
            np.linalg.norm(prop.y[-1][:3] - reference)) / 1000.0
    assert deviations[True] < 100.0
    assert deviations[False] > 1.0e4
    assert deviations[False] > 100.0 * deviations[True]
