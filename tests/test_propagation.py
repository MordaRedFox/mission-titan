"""
Интегратор: интегралы движения, обратимость, события, плотный выход
"""

import numpy as np
import pytest
from dynamics.gravity import NBodyField
from dynamics.propagation import (DEFAULT_ATOL, apsis_event, closest_approach,
                                  distance_event, propagate)
from tests.helpers import (AU, MU_SUN, StaticEphemeris, circular_state,
                           make_body, max_rel_drift, momentum_norm,
                           orbital_period, specific_energy, sun_only_field)


RTOL: float = 1.0e-13
MU_TITAN: float = 8.978138376543e12


class TestIntegrals:
    """
    Сохранение интегралов движения в задаче двух тел
    """

    def test_energy_and_momentum_two_orbits(self) -> None:
        """
        Дрейф энергии и момента за два витка ниже 1e-10
        Returns:
            None
        """
        field, _ = sun_only_field()
        state0 = circular_state(MU_SUN, AU)
        span = 2.0 * orbital_period(MU_SUN, AU)
        prop = propagate(field, 0.0, state0, span, rtol=RTOL, dense=False)
        energy = specific_energy(prop.y[:, :3], prop.y[:, 3:], MU_SUN)
        moment = momentum_norm(prop.y[:, :3], prop.y[:, 3:])
        assert max_rel_drift(energy) < 1.0e-10
        assert max_rel_drift(moment) < 1.0e-10

    def test_step_count_is_modest(self) -> None:
        """
        Метод 8-го порядка делает менее 400 шагов на два витка
        Returns:
            None
        """
        field, _ = sun_only_field()
        state0 = circular_state(MU_SUN, AU)
        span = 2.0 * orbital_period(MU_SUN, AU)
        prop = propagate(field, 0.0, state0, span, rtol=RTOL, dense=False)
        assert prop.n_steps < 400
        assert prop.n_eval >= 12 * prop.n_steps

    def test_reversibility(self) -> None:
        """
        Возврат назад по времени точнее 1 м и 1e-6 м/с
        Returns:
            None
        """
        field, _ = sun_only_field()
        state0 = circular_state(MU_SUN, AU)
        span = 0.8 * orbital_period(MU_SUN, AU)
        forward = propagate(field, 0.0, state0, span, rtol=RTOL, dense=False)
        back = propagate(field, span, forward.y[-1], 0.0,
                         rtol=RTOL, dense=False)
        assert np.linalg.norm(back.y[-1][:3] - state0[:3]) < 1.0
        assert np.linalg.norm(back.y[-1][3:] - state0[3:]) < 1.0e-6

    def test_error_decreases_with_tolerance(self) -> None:
        """
        Ужесточение допуска уменьшает невязку обратимости
        Returns:
            None
        """
        field, _ = sun_only_field()
        state0 = circular_state(MU_SUN, AU)
        span = 0.5 * orbital_period(MU_SUN, AU)
        errors = []
        for tol in (1.0e-11, 1.0e-13):
            fwd = propagate(field, 0.0, state0, span, rtol=tol, dense=False)
            back = propagate(field, span, fwd.y[-1], 0.0,
                             rtol=tol, dense=False)
            errors.append(np.linalg.norm(back.y[-1][:3] - state0[:3]))
        assert errors[1] < errors[0]


class TestOutput:
    """
    Плотный выход, узлы и служебные поля результата
    """

    def test_no_events_gives_empty_tuple(self) -> None:
        """
        Без событий t_events - пустой кортеж, а не None
        Returns:
            None
        """
        field, _ = sun_only_field()
        prop = propagate(field, 0.0, circular_state(MU_SUN, AU),
                         1.0e6, rtol=RTOL, dense=False)
        assert prop.t_events == ()
        assert prop.terminated is False

    def test_dense_matches_nodes(self) -> None:
        """
        Плотный выход совпадает с узлами в самих узлах
        Returns:
            None
        """
        field, _ = sun_only_field()
        prop = propagate(field, 0.0, circular_state(MU_SUN, AU),
                         1.0e7, rtol=RTOL, dense=True)
        assert prop.dense is not None
        sampled = np.array([prop.state_at(float(t)) for t in prop.t])
        assert np.allclose(sampled, prop.y, rtol=1e-10, atol=1e-3)

    def test_state_at_without_dense(self) -> None:
        """
        Без плотного выхода берется ближайший узел
        Returns:
            None
        """
        field, _ = sun_only_field()
        prop = propagate(field, 0.0, circular_state(MU_SUN, AU),
                         1.0e7, rtol=RTOL, dense=False)
        state = prop.state_at(float(prop.t[3]) + 1.0)
        assert np.allclose(state, prop.y[3])

    def test_atol_shape(self) -> None:
        """
        Вектор абсолютных порогов имеет шесть компонент
        Returns:
            None
        """
        assert DEFAULT_ATOL.shape == (6,)
        assert np.all(DEFAULT_ATOL > 0.0)


class TestEvents:
    """
    События экстремума расстояния и входа в сферу
    """

    @pytest.fixture()
    def target_eph(self) -> StaticEphemeris:
        """
        Солнце и неподвижная цель на оси X на 2 а.е.
        Returns:
            Провайдер эфемерид
        """
        return StaticEphemeris({10: np.zeros(3),
                                606: np.array([2.0 * AU, 0.0, 0.0])})

    @staticmethod
    def _field(eph: StaticEphemeris) -> NBodyField:
        """
        Поле с Солнцем и невесомой целью в порядке провайдера
        Args:
            eph: Провайдер эфемерид
        Returns:
            Модель поля
        """
        bodies = (make_body(10, MU_SUN), make_body(606, MU_TITAN))
        return NBodyField(eph, bodies, relativity=False, indirect=False,
                          exclude=(606,))

    def test_apsis_event_finds_minimum(self, target_eph: StaticEphemeris) -> None:
        """
        Событие апсиды находит минимум расстояния до цели.
        Кандидаты передаются numpy-массивом: closest_approach обязан
        принимать любую последовательность
        Args:
            target_eph: Провайдер с неподвижной целью
        Returns:
            None
        """
        field = self._field(target_eph)
        state0 = np.array([AU, 0.0, 0.0, 0.0, 20_000.0, 0.0])
        event = apsis_event(target_eph, 606)
        prop = propagate(field, 0.0, state0, 2.0e7, rtol=RTOL,
                         events=[event], dense=True)
        assert len(prop.t_events) == 1
        times = prop.t_events[0]
        assert times.size >= 1
        _, distance, _ = closest_approach(prop, target_eph, 606, times)
        grid = np.linalg.norm(
            prop.y[:, :3] - target_eph.state(0.0, 606)[:3], axis=1).min()
        assert distance <= grid + 1.0

    def test_distance_event_terminates(self, target_eph: StaticEphemeris) -> None:
        """
        Терминальное событие входа в сферу останавливает счет.
        Старт радиально наружу: при 25 км/с на 1 а.е. большая полуось
        1.155e11 м, апоцентр 2a = 1.544 а.е., минимальное расстояние до
        цели 0.456 а.е. - сфера 0.5 а.е. пересекается
        Args:
            target_eph: Провайдер с неподвижной целью
        Returns:
            None
        """
        field = self._field(target_eph)
        state0 = np.array([AU, 0.0, 0.0, 25_000.0, 0.0, 0.0])
        radius = 0.5 * AU
        event = distance_event(target_eph, 606, radius, terminal=True)
        prop = propagate(field, 0.0, state0, 5.0e7, rtol=RTOL,
                         events=[event], dense=True)
        assert prop.terminated is True
        assert prop.t[-1] < 5.0e7
        assert prop.t_events[0].size == 1
        assert prop.t_events[0][0] == pytest.approx(prop.t[-1], rel=1e-9)

    def test_closest_approach_fallback(self, target_eph: StaticEphemeris) -> None:
        """
        Без кандидатов минимум берется по концам интервала
        Args:
            target_eph: Провайдер с неподвижной целью
        Returns:
            None
        """
        field = self._field(target_eph)
        prop = propagate(field, 0.0, circular_state(MU_SUN, AU),
                         1.0e7, rtol=RTOL, dense=True)
        for candidates in (None, [], np.array([])):
            et, distance, state = closest_approach(
                prop, target_eph, 606, candidates)
            assert et in (prop.t[0], prop.t[-1])
            assert distance > 0.0
            assert state.shape == (6,)
