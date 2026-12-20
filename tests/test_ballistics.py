"""
Баллистика: Ламберт, отлетная гипербола, захват, B-плоскость
"""

import math
import numpy as np
import pytest
from dynamics import lambert
from dynamics.departure import lunar_departure, rotate
from dynamics.maneuvers import capture_plan, hill_sphere
from targeting.bplane import aim_offset, b_plane_basis
from tests.helpers import AU, MU_SUN, circular_state, orbital_period


MU_MOON: float = 4.902800066e12
MU_TITAN: float = 8.978138376543e12


class TestLambert:
    """
    Задача Ламберта против аналитики круговой орбиты
    """

    def test_quarter_circular_transfer(self) -> None:
        """
        Четверть круговой орбиты дает круговые скорости
        Returns:
            None
        """
        radius = AU
        period = orbital_period(MU_SUN, radius)
        r1 = np.array([radius, 0.0, 0.0])
        r2 = np.array([0.0, radius, 0.0])
        v1, v2 = lambert.solve(r1, r2, period / 4.0, MU_SUN, prograde=True)
        speed = math.sqrt(MU_SUN / radius)
        assert np.allclose(v1, [0.0, speed, 0.0], rtol=1e-5, atol=1e-3)
        assert np.allclose(v2, [-speed, 0.0, 0.0], rtol=1e-5, atol=1e-3)

    def test_invariants_small(self) -> None:
        """
        Момент, энергия и радиус коники согласованы на концах
        Returns:
            None
        """
        r1 = np.array([AU, 0.0, 0.0])
        r2 = np.array([0.0, 9.4 * AU, 0.0])
        v1, v2 = lambert.solve(r1, r2, 870.0 * 86400.0, MU_SUN)
        checks = lambert.invariants_error(r1, r2, v1, v2, MU_SUN)
        assert max(checks.values()) < 1.0e-8

    def test_near_parabolic_normalization(self) -> None:
        """
        Почти параболический перелет не ломает нормировку энергии
        Returns:
            None
        """
        r1 = circular_state(MU_SUN, AU)[:3]
        r2 = np.array([-6.0 * AU, 7.0 * AU, 0.0])
        v1, v2 = lambert.solve(r1, r2, 900.0 * 86400.0, MU_SUN)
        checks = lambert.invariants_error(r1, r2, v1, v2, MU_SUN)
        assert np.all(np.isfinite(list(checks.values())))
        assert max(checks.values()) < 1.0e-8

    def test_impossible_time_rejected(self) -> None:
        """
        Абсурдно малое время переноса отвергается
        Returns:
            None
        """
        r1 = np.array([AU, 0.0, 0.0])
        r2 = np.array([0.0, 9.4 * AU, 0.0])
        with pytest.raises((ValueError, RuntimeError)):
            lambert.solve(r1, r2, 1.0, MU_SUN)


class TestDeparture:
    """
    Отлетная гипербола: соотношения и геометрия
    """

    @pytest.fixture()
    def departure(self):
        """
        Отлет от Луны с избыточной скоростью 5 км/с
        Returns:
            Объект Departure
        """
        r_body = np.array([AU, 0.0, 0.0])
        v_body = np.array([0.0, 29_800.0, 0.0])
        v_target = v_body + np.array([4_000.0, 3_000.0, 0.0])
        return lunar_departure(r_body, v_body, v_target, MU_MOON, 1.17374e7)

    def test_hyperbola_relations(self, departure) -> None:
        """
        e, v_p и Delta-v соответствуют патч-конике
        Args:
            departure: Объект Departure
        Returns:
            None
        """
        r_p = 1.17374e7
        v_inf = float(np.linalg.norm(departure.v_inf))
        ecc = 1.0 + r_p * v_inf ** 2 / MU_MOON
        v_p = math.sqrt(v_inf ** 2 + 2.0 * MU_MOON / r_p)
        v_c = math.sqrt(MU_MOON / r_p)
        assert departure.eccentricity == pytest.approx(ecc, rel=1e-12)
        assert departure.v_circular == pytest.approx(v_c, rel=1e-12)
        assert departure.delta_v == pytest.approx(v_p - v_c, rel=1e-12)

    def test_state_magnitudes(self, departure) -> None:
        """
        Смещение равно радиусу парковки, скорость - v_p
        Args:
            departure: Объект Departure
        Returns:
            None
        """
        r_body = np.array([AU, 0.0, 0.0])
        v_body = np.array([0.0, 29_800.0, 0.0])
        dr = departure.r0 - r_body
        dv = departure.v0 - v_body
        v_inf = float(np.linalg.norm(departure.v_inf))
        v_p = math.sqrt(v_inf ** 2 + 2.0 * MU_MOON / 1.17374e7)
        assert np.linalg.norm(dr) == pytest.approx(1.17374e7, rel=1e-10)
        assert np.linalg.norm(dv) == pytest.approx(v_p, rel=1e-10)

    def test_periapsis_perpendicular(self, departure) -> None:
        """
        Радиус и скорость в перицентре ортогональны
        Args:
            departure: Объект Departure
        Returns:
            None
        """
        dr = departure.r0 - np.array([AU, 0.0, 0.0])
        dv = departure.v0 - np.array([0.0, 29_800.0, 0.0])
        cosine = float(dr @ dv) / (np.linalg.norm(dr) * np.linalg.norm(dv))
        assert abs(cosine) < 1.0e-10

    def test_asymptote_recovery(self, departure) -> None:
        """
        Поворот скорости перицентра на +delta дает асимптоту
        Args:
            departure: Объект Departure
        Returns:
            None
        """
        v_body = np.array([0.0, 29_800.0, 0.0])
        v_p_hat = (departure.v0 - v_body)
        v_p_hat = v_p_hat / np.linalg.norm(v_p_hat)
        delta = math.asin(1.0 / departure.eccentricity)
        recovered = rotate(v_p_hat, departure.normal, delta)
        expected = departure.v_inf / np.linalg.norm(departure.v_inf)
        assert np.allclose(recovered, expected, atol=1e-10)

    def test_zero_excess_rejected(self) -> None:
        """
        Нулевая избыточная скорость отвергается
        Returns:
            None
        """
        state = np.array([0.0, 29_800.0, 0.0])
        with pytest.raises(ValueError):
            lunar_departure(np.zeros(3), state, state, MU_MOON, 1.0e7)

    def test_rotate_preserves_norm(self) -> None:
        """
        Формула Родрига сохраняет длину вектора
        Returns:
            None
        """
        vector = np.array([1.0, 2.0, 3.0])
        axis = np.array([0.0, 0.0, 1.0])
        turned = rotate(vector, axis, 0.7)
        assert np.linalg.norm(turned) == pytest.approx(
            np.linalg.norm(vector), rel=1e-14)


class TestCapture:
    """
    Импульс захвата и сфера Хилла
    """

    def test_circular_capture(self) -> None:
        """
        Круговой захват: v_target = sqrt(mu/r_p)
        Returns:
            None
        """
        r_p = 3.5752e6
        v_rel = 13_504.0
        plan = capture_plan(v_rel, r_p, MU_TITAN)
        v_p = math.sqrt(v_rel ** 2 + 2.0 * MU_TITAN / r_p)
        v_c = math.sqrt(MU_TITAN / r_p)
        assert plan.apoapsis == pytest.approx(r_p)
        assert plan.v_periapsis == pytest.approx(v_p, rel=1e-12)
        assert plan.v_target == pytest.approx(v_c, rel=1e-12)
        assert plan.delta_v == pytest.approx(v_p - v_c, rel=1e-12)

    def test_elliptic_cheaper_than_circular(self) -> None:
        """
        Эллипс с высоким апоцентром дешевле круговой орбиты
        Returns:
            None
        """
        r_p = 3.5752e6
        v_rel = 13_504.0
        circ = capture_plan(v_rel, r_p, MU_TITAN)
        ell = capture_plan(v_rel, r_p, MU_TITAN, apoapsis=2.0e7)
        assert ell.delta_v < circ.delta_v
        assert ell.delta_v > 0.0

    def test_vector_and_scalar_equivalent(self) -> None:
        """
        Векторная и скалярная подлетная скорость дают один результат
        Returns:
            None
        """
        vector = np.array([3_000.0, 4_000.0, 0.0])
        by_vec = capture_plan(vector, 3.5752e6, MU_TITAN)
        by_scalar = capture_plan(5_000.0, 3.5752e6, MU_TITAN)
        assert by_vec.delta_v == pytest.approx(by_scalar.delta_v, rel=1e-12)

    def test_hill_radius_formula(self) -> None:
        """
        Радиус сферы Хилла совпадает с аналитической формулой
        Returns:
            None
        """
        a = 1.2219e9
        mu_sat = 3.7931206234e16
        expected = a * (MU_TITAN / (3.0 * mu_sat)) ** (1.0 / 3.0)
        assert hill_sphere(MU_TITAN, mu_sat, a) == pytest.approx(
            expected, rel=1e-12)

    def test_stability_flag(self) -> None:
        """
        Устойчивость определяется половиной сферы Хилла
        Returns:
            None
        """
        hill = 5.24e7
        stable = capture_plan(13_504.0, 3.5752e6, MU_TITAN,
                             apoapsis=2.0e7, hill_radius=hill)
        unstable = capture_plan(13_504.0, 3.5752e6, MU_TITAN,
                                apoapsis=4.0e7, hill_radius=hill)
        assert stable.stable is True
        assert unstable.stable is False

    def test_as_dict_keys(self) -> None:
        """
        Словарь плана содержит все поля для отчета
        Returns:
            None
        """
        plan = capture_plan(13_504.0, 3.5752e6, MU_TITAN)
        keys = set(plan.as_dict())
        assert {"periapsis", "apoapsis", "v_inf", "v_periapsis",
                "v_target", "delta_v", "hill_radius", "stable"} <= keys


class TestBPlane:
    """
    B-плоскость: базис и точка прицеливания
    """

    def test_basis_orthonormal(self) -> None:
        """
        Базис B-плоскости ортонормирован, S вдоль v_inf
        Returns:
            None
        """
        v_inf = np.array([9_000.0, 10_000.0, 2_000.0])
        s_hat, t_hat, r_hat = b_plane_basis(v_inf)
        basis = np.vstack([s_hat, t_hat, r_hat])
        assert np.allclose(basis @ basis.T, np.eye(3), atol=1e-12)
        assert np.allclose(s_hat, v_inf / np.linalg.norm(v_inf), atol=1e-12)

    def test_offset_magnitude(self) -> None:
        """
        Модуль смещения соответствует заданному перицентру
        Returns:
            None
        """
        v_inf = np.array([9_000.0, 10_000.0, 2_000.0])
        r_p = 3.5752e6
        offset = aim_offset(v_inf, r_p, MU_TITAN, 0.0)
        speed = float(np.linalg.norm(v_inf))
        expected = r_p * math.sqrt(1.0 + 2.0 * MU_TITAN / (r_p * speed ** 2))
        assert np.linalg.norm(offset) == pytest.approx(expected, rel=1e-10)

    def test_offset_perpendicular(self) -> None:
        """
        Смещение лежит в B-плоскости, то есть перпендикулярно v_inf
        Returns:
            None
        """
        v_inf = np.array([9_000.0, 10_000.0, 2_000.0])
        offset = aim_offset(v_inf, 3.5752e6, MU_TITAN, 0.4)
        cosine = float(offset @ v_inf) / (
            np.linalg.norm(offset) * np.linalg.norm(v_inf))
        assert abs(cosine) < 1.0e-10

    def test_angle_rotates_without_scaling(self) -> None:
        """
        Угол меняет направление смещения, но не его модуль
        Returns:
            None
        """
        v_inf = np.array([9_000.0, 10_000.0, 2_000.0])
        first = aim_offset(v_inf, 3.5752e6, MU_TITAN, 0.0)
        second = aim_offset(v_inf, 3.5752e6, MU_TITAN, math.pi / 2.0)
        assert np.linalg.norm(first) == pytest.approx(
            np.linalg.norm(second), rel=1e-10)
        assert float(first @ second) / (
            np.linalg.norm(first) * np.linalg.norm(second)) == pytest.approx(
                0.0, abs=1e-10)
