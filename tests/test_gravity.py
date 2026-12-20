"""
Гравитационное поле против аналитики и конечных разностей.
Все проверки выполняются на заглушке эфемерид: эталоны точны,
кернелы SPICE не требуются
"""

import numpy as np
import pytest
from dynamics.gravity import C_LIGHT, NBodyField
from tests.helpers import (AU, MU_SUN, StaticEphemeris, fd_gradient,
                           make_body, relative_deviation, sun_only_field)


MU_JUPITER: float = 1.26686531900e17
# Шаг конечной разности для градиента
GRADIENT_STEP_M: float = 1.0e4


class TestPointMass:
    """
    Точечные массы: прямой и непрямой члены
    """

    def test_two_body_exact(self) -> None:
        """
        Единственное Солнце дает a = -mu r / r^3
        Returns:
            None
        """
        field, _ = sun_only_field()
        r = np.array([AU, 0.3 * AU, 0.1 * AU])
        v = np.array([0.0, 29_000.0, 0.0])
        expected = -MU_SUN * r / np.linalg.norm(r) ** 3
        assert relative_deviation(field.acceleration(0.0, r, v),
                                  expected) < 1.0e-14

    def test_indirect_term_equals_frame_acceleration(self) -> None:
        """
        Разность моделей равна ускорению начала координат
        Returns:
            None
        """
        rho = np.array([5.2 * AU, 0.0, 0.0])
        eph = StaticEphemeris({10: np.zeros(3), 5: rho})
        bodies = (make_body(10, MU_SUN), make_body(5, MU_JUPITER))
        with_indirect = NBodyField(eph, bodies, relativity=False,
                                   indirect=True)
        without = NBodyField(eph, bodies, relativity=False, indirect=False)
        r = np.array([AU, 0.0, 0.0])
        v = np.zeros(3)
        difference = (with_indirect.acceleration(0.0, r, v)
                      - without.acceleration(0.0, r, v))
        expected = -MU_JUPITER * rho / np.linalg.norm(rho) ** 3
        assert relative_deviation(difference, expected) < 1.0e-12

    def test_indirect_magnitude_order(self) -> None:
        """
        Ускорение Солнца от Юпитера имеет порядок 2e-7 м/с^2
        Returns:
            None
        """
        rho = np.array([5.2 * AU, 0.0, 0.0])
        value = MU_JUPITER / np.linalg.norm(rho) ** 2
        assert 1.0e-7 < value < 4.0e-7

    def test_exclude_removes_contribution(self) -> None:
        """
        Исключенное тело не вносит вклад в ускорение
        Returns:
            None
        """
        rho = np.array([5.2 * AU, 0.0, 0.0])
        eph = StaticEphemeris({10: np.zeros(3), 5: rho})
        bodies = (make_body(10, MU_SUN), make_body(5, MU_JUPITER))
        full = NBodyField(eph, bodies, relativity=False)
        trimmed = NBodyField(eph, bodies, relativity=False, exclude=(5,))
        only_sun, _ = sun_only_field()
        r = np.array([AU, 0.2 * AU, 0.0])
        v = np.zeros(3)
        assert not np.allclose(full.acceleration(0.0, r, v),
                               trimmed.acceleration(0.0, r, v))
        assert np.allclose(trimmed.acceleration(0.0, r, v),
                           only_sun.acceleration(0.0, r, v), rtol=1e-14)

    def test_coincident_position_finite(self) -> None:
        """
        Совпадение с центром тела не дает nan
        Returns:
            None
        """
        rho = np.array([AU, 0.0, 0.0])
        eph = StaticEphemeris({10: np.zeros(3), 5: rho})
        bodies = (make_body(10, MU_SUN), make_body(5, MU_JUPITER))
        field = NBodyField(eph, bodies, relativity=False)
        acc = field.acceleration(0.0, rho.copy(), np.zeros(3))
        assert np.all(np.isfinite(acc))

    def test_all_excluded_rejected(self) -> None:
        """
        Полностью исключенная модель отвергается
        Returns:
            None
        """
        eph = StaticEphemeris({10: np.zeros(3)})
        bodies = (make_body(10, MU_SUN),)
        with pytest.raises(ValueError):
            NBodyField(eph, bodies, exclude=(10,))

    def test_order_mismatch_rejected(self) -> None:
        """
        Несовпадение порядка тел и провайдера отвергается
        Returns:
            None
        """
        eph = StaticEphemeris({10: np.zeros(3), 5: np.ones(3)})
        bodies = (make_body(5, MU_JUPITER), make_body(10, MU_SUN))
        with pytest.raises(ValueError):
            NBodyField(eph, bodies)


class TestGradient:
    """
    Аналитический градиент против конечных разностей
    """

    @pytest.mark.parametrize("indirect", [True, False])
    def test_matches_finite_differences(self, indirect: bool) -> None:
        """
        Градиент совпадает с центральными разностями
        Args:
            indirect: Учитывать непрямые члены
        Returns:
            None
        """
        eph = StaticEphemeris({10: np.zeros(3),
                               5: np.array([5.2 * AU, 0.0, 0.0])})
        bodies = (make_body(10, MU_SUN), make_body(5, MU_JUPITER))
        field = NBodyField(eph, bodies, relativity=False, indirect=indirect)
        r = np.array([1.3 * AU, 0.4 * AU, 0.1 * AU])
        v = np.array([1_000.0, 25_000.0, 0.0])
        analytic = field.acceleration_and_gradient(0.0, r, v)[1]
        numeric = fd_gradient(field, 0.0, r, v, step=GRADIENT_STEP_M)
        assert relative_deviation(analytic, numeric) < 1.0e-6

    def test_acceleration_consistent_between_methods(self) -> None:
        """
        Ускорение совпадает в обоих режимах вычисления
        Returns:
            None
        """
        field, _ = sun_only_field()
        r = np.array([AU, 0.0, 0.0])
        v = np.array([0.0, 29_000.0, 0.0])
        plain = field.acceleration(0.0, r, v)
        with_grad = field.acceleration_and_gradient(0.0, r, v)[0]
        assert np.allclose(plain, with_grad, rtol=0.0, atol=0.0)

    def test_callable_matches_acceleration(self) -> None:
        """
        Вызов поля как правой части согласован с ускорением
        Returns:
            None
        """
        field, _ = sun_only_field()
        state = np.array([AU, 0.0, 0.0, 0.0, 29_000.0, 0.0])
        derivative = field(0.0, state)
        assert np.allclose(derivative[:3], state[3:])
        assert np.allclose(derivative[3:],
                           field.acceleration(0.0, state[:3], state[3:]))


class TestExtras:
    """
    Сплюснутость и релятивистская поправка
    """

    def test_j2_sign_equator_and_pole(self) -> None:
        """
        J2 усиливает притяжение в экваторе и ослабляет на полюсе
        Returns:
            None
        """
        radius = 6.0e7
        pole = np.array([0.0, 0.0, 1.0])
        eph = StaticEphemeris({699: np.zeros(3)})
        bodies = (make_body(699, 3.79e16, radius=radius, j2=1.6e-2,
                            pole=pole),)
        with_j2 = NBodyField(eph, bodies, relativity=False, indirect=False)
        without = NBodyField(eph, (make_body(699, 3.79e16, radius=radius),),
                             relativity=False, indirect=False)
        equator = np.array([2.0 * radius, 0.0, 0.0])
        extra = (with_j2.acceleration(0.0, equator, np.zeros(3))
                 - without.acceleration(0.0, equator, np.zeros(3)))
        assert float(extra @ equator) < 0.0
        axis = np.array([0.0, 0.0, 2.0 * radius])
        extra_pole = (with_j2.acceleration(0.0, axis, np.zeros(3))
                      - without.acceleration(0.0, axis, np.zeros(3)))
        assert float(extra_pole @ axis) > 0.0

    def test_pn_relative_scale(self) -> None:
        """
        Относительная величина 1PN соответствует mu/(c^2 r)
        Returns:
            None
        """
        eph = StaticEphemeris({10: np.zeros(3)})
        bodies = (make_body(10, MU_SUN),)
        on_field = NBodyField(eph, bodies, relativity=True, indirect=False)
        off_field = NBodyField(eph, bodies, relativity=False, indirect=False)
        r = np.array([AU, 0.0, 0.0])
        v = np.array([0.0, 29_800.0, 0.0])
        base = np.linalg.norm(off_field.acceleration(0.0, r, v))
        delta = np.linalg.norm(on_field.acceleration(0.0, r, v)
                               - off_field.acceleration(0.0, r, v))
        scale = MU_SUN / (C_LIGHT ** 2 * AU)
        assert 0.1 * scale < delta / base < 10.0 * scale

    def test_pn_disabled_is_exact_kepler(self) -> None:
        """
        С отключенной 1PN поле в точности кеплерово
        Returns:
            None
        """
        field, _ = sun_only_field()
        r = np.array([AU, 0.0, 0.0])
        expected = -MU_SUN * r / np.linalg.norm(r) ** 3
        assert relative_deviation(field.acceleration(0.0, r, np.zeros(3)),
                                  expected) < 1.0e-14
