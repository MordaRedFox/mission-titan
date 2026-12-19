"""
Эфемериды: точность таблицы, аналитическая производная, кэш.
Сверка скорости с конечной разностью положений ограничена самой
разностью, а не таблицей. Поэтому граница вычисляется для каждого тела
по его собственной орбите: усечение ~ |r'''| h^2 / 6 плюс шум округления.
Такая граница самокалибруется при смене состава тел в mission.yaml
"""

from pathlib import Path
import numpy as np
import pytest
from core.config import MissionConfig
from dynamics.bodies import Body, find
from dynamics.ephemeris import ChebyshevEphemeris, SpiceEphemeris, load_or_build
from dynamics.mission import MissionContext
from tests.helpers import AU


pytestmark = pytest.mark.kernels
POS_LIMIT_M: float = 20.0
VEL_LIMIT_M_S: float = 5.0e-3
# Шаг конечной разности
DERIVATIVE_STEP_S: float = 60.0
# Запас к аналитической границе погрешности разности
DERIVATIVE_BOUND_FACTOR: float = 4.0
# Независимая проверка здравого смысла: отклонение не более 1e-5 скорости
DERIVATIVE_SANITY_REL: float = 1.0e-5


def _jerk_scale(table: ChebyshevEphemeris, catalog: tuple[Body, ...],
                et: float, naif_id: int) -> float:
    """
    Оценивает модуль третьей производной гелиоцентрического положения.
    Вклад обращения вокруг родителя оценивается как mu^(3/2) / a^(7/2),
    что следует из a * omega^3 при omega = sqrt(mu / a^3). Вклады всей
    цепочки обращения суммируются: для спутника это его оборот вокруг
    планеты плюс оборот планеты вокруг Солнца
    Args:
        table: Таблица эфемерид
        catalog: Каталог тел
        et: Эфемеридное время, с TDB
        naif_id: NAIF ID тела
    Returns:
        Оценка |r'''|, м/с^3
    """
    total = 0.0
    current: int | None = int(naif_id)
    seen: set[int] = set()
    while current is not None and current not in seen:
        seen.add(current)
        try:
            body = find(catalog, current)
        except KeyError:
            break
        parent_id = body.parent_id
        if parent_id is None:
            break
        try:
            parent = find(catalog, parent_id)
        except KeyError:
            break
        state = table.state(et, current)
        base = table.state(et, parent_id)
        radius = float(np.linalg.norm(state[:3] - base[:3]))
        speed = float(np.linalg.norm(state[3:] - base[3:]))
        if radius <= 0.0:
            break
        inv_a = 2.0 / radius - speed * speed / parent.gm
        semi = 1.0 / inv_a if inv_a > 0.0 else radius
        total += parent.gm ** 1.5 / semi ** 3.5
        current = parent_id
    return total


def test_spice_provider_shapes(context: MissionContext, t0: float) -> None:
    """
    Прямой провайдер возвращает вектор 6 и матрицу (n, 3)
    Args:
        context: Контекст расчета
        t0: Эпоха старта
    Returns:
        None
    """
    source = SpiceEphemeris(context.ephemeris.naif_ids)
    assert source.state(t0, 606).shape == (6,)
    assert source.positions(t0).shape == (len(source.naif_ids), 3)


def test_table_accuracy(context: MissionContext, t0: float) -> None:
    """
    Невязка таблицы против SPICE в пределах приемки
    Args:
        context: Контекст расчета
        t0: Эпоха старта
    Returns:
        None
    """
    source = SpiceEphemeris(context.ephemeris.naif_ids)
    pos_err, vel_err = context.ephemeris.errors(source, n_probe=120)
    assert pos_err < POS_LIMIT_M
    assert vel_err < VEL_LIMIT_M_S


def test_table_velocity_is_derivative(context: MissionContext, t0: float) -> None:
    """
    Скорость таблицы совпадает с производной положения.
    Эпоха берется в середине сегмента, чтобы обе точки разности лежали
    внутри одного полинома. Граница погрешности считается по орбите
    каждого тела, поэтому тест не зависит от состава model.bodies
    Args:
        context: Контекст расчета
        t0: Эпоха старта
    Returns:
        None
    """
    table = context.ephemeris
    step = DERIVATIVE_STEP_S
    et = t0 + 100.0 * 86400.0 + 0.5 * table.segment
    numeric = (table.positions(et + step)
               - table.positions(et - step)) / (2.0 * step)
    eps = float(np.finfo(float).eps)
    for index, body_id in enumerate(table.naif_ids):
        state = table.state(et, body_id)
        analytic = state[3:]
        speed = float(np.linalg.norm(analytic))
        if speed <= 0.0:
            continue
        radius = max(float(np.linalg.norm(state[:3])), AU)
        truncation = _jerk_scale(table, context.catalog, et, body_id)
        truncation *= step * step / 6.0
        roundoff = eps * radius / step
        bound = DERIVATIVE_BOUND_FACTOR * (truncation + roundoff)
        deviation = float(np.max(np.abs(numeric[index] - analytic)))
        assert deviation < DERIVATIVE_SANITY_REL * speed, (
            f"тело {body_id}: отклонение {deviation:.3e} м/с при скорости "
            f"{speed:.1f} м/с")
        assert deviation <= bound, (
            f"тело {body_id}: отклонение {deviation:.3e} м/с превышает "
            f"границу разности {bound:.3e} м/с "
            f"(усечение {truncation:.3e}, округление {roundoff:.3e})")


def test_coverage_and_degree(context: MissionContext, cfg: MissionConfig,
                             t0: float) -> None:
    """
    Покрытие включает интервал миссии, степень не ниже минимума
    Args:
        context: Контекст расчета
        cfg: Конфигурация расчета
        t0: Эпоха старта
    Returns:
        None
    """
    table = context.ephemeris
    lo, hi = table.coverage
    span = (cfg.flight_days + cfg.post_flight_days) * 86400.0
    assert lo <= t0 and hi >= t0 + span
    assert table.degree >= cfg.degree
    assert table.segment == pytest.approx(cfg.segment_days * 86400.0)


def test_outside_coverage_raises(context: MissionContext, t0: float) -> None:
    """
    Запрос вне покрытия дает ValueError
    Args:
        context: Контекст расчета
        t0: Эпоха старта
    Returns:
        None
    """
    lo, _ = context.ephemeris.coverage
    with pytest.raises(ValueError):
        context.ephemeris.state(lo - 10.0 * 86400.0, 606)


def test_truncation_reduces_degree(context: MissionContext, t0: float) -> None:
    """
    Усечение ряда понижает степень и сохраняет покрытие
    Args:
        context: Контекст расчета
        t0: Эпоха старта
    Returns:
        None
    """
    table = context.ephemeris
    reduced = table.truncated(max(4, table.degree - 4))
    assert reduced.degree < table.degree
    assert reduced.coverage == table.coverage
    source = SpiceEphemeris(table.naif_ids)
    assert reduced.max_error(source, n_probe=40) >= 0.0


def test_cache_reused(cfg: MissionConfig, kernel_paths: tuple[Path, ...],
                      t0: float) -> None:
    """
    Повторный вызов читает тот же файл кэша
    Args:
        cfg: Конфигурация расчета
        kernel_paths: Загруженные кернелы
        t0: Эпоха старта
    Returns:
        None
    """
    ids = list(cfg.bodies)
    source = SpiceEphemeris(ids)
    lo = t0 - cfg.margin_days * 86400.0
    hi = t0 + 200.0 * 86400.0
    first = load_or_build(source, kernel_paths, lo, hi, cfg.cache_dir,
                          cfg.segment_days * 86400.0, cfg.degree)
    before = sorted(p.name for p in Path(cfg.cache_dir).glob("eph_*.npz"))
    second = load_or_build(source, kernel_paths, lo, hi, cfg.cache_dir,
                           cfg.segment_days * 86400.0, cfg.degree)
    after = sorted(p.name for p in Path(cfg.cache_dir).glob("eph_*.npz"))
    assert before == after
    assert first.degree == second.degree
    assert np.allclose(first.positions(t0), second.positions(t0),
                       rtol=0.0, atol=1.0e-6)
