"""
Каталог тел и кернелы: сборка из справочника и аудит покрытия
"""

from pathlib import Path
import numpy as np
import pytest
from core.catalog import REFERENCE, default_model_ids
from dynamics.bodies import build_catalog, find
from dynamics.kernels import bodvrd, check_coverage, load_kernels


pytestmark = pytest.mark.kernels
FAR_YEARS: float = 3000.0


def test_load_kernels_order(kernel_paths: tuple[Path, ...]) -> None:
    """
    LSK загружается раньше SPK
    Args:
        kernel_paths: Пути загруженных кернелов
    Returns:
        None
    """
    suffixes = [p.suffix.lower() for p in kernel_paths]
    assert ".tls" in suffixes and ".bsp" in suffixes
    assert suffixes.index(".tls") < suffixes.index(".bsp")


def test_load_kernels_missing_dir(tmp_path: Path) -> None:
    """
    Отсутствующий каталог дает FileNotFoundError
    Args:
        tmp_path: Временный каталог
    Returns:
        None
    """
    with pytest.raises(FileNotFoundError):
        load_kernels(tmp_path / "absent")


def test_load_kernels_empty_dir(tmp_path: Path) -> None:
    """
    Пустой каталог дает FileNotFoundError до очистки пула
    Args:
        tmp_path: Временный каталог
    Returns:
        None
    """
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        load_kernels(empty)


def test_catalog_order_and_ids(context, cfg) -> None:
    """
    Каталог сохраняет порядок и состав из конфигурации
    Args:
        context: Контекст расчета
        cfg: Конфигурация расчета
    Returns:
        None
    """
    assert tuple(b.naif_id for b in context.catalog) == cfg.bodies


def test_gm_matches_kernel(context) -> None:
    """
    GM тел совпадает со значением из пула SPICE
    Args:
        context: Контекст расчета
    Returns:
        None
    """
    for body in context.catalog:
        entry = REFERENCE[body.naif_id]
        values = bodvrd(body.naif_id, "GM", 1)
        if values is None and entry.param_alias is not None:
            values = bodvrd(entry.param_alias, "GM", 1)
        expected = values[0] * 1.0e9 if values else entry.gm
        assert body.gm == pytest.approx(expected, rel=1e-12)


def test_metadata_propagated(context) -> None:
    """
    Метаданные справочника доходят до объекта Body
    Args:
        context: Контекст расчета
    Returns:
        None
    """
    for body in context.catalog:
        entry = REFERENCE[body.naif_id]
        assert body.name_ru == entry.name_ru
        assert body.name_ru_gen == entry.name_ru_gen
        assert body.parent_id == entry.parent_id
        assert body.has_rings == entry.has_rings
        assert body.radius > 0.0


def test_pole_is_unit_vector(context) -> None:
    """
    Вектор полюса нормирован у тел с J2
    Args:
        context: Контекст расчета
    Returns:
        None
    """
    found = False
    for body in context.catalog:
        if body.j2 > 0.0 and body.pole is not None:
            assert np.linalg.norm(body.pole) == pytest.approx(1.0, abs=1e-12)
            found = True
    assert found, "в каталоге нет тел с включенной сплюснутостью"


def test_oblateness_disabled(context, t0, cfg) -> None:
    """
    С выключенной сплюснутостью J2 нулевой и полюс отсутствует
    Args:
        context: Контекст расчета
        t0: Эпоха старта
        cfg: Конфигурация расчета
    Returns:
        None
    """
    catalog = build_catalog(cfg.bodies, t0, oblateness=False)
    assert all(b.j2 == 0.0 and b.pole is None for b in catalog)


def test_find_raises(context) -> None:
    """
    Поиск отсутствующего тела дает KeyError
    Args:
        context: Контекст расчета
    Returns:
        None
    """
    with pytest.raises(KeyError):
        find(context.catalog, 999999)


def test_coverage_audit_passes(context, cfg, t0) -> None:
    """
    Аудит покрытия проходит на интервале миссии
    Args:
        context: Контекст расчета
        cfg: Конфигурация расчета
        t0: Эпоха старта
    Returns:
        None
    """
    span = (cfg.flight_days + cfg.post_flight_days) * 86400.0
    check_coverage(list(cfg.bodies), t0, t0 + span)


def test_coverage_audit_rejects_far_epoch(context, cfg, t0) -> None:
    """
    Аудит покрытия отвергает эпоху вне интервала DE440.
    Проверяется полный состав тел, как в prepare. Одно Солнце для этой
    проверки не годится: аудит запрашивает состояние относительно
    наблюдателя 10, а для тела 10 цель и наблюдатель совпадают, поэтому
    SPICE возвращает нули без обращения к SPK на любую эпоху
    Args:
        context: Контекст расчета
        cfg: Конфигурация расчета
        t0: Эпоха старта
    Returns:
        None
    """
    far = t0 + FAR_YEARS * 365.25 * 86400.0
    with pytest.raises(RuntimeError, match="покрытия"):
        check_coverage(list(cfg.bodies), far, far + 86400.0)


def test_default_model_builds(t0) -> None:
    """
    Состав по умолчанию собирается без ошибок
    Args:
        t0: Эпоха старта
    Returns:
        None
    """
    catalog = build_catalog(default_model_ids(), t0)
    assert len(catalog) == len(default_model_ids())
