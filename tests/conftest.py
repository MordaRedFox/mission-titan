"""
Общие фикстуры тестового пакета.
Кернелы и таблица эфемерид строятся один раз за сессию. Сквозной расчет
миссии выполняется однократно и переиспользуется тестами миссии и
визуализации.
Важно: тесты не вызывают load_kernels с существующим каталогом повторно,
поскольку это очищает пул SPICE и обесценивает сессионный контекст.
Проверка отказов загрузки выполняется на пустых временных каталогах,
где отказ происходит до очистки пула
"""

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any
import numpy as np
import pytest
import spiceypy as spice
from spiceypy.utils.exceptions import SpiceyError
from core.config import (MissionConfig, VisualizationConfig, load_config,
                         load_visualization_config)
from dynamics.kernels import load_kernels
from dynamics.mission import MissionContext, prepare, run


DAY: float = 86400.0
PROBE_OFFSET: np.ndarray = np.array([0.0, 0.0, 5.0e9])
RTOL_WORKING: float = 1.0e-13
RTOL_FINE: float = 3.0e-14


def pytest_configure(config: Any) -> None:
    """
    Регистрирует маркеры тестов
    Args:
        config: Объект конфигурации pytest
    Returns:
        None
    """
    config.addinivalue_line("markers", "slow: длительные проверки")
    config.addinivalue_line("markers", "kernels: требуются кернелы SPICE")


@pytest.fixture(scope="session", autouse=True)
def quiet_logs() -> None:
    """
    Понижает уровень логирования расчетных модулей
    Returns:
        None
    """
    logging.basicConfig(level=logging.ERROR)
    for name in ("dynamics", "targeting", "core", "visualization"):
        logging.getLogger(name).setLevel(logging.ERROR)


@pytest.fixture(scope="session")
def project_root() -> Path:
    """
    Корень репозитория
    Returns:
        Путь к корню проекта
    """
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config_file(project_root: Path) -> Path:
    """
    Путь к mission.yaml, пропуск при отсутствии
    Args:
        project_root: Корень репозитория
    Returns:
        Путь к файлу конфигурации
    """
    path = project_root / "mission.yaml"
    if not path.is_file():
        pytest.skip("mission.yaml не найден в корне проекта")
    return path


@pytest.fixture(scope="session")
def cfg(config_file: Path) -> MissionConfig:
    """
    Разрешенная конфигурация расчета
    Args:
        config_file: Путь к mission.yaml
    Returns:
        Объект MissionConfig
    """
    return load_config(config_file)


@pytest.fixture(scope="session")
def viz(config_file: Path) -> VisualizationConfig:
    """
    Разрешенная конфигурация отображения
    Args:
        config_file: Путь к mission.yaml
    Returns:
        Объект VisualizationConfig
    """
    return load_visualization_config(config_file)


@pytest.fixture(scope="session")
def kernel_paths(cfg: MissionConfig) -> tuple[Path, ...]:
    """
    Загруженные кернелы; пропуск при их отсутствии
    Args:
        cfg: Конфигурация расчета
    Returns:
        Кортеж путей загруженных кернелов
    """
    try:
        return load_kernels(cfg.kernel_dir)
    except (FileNotFoundError, SpiceyError) as exc:
        pytest.skip(f"Кернелы SPICE недоступны: {exc}")


@pytest.fixture(scope="session")
def t0(cfg: MissionConfig, kernel_paths: tuple[Path, ...]) -> float:
    """
    Эпоха старта в TDB
    Args:
        cfg: Конфигурация расчета
        kernel_paths: Загруженные кернелы
    Returns:
        Эфемеридное время старта, с
    """
    return float(spice.str2et(cfg.start_utc))


@pytest.fixture(scope="session")
def context(cfg: MissionConfig, kernel_paths: tuple[Path, ...]) -> MissionContext:
    """
    Эфемериды и каталог тел на весь горизонт миссии
    Args:
        cfg: Конфигурация расчета
        kernel_paths: Загруженные кернелы
    Returns:
        Контекст расчета
    """
    horizon = cfg.flight_days + cfg.post_flight_days + cfg.margin_days
    return prepare(cfg, horizon)


@pytest.fixture(scope="session")
def probe_state(context: MissionContext, t0: float) -> np.ndarray:
    """
    Состояние пробной частицы вне сфер Хилла планет
    Args:
        context: Контекст расчета
        t0: Эпоха старта, с TDB
    Returns:
        Вектор [r, v] длины 6, (м, м/с)
    """
    state = context.ephemeris.state(t0, 399).copy()
    state[:3] += PROBE_OFFSET
    return state


@pytest.fixture(scope="session")
def mission_run(cfg: MissionConfig, context: MissionContext,
                tmp_path_factory: Any) -> tuple[MissionConfig, dict]:
    """
    Однократный сквозной расчет миссии во временный каталог
    Args:
        cfg: Конфигурация расчета
        context: Контекст расчета
        tmp_path_factory: Фабрика временных каталогов pytest
    Returns:
        Пара (сценарий с временными путями, отчет расчета)
    """
    out = tmp_path_factory.mktemp("mission")
    scenario = replace(cfg, output_file=out / "trajectory.npz",
                       report_file=out / "mission.txt")
    report = run(scenario, context=context, save_results=True)
    return scenario, report
