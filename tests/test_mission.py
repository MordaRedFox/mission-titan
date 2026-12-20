"""
Сквозной сценарий: достижение цели, отчет, артефакты, сходимость
"""

import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from core.config import MissionConfig
from dynamics.mission import MissionContext, run


pytestmark = [pytest.mark.kernels, pytest.mark.slow]


def test_periapsis_altitude_achieved(mission_run, cfg: MissionConfig) -> None:
    """
    Высота перицентра совпадает с заданной в пределах допуска
    Args:
        mission_run: Результат сквозного расчета
        cfg: Конфигурация расчета
    Returns:
        None
    """
    _, report = mission_run
    assert cfg.aim_altitude is not None
    tolerance = max(cfg.periapsis_tol_min_m,
                    cfg.periapsis_tol_rel * cfg.aim_altitude)
    assert abs(report["periapsis_error_m"]) < tolerance


def test_correction_converged(mission_run) -> None:
    """
    Пристрелка сошлась по невязке, а не по приращению
    Args:
        mission_run: Результат сквозного расчета
    Returns:
        None
    """
    scenario, report = mission_run
    assert report["correction_converged"] is True
    assert report["correction_residual_m"] < scenario.correction_tol_m


def test_lambert_invariants_in_report(mission_run, cfg: MissionConfig) -> None:
    """
    Невязки проверки Ламберта в отчете ниже порога
    Args:
        mission_run: Результат сквозного расчета
        cfg: Конфигурация расчета
    Returns:
        None
    """
    _, report = mission_run
    assert max(report["lambert_checks"].values()) < cfg.lambert_check_tol


def test_no_impact(mission_run) -> None:
    """
    Траектория не прервана столкновением
    Args:
        mission_run: Результат сквозного расчета
    Returns:
        None
    """
    _, report = mission_run
    assert report["impacted"] is False


def test_flight_time_close_to_nominal(mission_run, cfg: MissionConfig) -> None:
    """
    Фактическое время перелета близко к номинальному
    Args:
        mission_run: Результат сквозного расчета
        cfg: Конфигурация расчета
    Returns:
        None
    """
    _, report = mission_run
    assert abs(report["flight_days_actual"] - cfg.flight_days) < 1.0


def test_report_keys_complete(mission_run) -> None:
    """
    Отчет содержит все ключи, нужные визуализации и статье
    Args:
        mission_run: Результат сквозного расчета
    Returns:
        None
    """
    _, report = mission_run
    required = {
        "config", "mission_name", "departure_name", "target_name",
        "primary_name", "start_utc", "start_et", "aim_et",
        "r0_m", "v0_corrected_m_s", "v0_norm_m_s",
        "departure_delta_v_m_s", "v_inf_departure_m_s",
        "departure_eccentricity", "aim_offset_m", "aim_radius_m",
        "correction_residual_m", "correction_iterations",
        "correction_converged", "closest_approach_et",
        "closest_approach_utc", "periapsis_m", "periapsis_target_m",
        "periapsis_error_m", "periapsis_altitude_m", "target_radius_m",
        "flight_days_actual", "v_rel_target_m_s", "speed_min_m_s",
        "speed_max_m_s", "speed_mean_m_s", "perihelion_au",
        "aphelion_au", "hill_radius_m", "capture_circular",
        "capture_elliptic", "delta_v_total_m_s", "lambert_checks",
        "impacted", "ephemeris_degree", "n_steps", "n_rhs_eval",
        "wall_time_s",
    }
    assert required <= set(report)


def test_speed_ordering(mission_run) -> None:
    """
    Максимум скорости в начале, минимум у внешней планеты
    Args:
        mission_run: Результат сквозного расчета
    Returns:
        None
    """
    _, report = mission_run
    assert (report["speed_min_m_s"] < report["speed_mean_m_s"]
            < report["speed_max_m_s"])
    assert report["speed_max_m_s"] == pytest.approx(
        report["v0_norm_m_s"], rel=0.05)


def test_artifacts_written(mission_run) -> None:
    """
    Созданы npz, txt и json с ожидаемыми ключами
    Args:
        mission_run: Результат сквозного расчета
    Returns:
        None
    """
    scenario, report = mission_run
    assert scenario.output_file.is_file()
    assert scenario.report_file.is_file()
    json_path = scenario.report_file.with_suffix(".json")
    assert json_path.is_file()
    stored = json.loads(json_path.read_text("utf-8"))
    assert stored["periapsis_m"] == pytest.approx(report["periapsis_m"])
    with np.load(scenario.output_file) as data:
        required = {"t", "states", "start_et", "end_et", "start_utc",
                    "target_id", "departure_id", "primary_id", "bodies",
                    "closest_approach_et", "min_distance",
                    "relative_speed", "v0", "r0"}
        assert required <= set(data.files)
        assert data["states"].shape[1] == 6
        assert np.all(np.diff(data["t"]) > 0.0)


def test_saved_config_matches_scenario(mission_run) -> None:
    """
    В отчете сохранена разрешенная конфигурация сценария
    Args:
        mission_run: Результат сквозного расчета
    Returns:
        None
    """
    scenario, report = mission_run
    stored = report["config"]
    assert stored["target_id"] == scenario.target_id
    assert stored["flight_days"] == pytest.approx(scenario.flight_days)
    assert Path(stored["output_file"]) == scenario.output_file


def test_run_without_saving_is_pure(cfg: MissionConfig, context: MissionContext,
                                    tmp_path: Path) -> None:
    """
    save_results=False не создает файлов
    Args:
        cfg: Конфигурация расчета
        context: Контекст расчета
        tmp_path: Временный каталог
    Returns:
        None
    """
    scenario = replace(cfg, output_file=tmp_path / "none.npz",
                       report_file=tmp_path / "none.txt")
    report = run(scenario, context=context, save_results=False)
    assert report["periapsis_m"] > 0.0
    assert not scenario.output_file.exists()
    assert not scenario.report_file.exists()


def test_coverage_guard_rejected(cfg: MissionConfig, context: MissionContext) -> None:
    """
    Сценарий за пределами покрытия эфемерид отвергается
    Args:
        cfg: Конфигурация расчета
        context: Контекст расчета
    Returns:
        None
    """
    scenario = replace(cfg, flight_days=cfg.flight_days + 5000.0)
    with pytest.raises(ValueError):
        run(scenario, context=context, save_results=False)


def test_tolerance_convergence(cfg: MissionConfig, context: MissionContext) -> None:
    """
    Рабочий допуск 1e-13 сошелся относительно 3e-14
    Args:
        cfg: Конфигурация расчета
        context: Контекст расчета
    Returns:
        None
    """
    working = run(replace(cfg, rtol=1.0e-13), context=context,
                  save_results=False)
    fine = run(replace(cfg, rtol=3.0e-14), context=context,
               save_results=False)
    assert abs(working["periapsis_m"] - fine["periapsis_m"]) < 200.0
    assert abs(working["closest_approach_et"]
               - fine["closest_approach_et"]) < 1.0
