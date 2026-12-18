"""
Оркестратор миссии: Ламберт -> отлет -> пристрелка -> отчет.
Модуль знает порядок этапов, но не знает ни одной конкретной миссии:
все параметры, включая состав тел и коэффициенты продолжения, приходят
из MissionConfig. Ресурсы внедряются через MissionContext
"""

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import numpy as np
import spiceypy as spice
from core.config import MissionConfig
from targeting.bplane import aim_offset
from targeting.corrector import RendezvousCorrector
from . import kernels, lambert
from .bodies import Body, build_catalog, find
from .departure import Departure, lunar_departure
from .ephemeris import ChebyshevEphemeris, SpiceEphemeris, load_or_build
from .gravity import NBodyField
from .maneuvers import capture_plan, hill_sphere
from .propagation import (Propagation, apsis_event, closest_approach,
                          distance_event, propagate)


logger = logging.getLogger(__name__)
DAY: float = 86400.0
AU: float = 1.495978707e11


@dataclass(frozen=True, slots=True)
class MissionContext:
    """
    Разделяемые ресурсы расчета: эфемериды и каталог тел
    Args:
        ephemeris: Таблица эфемерид, покрывающая все сценарии
        catalog: Каталог притягивающих тел
    Returns:
        None
    """

    ephemeris: ChebyshevEphemeris
    catalog: tuple[Body, ...]


def prepare(cfg: MissionConfig, horizon_days: float) -> MissionContext:
    """
    Загружает кернелы и строит эфемериды на расширенный интервал
    Args:
        cfg: Конфигурация миссии
        horizon_days: Требуемое покрытие от эпохи старта, сут
    Returns:
        Контекст для повторного использования в серии расчетов
    """
    paths = kernels.load_kernels(cfg.kernel_dir)
    t0 = float(spice.str2et(cfg.start_utc))
    t_lo = t0 - cfg.margin_days * DAY
    t_hi = t0 + horizon_days * DAY
    ids = list(cfg.bodies)
    kernels.check_coverage(ids, t_lo, t_hi)
    catalog = build_catalog(ids, t0, cfg.oblateness)
    source = SpiceEphemeris(ids)
    table = load_or_build(
        source, paths, t_lo, t_hi, cfg.cache_dir,
        cfg.segment_days * DAY, cfg.degree,
    )
    logger.info(
        "Эфемериды готовы: степень %d, интервал %.3f сут, "
        "покрытие %.1f сут", table.degree, table.segment / DAY,
        (table.coverage[1] - table.coverage[0]) / DAY,
    )
    return MissionContext(table, catalog)


def _ladder(offset: np.ndarray, start_radius: float, floor_radius: float,
            ratio: float) -> list[np.ndarray]:
    """
    Строит лестницу продолжения по радиусу точки прицеливания
    Args:
        offset: Итоговый вектор смещения точки прицеливания, м
        start_radius: Начальный безопасный радиус, м
        floor_radius: Минимально допустимый радиус, м
        ratio: Делитель радиуса на ступень
    Returns:
        Список векторов смещения от большого радиуса к целевому
    """
    norm = float(np.linalg.norm(offset))
    if norm <= 0.0:
        return [offset]
    direction = offset / norm
    target = max(norm, floor_radius)
    radius = max(target, start_radius)
    radii = [radius]
    while radius > target * 1.05:
        radius = max(target, radius / ratio)
        radii.append(radius)
    return [direction * r for r in radii]


def _aim_vector(cfg: MissionConfig, eph: ChebyshevEphemeris, target: Body,
                t_aim: float, v_arrival: np.ndarray) -> np.ndarray:
    """
    Строит смещение точки прицеливания в B-плоскости
    Args:
        cfg: Конфигурация миссии
        eph: Провайдер эфемерид
        target: Целевое тело
        t_aim: Эпоха прицеливания, с TDB
        v_arrival: Ламбертовская скорость прибытия, м/с
    Returns:
        Вектор смещения от центра цели, м
    """
    if cfg.aim_altitude is None:
        return np.zeros(3)
    v_inf = v_arrival - eph.state(t_aim, cfg.target_id)[3:]
    return aim_offset(
        v_inf, target.radius + cfg.aim_altitude, target.gm,
        cfg.b_plane_angle,
    )


def _departure(cfg: MissionConfig, eph: ChebyshevEphemeris,
               catalog: tuple[Body, ...], t0: float, t_aim: float
               ) -> tuple[Departure, np.ndarray, dict[str, float]]:
    """
    Решает Ламберта и строит физически корректный старт с парковки
    Args:
        cfg: Конфигурация миссии
        eph: Провайдер эфемерид
        catalog: Каталог тел
        t0: Эпоха старта TDB, с
        t_aim: Эпоха прицеливания TDB, с
    Returns:
        Кортеж (объект Departure, ламбертовская скорость прибытия,
        словарь невязок проверки Ламберта)
    Raises:
        RuntimeError: Если решение Ламберта не прошло проверку
    """
    body = find(catalog, cfg.departure_id)
    target = find(catalog, cfg.target_id)
    st_dep = eph.state(t0, cfg.departure_id)
    st_arr = eph.state(t_aim, cfg.target_id)
    mu_sun = find(catalog, 10).gm
    v1, v2 = lambert.solve(
        st_dep[:3], st_arr[:3], cfg.flight_days * DAY, mu_sun,
        prograde=cfg.prograde,
    )
    checks = lambert.invariants_error(
        st_dep[:3], st_arr[:3], v1, v2, mu_sun)
    logger.info(
        "Ламберт: |v1|=%.1f м/с, |v2|=%.1f м/с, невязки %s",
        np.linalg.norm(v1), np.linalg.norm(v2), checks,
    )
    if max(checks.values()) > cfg.lambert_check_tol:
        raise RuntimeError(f"Ламберт не прошел проверку: {checks}")
    normal = (None if cfg.departure_normal is None
              else np.asarray(cfg.departure_normal, dtype=float))
    dep = lunar_departure(
        st_dep[:3], st_dep[3:], v1, body.gm,
        body.radius + cfg.parking_altitude, normal,
    )
    logger.info(
        "Отлет: v_inf=%.3f км/с, Delta-v=%.3f км/с, e=%.1f, цель=%s",
        np.linalg.norm(dep.v_inf) / 1e3, dep.delta_v / 1e3,
        dep.eccentricity, target.name_ru or target.name,
    )
    return dep, v2, checks


def run(cfg: MissionConfig, context: MissionContext | None = None,
        save_results: bool = True) -> dict[str, Any]:
    """
    Выполняет полный расчет миссии
    Args:
        cfg: Конфигурация миссии
        context: Готовые эфемериды и каталог; None - построить самостоятельно
        save_results: Сохранять траекторию и отчет на диск
    Returns:
        Словарь с результатами расчета и метриками производительности
    Raises:
        ValueError: Если эфемериды не покрывают интервал сценария
    """
    wall = time.perf_counter()
    if context is None:
        context = prepare(
            cfg, cfg.flight_days + cfg.post_flight_days + cfg.margin_days)
    eph, catalog = context.ephemeris, context.catalog
    t0 = float(spice.str2et(cfg.start_utc))
    t_aim = t0 + cfg.flight_days * DAY
    t_end = t_aim + cfg.post_flight_days * DAY
    if t_end > eph.coverage[1] or t0 < eph.coverage[0]:
        raise ValueError(
            f"Эфемериды покрывают [{eph.coverage[0]:.1f}, "
            f"{eph.coverage[1]:.1f}], требуется [{t0:.1f}, {t_end:.1f}]"
        )
    field = NBodyField(eph, catalog, relativity=cfg.relativity)
    departure = find(catalog, cfg.departure_id)
    target = find(catalog, cfg.target_id)
    primary = find(catalog, cfg.primary_id)
    dep, v_arr, checks = _departure(cfg, eph, catalog, t0, t_aim)
    offset = _aim_vector(cfg, eph, target, t_aim, v_arr)
    guard = cfg.guard_radius_factor * target.radius
    floor = cfg.floor_radius_factor * target.radius
    v0 = dep.v0.copy()
    total_iter = 0
    residual = float("inf")
    converged = False
    for stage, aim in enumerate(
            _ladder(offset, cfg.continuation_start, floor,
                    cfg.continuation_ratio)):
        corrector = RendezvousCorrector(
            field, eph, cfg.target_id, t0, t_aim, dep.r0, aim,
            cfg.rtol, guard,
        )
        res = corrector.solve(
            v0, cfg.correction_tol_m, cfg.max_iterations, cfg.max_dv)
        v0, residual = res.v0, res.residual
        total_iter += res.iterations
        converged = res.converged
        logger.info(
            "Этап %d: |B|=%.1f км, невязка %.3e м, итераций %d, ok=%s",
            stage + 1, np.linalg.norm(aim) / 1e3, residual,
            res.iterations, res.converged,
        )
    events = [apsis_event(eph, cfg.target_id),
              distance_event(eph, cfg.target_id,
                             cfg.impact_radius_factor * target.radius)]
    want = (target.radius if cfg.aim_altitude is None
            else target.radius + cfg.aim_altitude)
    peri_tol = max(cfg.periapsis_tol_min_m,
                   cfg.periapsis_tol_rel * (cfg.aim_altitude or 0.0))
    for k in range(max(1, cfg.aim_refine_iters + 1)):
        prop = propagate(field, t0, np.concatenate((dep.r0, v0)), t_end,
                         rtol=cfg.rtol, events=events, dense=True)
        cands = list(prop.t_events[0]) or [prop.t[0], prop.t[-1]]
        t_ca, peri, st_ca = closest_approach(
            prop, eph, cfg.target_id, cands)
        if cfg.aim_altitude is None or k == cfg.aim_refine_iters:
            break
        if abs(peri - want) < peri_tol or peri <= 0.0:
            break
        offset = offset * (want / peri)
        corrector = RendezvousCorrector(
            field, eph, cfg.target_id, t0, t_aim, dep.r0, offset,
            cfg.rtol, guard,
        )
        res = corrector.solve(
            v0, cfg.correction_tol_m, cfg.max_iterations, cfg.max_dv)
        v0, residual = res.v0, res.residual
        converged = res.converged
        total_iter += res.iterations
        logger.info(
            "Уточнение прицела %d: перицентр %.3f км -> цель %.3f км, "
            "невязка %.3e м", k + 1, peri / 1e3, want / 1e3, residual,
        )
    st_target = eph.state(t_ca, cfg.target_id)
    st_primary = eph.state(t_ca, cfg.primary_id)
    v_rel = st_ca[3:] - st_target[3:]
    hill = hill_sphere(
        target.gm, primary.gm,
        float(np.linalg.norm(st_target[:3] - st_primary[:3])),
    )
    plan_circ = capture_plan(v_rel, peri, target.gm, hill_radius=hill)
    plan_ell = capture_plan(v_rel, peri, target.gm,
                            apoapsis=cfg.capture_apoapsis, hill_radius=hill)
    speeds = np.linalg.norm(prop.y[:, 3:], axis=1)
    radii = np.linalg.norm(prop.y[:, :3], axis=1)
    report: dict[str, Any] = {
        "config": {k: str(v) if isinstance(v, Path) else v
                   for k, v in asdict(cfg).items()},
        "mission_name": cfg.name,
        "departure_name": departure.name_ru or departure.name,
        "target_name": target.name_ru or target.name,
        "primary_name": primary.name_ru or primary.name,
        "start_utc": cfg.start_utc,
        "start_et": t0,
        "aim_et": t_aim,
        "r0_m": dep.r0.tolist(),
        "v0_corrected_m_s": v0.tolist(),
        "v0_lambert_m_s": dep.v0.tolist(),
        "v0_norm_m_s": float(np.linalg.norm(v0)),
        "departure_delta_v_m_s": dep.delta_v,
        "departure_v_circular_m_s": dep.v_circular,
        "v_inf_departure_m_s": float(np.linalg.norm(dep.v_inf)),
        "departure_eccentricity": dep.eccentricity,
        "aim_offset_m": offset.tolist(),
        "aim_radius_m": float(np.linalg.norm(offset)),
        "correction_residual_m": residual,
        "correction_iterations": total_iter,
        "correction_converged": converged,
        "closest_approach_et": t_ca,
        "closest_approach_utc": spice.et2utc(t_ca, "C", 3),
        "periapsis_m": peri,
        "periapsis_target_m": want,
        "periapsis_error_m": peri - want,
        "periapsis_altitude_m": peri - target.radius,
        "target_radius_m": target.radius,
        "flight_days_actual": (t_ca - t0) / DAY,
        "v_rel_target_m_s": float(np.linalg.norm(v_rel)),
        "speed_min_m_s": float(speeds.min()),
        "speed_max_m_s": float(speeds.max()),
        "speed_mean_m_s": float(speeds.mean()),
        "perihelion_au": float(radii.min() / AU),
        "aphelion_au": float(radii.max() / AU),
        "hill_radius_m": hill,
        "capture_circular": plan_circ.as_dict(),
        "capture_elliptic": plan_ell.as_dict(),
        "delta_v_total_m_s": dep.delta_v + plan_ell.delta_v,
        "lambert_checks": checks,
        "impacted": prop.terminated,
        "ephemeris_degree": eph.degree,
        "n_steps": prop.n_steps,
        "n_rhs_eval": prop.n_eval,
        "wall_time_s": time.perf_counter() - wall,
    }
    if save_results:
        _save(cfg, prop, report)
    return report


def _save(cfg: MissionConfig, prop: Propagation,
          report: dict[str, Any]) -> None:
    """
    Сохраняет траекторию, JSON-метрики и текстовый отчет
    Args:
        cfg: Конфигурация миссии
        prop: Результат интегрирования
        report: Словарь метрик миссии
    Returns:
        None
    """
    cfg.output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cfg.output_file, t=prop.t, states=prop.y,
        start_et=report["start_et"], end_et=float(prop.t[-1]),
        start_utc=cfg.start_utc, target_id=cfg.target_id,
        departure_id=cfg.departure_id, primary_id=cfg.primary_id,
        bodies=np.asarray(cfg.bodies, dtype=int),
        mission_name=cfg.name,
        closest_approach_et=report["closest_approach_et"],
        min_distance=report["periapsis_m"],
        relative_speed=report["v_rel_target_m_s"],
        v0=np.array(report["v0_corrected_m_s"]),
        r0=np.array(report["r0_m"]),
    )
    cfg.report_file.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_file.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    circ = report["capture_circular"]
    ell = report["capture_elliptic"]
    dep_name = report["departure_name"]
    tgt_name = report["target_name"]
    lines = [
        f"=== ОТЧЕТ О ПЕРЕЛЕТЕ: {dep_name} – {tgt_name} ===",
        f"Миссия: {cfg.name or 'без имени'}   схема: {cfg.mode}",
        f"Старт: {report['start_utc']}",
        f"Номинальный TOF: {cfg.flight_days:.1f} сут",
        f"Притягивающих тел: {len(cfg.bodies)}, "
        f"степень эфемерид: {report['ephemeris_degree']}",
        "",
        "--- Начальные условия ---",
        f"r0 = {report['r0_m']} м",
        f"v0 (скорр.) = {report['v0_corrected_m_s']} м/с",
        f"|v0| = {report['v0_norm_m_s']:.4f} м/с",
        f"v_inf отн. тела отлета: "
        f"{report['v_inf_departure_m_s'] / 1e3:.4f} км/с",
        f"Delta-v от парковочной орбиты: "
        f"{report['departure_delta_v_m_s'] / 1e3:.4f} км/с",
        "",
        "--- Пристрелка ---",
        f"Радиус прицеливания |B|: {report['aim_radius_m'] / 1e3:.3f} км",
        f"Финальная невязка: {report['correction_residual_m']:.3f} м "
        f"за {report['correction_iterations']} итераций "
        f"(сошлось: {report['correction_converged']})",
        "",
        "--- Траектория ---",
        f"Перигелий: {report['perihelion_au']:.4f} а.е., "
        f"афелий: {report['aphelion_au']:.4f} а.е.",
        f"Скорость: min {report['speed_min_m_s'] / 1e3:.3f} / "
        f"mean {report['speed_mean_m_s'] / 1e3:.3f} / "
        f"max {report['speed_max_m_s'] / 1e3:.3f} км/с",
        "",
        "--- Сближение ---",
        f"Эпоха: {report['closest_approach_utc']}",
        f"Перицентр: {report['periapsis_m'] / 1e3:.4f} км "
        f"(высота {report['periapsis_altitude_m'] / 1e3:.4f} км)",
        f"Ошибка перицентра: {report['periapsis_error_m']:.1f} м "
        f"при цели {report['periapsis_target_m'] / 1e3:.4f} км",
        f"Фактический TOF: {report['flight_days_actual']:.6f} сут",
        f"v отн. цели: {report['v_rel_target_m_s'] / 1e3:.4f} км/с",
        "",
        "--- Бюджет захвата ---",
        f"Сфера Хилла цели: {report['hill_radius_m'] / 1e3:.0f} км",
        f"Круговая орбита: Delta-v = {circ['delta_v']:.1f} м/с",
        f"Эллипс (апоцентр {ell['apoapsis'] / 1e3:.0f} км): "
        f"Delta-v = {ell['delta_v']:.1f} м/с, "
        f"устойчива: {ell['stable']}",
        f"Суммарный Delta-v (отлет + захват): "
        f"{report['delta_v_total_m_s'] / 1e3:.4f} км/с",
        "",
        f"Шагов: {report['n_steps']}, вызовов RHS: {report['n_rhs_eval']}",
        f"Время расчета: {report['wall_time_s']:.2f} с",
    ]
    cfg.report_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Отчет сохранен: %s", cfg.report_file)
