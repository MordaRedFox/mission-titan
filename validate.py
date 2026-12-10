"""
Независимая валидация физической модели и численного интегратора.
Эталонами служат аналитические интегралы движения и эфемериды NASA,
а не результаты самой миссии. Каждая проверка изолирована: падение
одной не скрывает результаты остальных
"""

import argparse
import logging
from dataclasses import replace
from typing import Callable
import numpy as np
import spiceypy as spice
from dynamics.bodies import find
from dynamics.config import MissionConfig
from dynamics.gravity import NBodyField
from dynamics.mission import MissionContext, prepare, run
from dynamics.propagation import propagate
from targeting.corrector import StmPropagator


DAY: float = 86400.0
_PROBE_OFFSET: np.ndarray = np.array([0.0, 0.0, 5.0e9])
RTOL_FINE: float = 3.0e-14


def _verdict(name: str, value: float, limit: float | None, unit: str) -> bool:
    """
    Печатает результат проверки и возвращает признак успеха
    Args:
        name: Название проверки
        value: Измеренная величина
        limit: Порог приемлемости; None - информационная строка
        unit: Единица измерения
    Returns:
        True, если порог не превышен либо строка информационная
    """
    if limit is None:
        print(f"  [INFO] {name}: {value:.4e} {unit}")
        return True
    ok = value <= limit
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: "
          f"{value:.4e} {unit} (порог {limit:.1e})")
    return ok


def _probe_state(ctx: MissionContext, t0: float) -> np.ndarray:
    """
    Состояние пробной частицы вдали от планет
    Args:
        ctx: Контекст с эфемеридами и каталогом
        t0: Начальная эпоха TDB, с
    Returns:
        Вектор состояния [r, v], (м, м/с)
    """
    state = ctx.ephemeris.state(t0, 399).copy()
    state[:3] += _PROBE_OFFSET
    return state


def check_kepler(ctx: MissionContext, t0: float) -> bool:
    """
    Проверяет сохранение энергии и момента в двухтельной задаче
    Args:
        ctx: Контекст с эфемеридами и каталогом
        t0: Начальная эпоха TDB, с
    Returns:
        True, если дрейф интегралов движения в пределах допуска
    """
    print("\n[1] Двухтельная задача: сохранение интегралов (2 витка)")
    others = [b.naif_id for b in ctx.catalog if b.naif_id != 10]
    field = NBodyField(ctx.ephemeris, ctx.catalog, relativity=False,
                       indirect=False, exclude=others)
    mu = find(ctx.catalog, 10).gm
    state0 = _probe_state(ctx, t0)
    prop = propagate(field, t0, state0, t0 + 730.0 * DAY,
                     rtol=1e-13, dense=False)
    r = prop.y[:, :3]
    v = prop.y[:, 3:]
    energy = (0.5 * np.einsum("ij,ij->i", v, v)
              - mu / np.linalg.norm(r, axis=1))
    mom = np.linalg.norm(np.cross(r, v), axis=1)
    d_e = float(np.max(np.abs(energy / energy[0] - 1.0)))
    d_h = float(np.max(np.abs(mom / mom[0] - 1.0)))
    ok = _verdict("дрейф энергии", d_e, 1e-10, "отн.")
    ok &= _verdict("дрейф момента", d_h, 1e-10, "отн.")
    print(f"  шагов: {prop.n_steps}, вызовов RHS: {prop.n_eval}")
    return ok


def check_reversibility(ctx: MissionContext, t0: float) -> bool:
    """
    Проверяет обратимость и ее сходимость по допуску.
    Ошибка кругового хода - чистая погрешность дискретизации: эфемериды
    симметричны по времени и в обратном ходе сокращаются. Поэтому она
    обязана убывать при уменьшении rtol; постоянная составляющая
    означала бы дефект модели
    Args:
        ctx: Контекст с эфемеридами и каталогом
        t0: Начальная эпоха TDB, с
    Returns:
        True, если на строгом допуске возврат точнее порога
    """
    print("\n[2] Обратимость: 300 суток вперед и назад, два допуска")
    field = NBodyField(ctx.ephemeris, ctx.catalog)
    state0 = _probe_state(ctx, t0)
    ok = True
    for tol, limit in ((1e-13, None), (RTOL_FINE, 1.0)):
        fwd = propagate(field, t0, state0, t0 + 300.0 * DAY,
                        rtol=tol, dense=False)
        back = propagate(field, t0 + 300.0 * DAY, fwd.y[-1], t0,
                         rtol=tol, dense=False)
        dr = float(np.linalg.norm(back.y[-1][:3] - state0[:3]))
        dv = float(np.linalg.norm(back.y[-1][3:] - state0[3:]))
        tag = f"rtol={tol:.0e}"
        print(f"  {tag}: шагов {fwd.n_steps} + {back.n_steps}")
        ok &= _verdict(f"положение ({tag})", dr, limit, "м")
        ok &= _verdict(f"скорость ({tag})", dv,
                       1e-6 if limit is not None else None, "м/с")
    return ok


def check_stm(ctx: MissionContext, t0: float) -> bool:
    """
    Сверяет матрицу чувствительности с конечными разностями
    Args:
        ctx: Контекст с эфемеридами и каталогом
        t0: Начальная эпоха TDB, с
    Returns:
        True, если относительное расхождение якобиана мало
    """
    print("\n[3] STM против центральных конечных разностей (200 суток)")
    field = NBodyField(ctx.ephemeris, ctx.catalog)
    state0 = _probe_state(ctx, t0)
    t1 = t0 + 200.0 * DAY
    _, phi = StmPropagator(field).run(t0, state0, t1, rtol=1e-13)
    jac_stm = phi[:3, 3:]
    jac_fd = np.zeros((3, 3))
    step = 0.1
    for j in range(3):
        dv = np.zeros(3)
        dv[j] = step
        delta = np.concatenate((np.zeros(3), dv))
        plus = propagate(field, t0, state0 + delta, t1,
                         rtol=1e-13, dense=False)
        minus = propagate(field, t0, state0 - delta, t1,
                          rtol=1e-13, dense=False)
        jac_fd[:, j] = (plus.y[-1][:3] - minus.y[-1][:3]) / (2.0 * step)
    err = float(np.linalg.norm(jac_stm - jac_fd)
                / np.linalg.norm(jac_stm))
    return _verdict("относительное расхождение", err, 1e-5, "отн.")


def check_planet_tracking(ctx: MissionContext, t0: float) -> bool:
    """
    Воспроизводит эфемериду Марса интегрированием пробной частицы.
    Центральный член двухтельной задачи Солнце-Марс требует
    G(M_sun + M_mars), поэтому GM Марса добавляется к GM Солнца,
    а сам Марс исключается из притягивающих тел. Остаточное
    расхождение полной модели определяется неучтенными астероидами
    Args:
        ctx: Контекст с эфемеридами и каталогом
        t0: Начальная эпоха TDB, с
    Returns:
        True, если полная модель воспроизводит эфемериду точнее порога
    """
    print("\n[4] Воспроизведение эфемериды Марса за 400 суток")
    mars = find(ctx.catalog, 4)
    catalog = tuple(
        replace(b, gm=b.gm + mars.gm) if b.naif_id == 10 else b
        for b in ctx.catalog)
    state0 = ctx.ephemeris.state(t0, 4)
    t1 = t0 + 400.0 * DAY
    times = np.linspace(t0, t1, 400)
    ref = np.array([ctx.ephemeris.state(float(t), 4)[:3] for t in times])
    variants = (
        ("полная модель", True, True, 100.0),
        ("без непрямых членов", False, True, None),
        ("без 1PN поправки", True, False, None),
    )
    ok = True
    for label, indirect, relativity, limit in variants:
        field = NBodyField(ctx.ephemeris, catalog,
                           relativity=relativity, indirect=indirect,
                           exclude=(4,))
        prop = propagate(field, t0, state0, t1, rtol=1e-13, dense=True)
        dev = np.linalg.norm(prop.dense(times).T[:, :3] - ref, axis=1)
        ok &= _verdict(label, float(dev.max()) / 1000.0, limit, "км")
    return ok


def check_convergence(cfg: MissionConfig, ctx: MissionContext,
                      fast: bool = False) -> bool:
    """
    Измеряет сходимость полного сценария по допуску интегратора
    Args:
        cfg: Базовая конфигурация миссии
        ctx: Контекст с эфемеридами и каталогом
        fast: Пропустить заведомо непригодный допуск 1e-10
    Returns:
        True, если рабочий допуск 1e-13 сошелся для целей миссии
    """
    print(f"\n[5] Сходимость сценария по rtol (эталон {RTOL_FINE:.0e})")
    tols = (1e-12, 1e-13, RTOL_FINE) if fast else (
        1e-10, 1e-12, 1e-13, RTOL_FINE)
    reports = [run(replace(cfg, rtol=tol), context=ctx, save_results=False)
               for tol in tols]
    base = reports[-1]
    v_base = np.array(base["v0_corrected_m_s"])
    for tol, rep in zip(tols, reports):
        dv = float(np.linalg.norm(
            np.array(rep["v0_corrected_m_s"]) - v_base))
        dp = rep["periapsis_m"] - base["periapsis_m"]
        dt = rep["closest_approach_et"] - base["closest_approach_et"]
        print(f"  rtol={tol:.0e}: |dv0|={dv:.4e} м/с, "
              f"dperi={dp:+.3f} м, dt_ca={dt:+.6f} с, "
              f"шагов={rep['n_steps']}, RHS={rep['n_rhs_eval']}, "
              f"{rep['wall_time_s']:.2f} с")
    working = reports[-2]
    return _verdict(
        f"1e-13 против {RTOL_FINE:.0e}, перицентр",
        abs(working["periapsis_m"] - base["periapsis_m"]), 200.0, "м")


def _safe(check: Callable, *args) -> bool:
    """
    Запускает проверку, перехватывая ее падение.
    Перехват широкого исключения здесь намеренный: это тестовый
    раннер, и падение одной проверки не должно скрывать остальные
    Args:
        check: Функция проверки
        args: Аргументы проверки
    Returns:
        True, если проверка выполнена и пройдена
    """
    try:
        return bool(check(*args))
    except Exception as exc:
        print(f"  [ERROR] {check.__name__}: "
              f"{type(exc).__name__}: {exc}")
        return False


def main() -> None:
    """
    Запускает все проверки и печатает итоговый вердикт
    Returns:
        None
    """
    parser = argparse.ArgumentParser(description="Валидация модели")
    parser.add_argument("--rtol", type=float, default=1e-13)
    parser.add_argument("--skip-mission", action="store_true")
    parser.add_argument("--fast", action="store_true",
                        help="пропустить заведомо непригодный rtol=1e-10")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)-7s %(name)s: %(message)s")
    cfg = replace(MissionConfig(), rtol=args.rtol)
    horizon = cfg.flight_days + cfg.post_flight_days + 30.0
    ctx = prepare(cfg, horizon)
    t0 = float(spice.str2et(cfg.start_utc))
    results = [
        _safe(check_kepler, ctx, t0),
        _safe(check_reversibility, ctx, t0),
        _safe(check_stm, ctx, t0),
        _safe(check_planet_tracking, ctx, t0),
    ]
    if not args.skip_mission:
        results.append(_safe(check_convergence, cfg, ctx, args.fast))
    passed = sum(results)
    print(f"\n=== ИТОГ: {passed}/{len(results)} проверок пройдено",
          "===" if all(results) else "(есть проблемы) ===")


if __name__ == "__main__":
    main()
