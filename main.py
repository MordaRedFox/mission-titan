"""
CLI расчета траектории межпланетного перелета.
Начальные условия читаются из mission.yaml; флаги позволяют точечно
переопределить отдельные параметры, не правя файл
"""

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from dynamics.catalog import name_ru
from dynamics.config import DEFAULT_CONFIG_FILE, load_config
from dynamics.mission import run


def _parse_args() -> argparse.Namespace:
    """
    Разбирает аргументы командной строки
    Returns:
        Пространство имен с аргументами
    """
    parser = argparse.ArgumentParser(
        description="Расчет траектории перелета по mission.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_FILE,
                        help="YAML-файл начальных условий")
    parser.add_argument("--start-utc", type=str, default=None,
                        help="переопределить эпоху старта (ISO 8601)")
    parser.add_argument("--tof-days", type=float, default=None,
                        help="номинальное время перелета, сут")
    parser.add_argument("--aim-alt-km", type=float, default=None,
                        help="высота перицентра у цели, км")
    parser.add_argument("--rtol", type=float, default=None,
                        help="относительный допуск интегратора")
    parser.add_argument("--no-relativity", action="store_true",
                        help="отключить 1PN поправку Солнца")
    parser.add_argument("--no-oblateness", action="store_true",
                        help="отключить J2 планет")
    parser.add_argument("--dump-config", action="store_true",
                        help="напечатать разрешенную конфигурацию и выйти")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="подробный лог")
    return parser.parse_args()


def main() -> None:
    """
    Запускает расчет миссии и печатает краткую сводку
    Returns:
        None
    """
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)-7s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    overrides: dict[str, Any] = {
        "start_utc": args.start_utc,
        "flight_days": args.tof_days,
        "rtol": args.rtol,
        "aim_altitude": (None if args.aim_alt_km is None
                         else args.aim_alt_km * 1e3),
    }
    if args.no_relativity:
        overrides["relativity"] = False
    if args.no_oblateness:
        overrides["oblateness"] = False
    cfg = replace(cfg, **{k: v for k, v in overrides.items()
                          if v is not None})
    if args.dump_config:
        print(json.dumps(
            {k: str(v) if isinstance(v, Path) else v
             for k, v in asdict(cfg).items()},
            indent=2, ensure_ascii=False))
        return
    print(f"Миссия: {cfg.name or 'без имени'}")
    print(f"Маршрут: {name_ru(cfg.departure_id)} -> "
          f"{name_ru(cfg.target_id)} ({cfg.mode})")
    report = run(cfg)
    target = report["target_name"]
    print("\n=== СВОДКА ===")
    print(f"|v0| .................. {report['v0_norm_m_s']:.1f} м/с")
    print(f"Delta-v от парковки ... "
          f"{report['departure_delta_v_m_s'] / 1e3:.4f} км/с")
    print(f"Невязка пристрелки .... "
          f"{report['correction_residual_m']:.1f} м "
          f"(сошлось: {report['correction_converged']})")
    print(f"Сближение ............. {report['closest_approach_utc']}")
    print(f"Высота перицентра ..... "
          f"{report['periapsis_altitude_m'] / 1e3:.1f} км")
    print(f"v отн. {target} ....... "
          f"{report['v_rel_target_m_s'] / 1e3:.3f} км/с")
    print(f"Delta-v захвата ....... "
          f"{report['capture_elliptic']['delta_v']:.0f} м/с")
    print(f"Время расчета ......... {report['wall_time_s']:.1f} с")


if __name__ == "__main__":
    main()
