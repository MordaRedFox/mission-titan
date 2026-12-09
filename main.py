"""
CLI расчета траектории перелета от Луны к Титану
"""

import argparse
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any
from dynamics.config import MissionConfig
from dynamics.mission import run


def _parse_args() -> argparse.Namespace:
    """
    Разбирает аргументы командной строки
    Returns:
        Пространство имн с аргументами
    """
    parser = argparse.ArgumentParser(
        description="Перелет Луна -> Титан: расчет траектории")
    parser.add_argument("--config", type=Path, default=None,
                        help="JSON-файл конфигурации")
    parser.add_argument("--tof-days", type=float, default=None,
                        help="номинальное время перелета, сут")
    parser.add_argument("--aim-alt-km", type=float, default=None,
                        help="высота перицентра у Титана, км")
    parser.add_argument("--rtol", type=float, default=None,
                        help="относительный допуск интегратора")
    parser.add_argument("--no-relativity", action="store_true",
                        help="отключить 1PN поправку Солнца")
    parser.add_argument("--no-oblateness", action="store_true",
                        help="отключить J2 планет")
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
    cfg = (MissionConfig.from_json(args.config) if args.config
           else MissionConfig())
    overrides: dict[str, Any] = {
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
    report = run(cfg)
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
    print(f"v отн. Титана ......... "
          f"{report['v_rel_target_m_s'] / 1e3:.3f} км/с")
    print(f"Delta-v захвата (эллипс) "
          f"{report['capture_elliptic']['delta_v']:.0f} м/с")
    print(f"Время расчета ......... {report['wall_time_s']:.1f} с")


if __name__ == "__main__":
    main()
