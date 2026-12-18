"""
CLI визуализации рассчитанной траектории перелета.
Обе конфигурации читаются из mission.yaml: расчет через load_config,
отображение через load_visualization_config. Флаги CLI переопределяют
только то, что указано явно; остальное берется из конфига
"""

import argparse
import logging
from pathlib import Path
from core.config import (DEFAULT_CONFIG_FILE, THEME_NAMES, VIEW_NAMES,
                         load_config, load_visualization_config)
from visualization import animate, load_scene, make_all


_THEMES: tuple[str, ...] = THEME_NAMES + ("both",)
_VIEWS: tuple[str, ...] = VIEW_NAMES + ("saturn", "titan")


def _parse_args() -> argparse.Namespace:
    """
    Разбирает аргументы командной строки
    Returns:
        Пространство имен с аргументами
    """
    parser = argparse.ArgumentParser(description="Визуализация перелета")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_FILE,
                        help="YAML-файл конфигурации миссии")
    parser.add_argument("--trajectory", type=Path, default=None,
                        help="файл траектории; по умолчанию из paths")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="каталог графиков; по умолчанию из visualization")
    parser.add_argument("--theme", choices=_THEMES, default=None,
                        help="оформление графиков; по умолчанию из конфига")
    parser.add_argument("--animate", action="store_true",
                        help="2D-анимация вместо графиков")
    parser.add_argument("--save-gif", type=Path, default=None)
    parser.add_argument("--view", choices=_VIEWS, default=None,
                        help="начальный вид камеры")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--stars", type=int, default=None)
    parser.add_argument("--twinkle", type=int, default=None)
    parser.add_argument("--dpi", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fast", action="store_true",
                        help="минимальная нагрузка на отрисовку")
    parser.add_argument("--no-blit", action="store_true")
    parser.add_argument("--no-autopause", action="store_true")
    parser.add_argument("--sparks", action="store_true")
    parser.add_argument("--no-nebula", action="store_true")
    parser.add_argument("--no-trail", action="store_true")
    parser.add_argument("--no-glow", action="store_true")
    parser.add_argument("--no-labels", action="store_true")
    return parser.parse_args()


def main() -> None:
    """
    Строит графики или интерактивную анимацию по траектории
    Returns:
        None
    """
    args = _parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)-7s %(name)s: %(message)s")
    cfg = load_config(args.config)
    viz = load_visualization_config(args.config)
    trajectory = (cfg.output_file if args.trajectory is None
                  else args.trajectory)
    scene = load_scene(trajectory, cfg, viz, args.config)
    print(f"Миссия: {scene.mission_name or '(без имени)'}")
    print(f"Маршрут: {scene.name_of(scene.departure_id)} -> "
          f"{scene.name_of(scene.target_id)}")
    print(f"Траектория: {len(scene.t)} узлов, "
          f"{scene.days(scene.t[-1:])[0]:.1f} суток")
    print(f"Перицентр: {scene.periapsis_m / 1e3:.1f} км, "
          f"масштаб пролета {scene.scales.tau_s:.1f} с")
    if args.animate or args.save_gif is not None:
        anim = viz.animation
        animate(
            scene,
            n_frames=args.frames,
            save_path=args.save_gif,
            fps=args.fps,
            stars=anim.fast_stars if args.fast else args.stars,
            twinkle=0 if args.fast else args.twinkle,
            dpi=args.dpi,
            seed=args.seed,
            view=args.view,
            speed=args.speed,
            autopause=anim.autopause and not args.no_autopause,
            nebula=anim.nebula and not (args.fast or args.no_nebula),
            trail=anim.trail and not args.no_trail,
            glow=anim.glow and not (args.fast or args.no_glow),
            labels=anim.labels and not args.no_labels,
            sparks=(anim.sparks or args.sparks) and not args.fast,
            blit=anim.blit and not args.no_blit,
        )
        if args.save_gif is not None:
            print(f"Анимация сохранена: {args.save_gif}")
        return
    theme = viz.plots.theme if args.theme is None else args.theme
    out_dir = viz.plots.out_dir if args.out_dir is None else args.out_dir
    if theme in ("science", "both"):
        for path in make_all(scene, out_dir, "science"):
            print(f"[научный] {path}")
    if theme in ("cosmic", "both"):
        for path in make_all(scene, out_dir / viz.plots.cosmic_subdir,
                             "cosmic"):
            print(f"[космический] {path}")


if __name__ == "__main__":
    main()
