"""
CLI визуализации рассчитанной траектории перелета
"""

import argparse
import logging
from pathlib import Path
from dynamics.config import MissionConfig
from visualization import animate, load_scene, make_all


_VIEWS = ("overview", "inner", "saturn", "titan", "follow")
_THEMES = ("science", "cosmic", "both")


def _parse_args() -> argparse.Namespace:
    """
    Разбирает аргументы командной строки
    Returns:
        Пространство имен с аргументами
    """
    parser = argparse.ArgumentParser(description="Визуализация перелета")
    parser.add_argument("--trajectory", type=Path,
                        default=Path("data/trajectory/trajectory.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("images"))
    parser.add_argument("--theme", choices=_THEMES, default="science",
                        help="оформление графиков: научное, космическое, оба")
    parser.add_argument("--animate", action="store_true",
                        help="2D-анимация вместо графиков")
    parser.add_argument("--save-gif", type=Path, default=None)
    parser.add_argument("--view", choices=_VIEWS, default="overview",
                        help="начальный вид камеры")
    parser.add_argument("--frames", type=int, default=1800,
                        help="число кадров; 1800 при 25 кадр/с ≈ 72 с")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="темп: кадров за такт, 0.125..8")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--stars", type=int, default=600)
    parser.add_argument("--twinkle", type=int, default=60)
    parser.add_argument("--dpi", type=int, default=90)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--fast", action="store_true",
                        help="минимальная нагрузка на отрисовку")
    parser.add_argument("--no-blit", action="store_true")
    parser.add_argument("--no-autopause", action="store_true",
                        help="не останавливаться на сближении")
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
    scene = load_scene(args.trajectory, MissionConfig())
    print(f"Траектория: {len(scene.t)} узлов, "
          f"{scene.days(scene.t[-1:])[0]:.1f} суток")
    print(f"Перицентр: {scene.periapsis_m / 1e3:.1f} км")
    if args.animate or args.save_gif is not None:
        animate(scene, n_frames=args.frames, save_path=args.save_gif,
                fps=args.fps, stars=220 if args.fast else args.stars,
                twinkle=0 if args.fast else args.twinkle,
                dpi=args.dpi, seed=args.seed, view=args.view,
                speed=args.speed, autopause=not args.no_autopause,
                nebula=not (args.fast or args.no_nebula),
                trail=not args.no_trail,
                glow=not (args.fast or args.no_glow),
                labels=not args.no_labels,
                sparks=args.sparks and not args.fast,
                blit=not args.no_blit)
        if args.save_gif is not None:
            print(f"Анимация сохранена: {args.save_gif}")
        return
    if args.theme in ("science", "both"):
        for path in make_all(scene, args.out_dir, "science"):
            print(f"[научный] {path}")
    if args.theme in ("cosmic", "both"):
        for path in make_all(scene, args.out_dir / "cosmic", "cosmic"):
            print(f"[космический] {path}")


if __name__ == "__main__":
    main()
