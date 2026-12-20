"""
Пакет визуализации траектории. Статические графики и интерактивная анимация
"""

from .animate import animate, frame_times
from .plots import make_all
from .scene import Scene, load_scene

__all__ = [
    "Scene",
    "load_scene",
    "make_all",
    "animate",
    "frame_times",
]
