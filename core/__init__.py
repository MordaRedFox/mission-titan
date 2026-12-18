"""
Пакет общего слоя: справочник небесных тел и конфигурация проекта.
Пакет не зависит ни от расчета, ни от отображения: на него опираются
dynamics, targeting, visualization и точки входа. Граф зависимостей
остается слоистым и ацикличным
"""

from .catalog import (DEFAULT_MODEL_IDS, REFERENCE, SUN_ID, BodySpec,
                      default_model_ids, has_rings, name_ru, name_ru_gen,
                      parent_of, spec
)
from .config import (DEFAULT_CONFIG_FILE, THEME_NAMES, VIEW_NAMES,
                     AnimationConfig, DisplayConfig, DisplaySelection,
                     FigureConfig, HudConfig, InfoPanelConfig, MissionConfig,
                     PlotMarkersConfig, PlotNotesConfig, PlotsConfig,
                     ViewsConfig, VisualizationConfig, WindowsConfig,
                     load_config, load_visualization_config, validate,
                     validate_visualization
)

__all__ = [
    # Справочник тел
    "BodySpec",
    "REFERENCE",
    "DEFAULT_MODEL_IDS",
    "SUN_ID",
    "spec",
    "name_ru",
    "name_ru_gen",
    "parent_of",
    "has_rings",
    "default_model_ids",
    # Конфигурация расчета
    "MissionConfig",
    "load_config",
    "validate",
    "DEFAULT_CONFIG_FILE",
    # Конфигурация отображения
    "VisualizationConfig",
    "DisplayConfig",
    "DisplaySelection",
    "ViewsConfig",
    "WindowsConfig",
    "AnimationConfig",
    "HudConfig",
    "PlotsConfig",
    "FigureConfig",
    "InfoPanelConfig",
    "PlotMarkersConfig",
    "PlotNotesConfig",
    "load_visualization_config",
    "validate_visualization",
    "THEME_NAMES",
    "VIEW_NAMES",
]
