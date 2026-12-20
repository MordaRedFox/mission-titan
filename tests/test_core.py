"""
Справочник тел и схема конфигурации: инварианты и валидация
"""

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
import pytest
import yaml
from core.catalog import (DEFAULT_MODEL_IDS, REFERENCE, SUN_ID,
                          default_model_ids, has_rings, name_ru,
                          name_ru_gen, parent_of, spec)
from core.config import (THEME_NAMES, VIEW_NAMES, MissionConfig,
                         load_config, load_visualization_config,
                         validate, validate_visualization)


_MINIMAL: dict[str, Any] = {
    "mission": {
        "start_utc": "2027-08-01T00:00:00",
        "flight_days": 870.0,
        "departure_id": 301,
        "target_id": 606,
        "primary_id": 699,
        "parking_altitude_km": 10000.0,
        "aim_altitude_km": 1000.0,
        "capture_apoapsis_km": 20000.0,
    },
    "model": {"bodies": [10, 301, 606, 699]},
}


def _write(tmp_path: Path, data: dict[str, Any]) -> Path:
    """
    Записывает конфигурацию во временный YAML
    Args:
        tmp_path: Временный каталог
        data: Словарь конфигурации
    Returns:
        Путь к записанному файлу
    """
    path = tmp_path / "mission.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True),
                    encoding="utf-8")
    return path


class TestCatalog:
    """
    Инварианты справочника небесных тел
    """

    def test_positive_physical_values(self) -> None:
        """
        GM, радиус и размер маркера положительны у всех тел
        Returns:
            None
        """
        for entry in REFERENCE.values():
            assert entry.gm > 0.0, entry.name
            assert entry.radius > 0.0, entry.name
            assert entry.marker > 0.0, entry.name
            assert entry.j2 >= 0.0, entry.name

    def test_names_present(self) -> None:
        """
        Латинское и оба русских имени непусты
        Returns:
            None
        """
        for entry in REFERENCE.values():
            assert entry.name and entry.name_ru and entry.name_ru_gen

    def test_key_matches_field(self) -> None:
        """
        Ключ словаря совпадает с полем naif_id
        Returns:
            None
        """
        for key, entry in REFERENCE.items():
            assert key == entry.naif_id

    def test_sun_has_no_parent(self) -> None:
        """
        Солнце - корень иерархии обращения
        Returns:
            None
        """
        assert parent_of(SUN_ID) is None
        assert SUN_ID in REFERENCE

    def test_planets_orbit_sun(self) -> None:
        """
        Планеты обращаются вокруг Солнца
        Returns:
            None
        """
        for body in (1, 2, 399, 4, 5, 699, 7, 8):
            assert parent_of(body) == SUN_ID

    def test_moons_have_planet_parent(self) -> None:
        """
        Спутники обращаются вокруг своей планеты
        Returns:
            None
        """
        assert parent_of(301) == 399
        for body in (603, 604, 605, 606, 608, 602):
            assert parent_of(body) == 699
        for body in (501, 502, 503, 504):
            assert parent_of(body) == 5

    def test_rings_only_saturn(self) -> None:
        """
        Кольца рисуются только у Сатурна
        Returns:
            None
        """
        ringed = {k for k in REFERENCE if has_rings(k)}
        assert ringed == {699}

    def test_pole_frame_iff_j2(self) -> None:
        """
        Система полюса задана ровно там, где есть J2
        Returns:
            None
        """
        for entry in REFERENCE.values():
            assert (entry.pole_frame is not None) == (entry.j2 > 0.0)

    def test_default_model_consistent(self) -> None:
        """
        Состав по умолчанию без повторов, с Солнцем и в справочнике
        Returns:
            None
        """
        ids = default_model_ids()
        assert ids == DEFAULT_MODEL_IDS
        assert SUN_ID in ids
        assert len(set(ids)) == len(ids)
        assert all(i in REFERENCE for i in ids)

    def test_spec_lookup(self) -> None:
        """
        spec возвращает запись справочника, для неизвестного - KeyError
        Returns:
            None
        """
        assert spec(606) is REFERENCE[606]
        with pytest.raises(KeyError):
            spec(999999)

    def test_name_fallback(self) -> None:
        """
        Для неизвестного тела имя - строковое представление ID
        Returns:
            None
        """
        assert name_ru(999999) == "999999"
        assert name_ru_gen(999999) == "999999"
        assert parent_of(999999) is None
        assert has_rings(999999) is False

    def test_genitive_differs_where_expected(self) -> None:
        """
        Родительный падеж отличается от именительного у склоняемых имен
        Returns:
            None
        """
        for body in (606, 699, 5, 399):
            assert name_ru(body) != name_ru_gen(body)


class TestMissionConfig:
    """
    Загрузка и валидация конфигурации расчета
    """

    def test_minimal_loads(self, tmp_path: Path) -> None:
        """
        Минимальная конфигурация загружается и переводится в СИ
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        cfg = load_config(_write(tmp_path, _MINIMAL))
        assert cfg.parking_altitude == pytest.approx(1.0e7)
        assert cfg.aim_altitude == pytest.approx(1.0e6)
        assert cfg.capture_apoapsis == pytest.approx(2.0e7)
        assert cfg.bodies == (10, 301, 606, 699)

    def test_degrees_to_radians(self, tmp_path: Path) -> None:
        """
        Угол B-плоскости переводится из градусов в радианы
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = yaml.safe_load(yaml.safe_dump(_MINIMAL))
        data["mission"]["b_plane_angle_deg"] = 90.0
        cfg = load_config(_write(tmp_path, data))
        assert cfg.b_plane_angle == pytest.approx(1.5707963267948966)

    def test_scientific_string_accepted(self, tmp_path: Path) -> None:
        """
        Научная нотация без точки принимается как число
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = yaml.safe_load(yaml.safe_dump(_MINIMAL))
        data["numerics"] = {"rtol": "1e-13"}
        cfg = load_config(_write(tmp_path, data))
        assert cfg.rtol == pytest.approx(1.0e-13)

    def test_null_aim_means_impact(self, tmp_path: Path) -> None:
        """
        aim_altitude_km: null означает прямое попадание
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = yaml.safe_load(yaml.safe_dump(_MINIMAL))
        data["mission"]["aim_altitude_km"] = None
        cfg = load_config(_write(tmp_path, data))
        assert cfg.aim_altitude is None

    def test_departure_normal_auto_and_vector(self, tmp_path: Path) -> None:
        """
        Нормаль отлета: auto дает None, список - кортеж
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = yaml.safe_load(yaml.safe_dump(_MINIMAL))
        data["mission"]["departure_normal"] = "auto"
        assert load_config(_write(tmp_path, data)).departure_normal is None
        data["mission"]["departure_normal"] = [0.0, 0.0, 1.0]
        cfg = load_config(_write(tmp_path, data))
        assert cfg.departure_normal == (0.0, 0.0, 1.0)

    def test_unknown_section_rejected(self, tmp_path: Path) -> None:
        """
        Неизвестный раздел конфигурации отвергается
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = dict(_MINIMAL)
        data["unknown"] = {}
        with pytest.raises(ValueError, match="Неизвестные разделы"):
            load_config(_write(tmp_path, data))

    def test_unknown_key_rejected(self, tmp_path: Path) -> None:
        """
        Неизвестный ключ раздела отвергается с подсказкой
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = yaml.safe_load(yaml.safe_dump(_MINIMAL))
        data["numerics"] = {"rtoll": 1.0e-13}
        with pytest.raises(ValueError, match="rtol"):
            load_config(_write(tmp_path, data))

    def test_missing_required_key(self, tmp_path: Path) -> None:
        """
        Отсутствие обязательного ключа отвергается
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = yaml.safe_load(yaml.safe_dump(_MINIMAL))
        del data["mission"]["target_id"]
        with pytest.raises(ValueError, match="target_id"):
            load_config(_write(tmp_path, data))

    def test_missing_file(self, tmp_path: Path) -> None:
        """
        Отсутствие файла дает FileNotFoundError
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "absent.yaml")

    @pytest.mark.parametrize("patch", [
        {"flight_days": -1.0},
        {"parking_altitude_km": 0.0},
        {"aim_altitude_km": -5.0},
        {"capture_apoapsis_km": 0.0},
        {"target_id": 301},
        {"primary_id": 606},
    ])
    def test_invalid_mission_values(self, tmp_path: Path,
                                    patch: dict[str, Any]) -> None:
        """
        Недопустимые значения миссии отвергаются валидацией
        Args:
            tmp_path: Временный каталог
            patch: Подменяемые поля раздела mission
        Returns:
            None
        """
        data = yaml.safe_load(yaml.safe_dump(_MINIMAL))
        data["mission"].update(patch)
        with pytest.raises(ValueError):
            load_config(_write(tmp_path, data))

    def test_bodies_must_contain_roles_and_sun(self, tmp_path: Path) -> None:
        """
        Состав тел обязан включать Солнце и все роли миссии
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = yaml.safe_load(yaml.safe_dump(_MINIMAL))
        data["model"]["bodies"] = [10, 301, 606]
        with pytest.raises(ValueError, match="primary_id"):
            load_config(_write(tmp_path, data))
        data["model"]["bodies"] = [301, 606, 699]
        with pytest.raises(ValueError, match="Солнце"):
            load_config(_write(tmp_path, data))

    def test_numerics_factor_order(self, tmp_path: Path) -> None:
        """
        Требуется guard < floor < impact <= 1
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = yaml.safe_load(yaml.safe_dump(_MINIMAL))
        data["numerics"] = {"guard_radius_factor": 0.95,
                            "floor_radius_factor": 0.9}
        with pytest.raises(ValueError):
            load_config(_write(tmp_path, data))

    def test_from_dict_roundtrip(self, cfg: MissionConfig) -> None:
        """
        from_dict восстанавливает конфигурацию из плоского словаря
        Args:
            cfg: Эталонная конфигурация
        Returns:
            None
        """
        restored = MissionConfig.from_dict(asdict(cfg))
        assert restored == cfg

    def test_replace_keeps_validation_contract(
            self, cfg: MissionConfig) -> None:
        """
        replace не нарушает контракт: валидация проходит
        Args:
            cfg: Эталонная конфигурация
        Returns:
            None
        """
        validate(replace(cfg, rtol=3.0e-14))


class TestVisualizationConfig:
    """
    Схема отображения: умолчания, слияние, разрешение списков
    """

    def test_defaults_without_section(self, tmp_path: Path) -> None:
        """
        Без раздела visualization возвращаются умолчания схемы
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        viz = load_visualization_config(_write(tmp_path, _MINIMAL))
        assert viz.plots.theme in THEME_NAMES
        assert viz.animation.view in VIEW_NAMES
        assert viz.animation.frames >= 8
        assert viz.display.bodies is None

    def test_partial_deep_merge(self, tmp_path: Path) -> None:
        """
        Точечное переопределение не сбрасывает соседние поля
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = dict(_MINIMAL)
        data["visualization"] = {"animation": {"frames": 900,
                                               "hud": {"scale": 0.5}}}
        viz = load_visualization_config(_write(tmp_path, data))
        assert viz.animation.frames == 900
        assert viz.animation.hud.scale == pytest.approx(0.5)
        assert viz.animation.fps == 25
        assert viz.animation.hud.font > 0.0

    def test_auto_sentinel_accepted(self, tmp_path: Path) -> None:
        """
        Строка auto и null равнозначны для списков отображения
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        for value in ("auto", None):
            data = dict(_MINIMAL)
            data["visualization"] = {"display": {"bodies": value}}
            viz = load_visualization_config(_write(tmp_path, data))
            assert viz.display.bodies is None

    def test_resolve_display_auto(self, tmp_path: Path) -> None:
        """
        auto: тела без Солнца, орбиты без спутников, роли подписаны.
        Роли миссии обязаны быть видимы и подписаны, но гелиоцентрическая
        орбита спутника не рисуется: она волнистая и повторяла бы орбиту
        планеты
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        viz = load_visualization_config(_write(tmp_path, _MINIMAL))
        catalog = [10, 1, 2, 399, 301, 4, 5, 699, 606, 7, 8]
        sel = viz.resolve_display(catalog, (301, 606, 699))
        assert SUN_ID not in sel.bodies
        assert 301 in sel.bodies and 606 in sel.bodies
        assert 301 in sel.labels and 606 in sel.labels
        assert 699 in sel.orbits
        assert 301 not in sel.orbits
        assert 606 not in sel.orbits

    def test_resolve_display_planet_role_keeps_orbit(
            self, tmp_path: Path) -> None:
        """
        Роль-планета попадает и в орбиты: ее орбита вокруг Солнца
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        viz = load_visualization_config(_write(tmp_path, _MINIMAL))
        sel = viz.resolve_display([10, 399, 5], (399, 5, 10))
        assert 5 in sel.orbits
        assert 399 in sel.orbits
        assert SUN_ID not in sel.orbits

    def test_resolve_display_filters_absent(self, tmp_path: Path) -> None:
        """
        Явный список отбрасывает тела, отсутствующие в каталоге
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = dict(_MINIMAL)
        data["visualization"] = {"display": {"bodies": [1, 2, 606]}}
        viz = load_visualization_config(_write(tmp_path, data))
        sel = viz.resolve_display([10, 1, 606], ())
        assert sel.bodies == (1, 606)

    def test_unknown_visualization_key(self, tmp_path: Path) -> None:
        """
        Неизвестный ключ отображения отвергается
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = dict(_MINIMAL)
        data["visualization"] = {"animation": {"framse": 100}}
        with pytest.raises(ValueError, match="frames"):
            load_visualization_config(_write(tmp_path, data))

    def test_invalid_windows_order(self, tmp_path: Path) -> None:
        """
        Окно пролета должно быть уже окна подхода
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = dict(_MINIMAL)
        data["visualization"] = {"windows": {"flyby_tau": 2000.0}}
        with pytest.raises(ValueError):
            load_visualization_config(_write(tmp_path, data))

    def test_theme_names_validated(self, tmp_path: Path) -> None:
        """
        Имена тем ограничены известными пресетами
        Args:
            tmp_path: Временный каталог
        Returns:
            None
        """
        data = dict(_MINIMAL)
        data["visualization"] = {"themes": {"neon": {}}}
        with pytest.raises(ValueError):
            load_visualization_config(_write(tmp_path, data))

    def test_real_config_valid(self, viz: Any) -> None:
        """
        Рабочая конфигурация отображения проходит валидацию
        Args:
            viz: Конфигурация из mission.yaml
        Returns:
            None
        """
        validate_visualization(viz)
