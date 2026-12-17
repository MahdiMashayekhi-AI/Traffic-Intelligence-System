from pathlib import Path

import pytest
import yaml

from traffic_intelligence_system.data.config import load_data_config


def make_config() -> dict:
    return {
        "classes": ["car", "van", "bus", "others", "person"],
        "paths": {},
        "sources": {
            "citypersons": {
                "layout": "type-first",
                "splits": ["train", "val"],
                "prefix": "city",
                "class_map": {4: 4},
                "split_policy": {
                    "train_from": "train",
                    "test_from": "val",
                    "val_n_splits": 6,
                },
            },
        },
        "split": {
            "seed": 42,
            "manifest": "data/manifests/group_splits_v1.csv",
            "rare_class_priority": ["others", "bus", "van", "person", "car"],
        },
        "dataset": {
            "name": "traffic_v1",
        },
    }


def test_load_data_config(tmp_path: Path) -> None:
    yaml_path = tmp_path / "data.yaml"

    yaml_path.write_text(yaml.safe_dump(make_config(), sort_keys=False), encoding="utf-8")

    config = load_data_config(yaml_path)

    assert config["classes"] == ["car", "van", "bus", "others", "person"]
    assert config["sources"]["citypersons"]["class_map"] == {4: 4}


def test_missing_top_level_key(tmp_path: Path) -> None:
    yaml_path = tmp_path / "data.yaml"

    yaml_path.write_text(
        yaml.safe_dump({"sources": {"citypersons": {}}}, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as excinfo:
        load_data_config(yaml_path)

    assert "classes" in str(excinfo.value)


def test_invalid_layout(tmp_path: Path) -> None:
    yaml_path = tmp_path / "data.yaml"

    config = make_config()
    config["sources"]["citypersons"]["layout"] = "invalid"

    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        load_data_config(yaml_path)

    assert "invalid" in str(excinfo.value)


def test_out_of_range_class_map(tmp_path: Path) -> None:
    yaml_path = tmp_path / "data.yaml"

    config = make_config()
    config["sources"]["citypersons"]["class_map"] = {4: 5}
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        load_data_config(yaml_path)

    assert "5" in str(excinfo.value)


def test_duplicate_prefix(tmp_path: Path) -> None:
    yaml_path = tmp_path / "data.yaml"

    config = make_config()
    config["sources"]["ua_detrac"] = {
        "layout": "split-first",
        "splits": ["train", "test"],
        "prefix": "city",
        "class_map": {0: 0},
    }
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        load_data_config(yaml_path)

    assert "city" in str(excinfo.value)
